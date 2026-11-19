"""Showcase web app API (play.py): moves, AI replies, undo, saved records."""

import json

import pytest

pytest.importorskip("checkers_rs")
pytest.importorskip("flask")

import play  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(play, "GAMES_DIR", tmp_path)
    play.build_agents("expert", use_db=False, egdb_dir="")
    return play.app.test_client()


def test_game_flow_undo_and_record(client, tmp_path):
    s = client.post("/api/new", json={"color": "black", "level": "medium",
                                      "player": "t"}).get_json()
    assert s["human_turn"] and len(s["moves"]) == 7
    assert client.post("/api/move", json={"path": [0, 1]}).status_code == 400
    s = client.post("/api/move", json={"path": s["moves"][0]["path"]}).get_json()
    assert client.post("/api/move", json={"path": [0, 1]}).status_code == 409
    s = client.post("/api/ai", json={}).get_json()
    assert s["human_turn"] and len(s["history"]) == 2 and s["ai"]["depth"] >= 1
    s = client.post("/api/undo", json={}).get_json()
    assert s["history"] == [] and s["human_turn"]
    (record,) = tmp_path.glob("*.json")
    rec = json.loads(record.read_text())
    assert rec["player"] == "t" and rec["undos"] == 1 and rec["result"] == "unfinished"


def test_white_lets_the_computer_open_and_undo_keeps_its_move(client):
    s = client.post("/api/new", json={"color": "white", "level": "easy"}).get_json()
    assert not s["human_turn"] and s["moves"] == []
    s = client.post("/api/ai", json={}).get_json()
    first = s["history"]
    s = client.post("/api/move", json={"path": s["moves"][0]["path"]}).get_json()
    client.post("/api/ai", json={})
    s = client.post("/api/undo", json={}).get_json()
    assert s["history"] == first and s["human_turn"]


def test_notation_uses_standard_squares():
    from checkers.bitboard import Position

    first = sorted(play.notation(m) for m in Position.initial().legal_moves())
    assert first == ["10-14", "10-15", "11-15", "11-16", "12-16", "9-13", "9-14"]


def test_study_game_blocks_undo_needs_consent_and_records_it(client, tmp_path):
    bad = client.post("/api/new", json={"level": "easy", "study": True})
    assert bad.status_code == 400
    assert client.post("/api/new", json={"level": "easy", "strength": "nope"}).status_code == 400
    s = client.post("/api/new", json={"color": "black", "level": "easy", "study": True,
                                      "consent": True, "strength": "club"}).get_json()
    assert s["study"] and not s["over"]
    client.post("/api/move", json={"path": s["moves"][0]["path"]})
    client.post("/api/ai", json={})
    assert client.post("/api/undo", json={}).status_code == 403
    (record,) = tmp_path.glob("*.json")
    rec = json.loads(record.read_text())
    assert rec["study"] and rec["consent"] and rec["strength"] == "club"
    assert rec["undos"] == 0 and len(rec["moves"]) == 2


def test_resign_ends_the_game_as_a_loss(client, tmp_path):
    s = client.post("/api/new", json={"color": "white", "level": "easy"}).get_json()
    s = client.post("/api/resign", json={}).get_json()
    assert s["over"] and not s["human_turn"] and s["moves"] == []
    assert "resigned" in s["result"]
    assert client.post("/api/resign", json={}).status_code == 409
    assert client.post("/api/undo", json={}).status_code == 409
    s = client.post("/api/ai", json={}).get_json()
    assert s["history"] == []  # the computer does not move after a resignation
    (record,) = tmp_path.glob("*.json")
    rec = json.loads(record.read_text())
    assert (rec["result"], rec["human_result"], rec["end_reason"]) == \
        ("black wins", "loss", "resigned")
