"""Play the showcase agent in the browser (in person, on this laptop).

    python3 play.py                                  # showcase network td_skip_s102 (default)
    python3 play.py --network expert                 # hand-crafted expert eval instead
    python3 play.py --network runs/main/td_skip_s103 # another trained champion
    python3 play.py --no-db                          # without the endgame database

Opens http://127.0.0.1:5050. Levels: Easy (basic eval, depth 2), Medium
(expert eval, depth 4), Hard (1 s/move + 6-piece endgame database) and
Master (5 s/move + database). Hard and Master use the evaluator chosen on
the command line; the default network was picked on the dev ballots by
``experiments/showcase_select.py`` (see STATUS.md). Every game is saved to ``runs/human_games/`` (moves in
standard notation, level, agent, result) for the paper; players may enter a
nickname or leave it blank. A *study game* (the games reported in the paper)
disables undo and records the player's consent and self-reported strength;
any game can be resigned so it ends with a result.

Squares follow standard checkers numbering (1-32, Black starts on 1-12 and
moves first). Engine square s is standard square 32 - s.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import random
import threading
import time
import uuid
import webbrowser
from datetime import datetime, timezone
from pathlib import Path

import checkers_rs
from flask import Flask, jsonify, request

from ai.ladder import load_neat_config
from ai.persist import atomic_json_dump
from ai.rust_backend import network_agent, pos_tuple
from checkers.bitboard import sq_to_rc
from checkers.game import CheckersGame

ROOT = Path(__file__).resolve().parent
GAMES_DIR = ROOT / "runs" / "human_games"
SHOWCASE_NETWORK = ROOT / "runs" / "main" / "td_skip_s102"
LEVELS = {
    "easy": "Easy: basic eval, depth 2",
    "medium": "Medium: expert eval, depth 4",
    "hard": "Hard: 1 s per move + endgame database",
    "master": "Master: 5 s per move + endgame database",
}
DB_SCORE = 15_000  # |score| above this comes from the endgame database
STRENGTHS = ("", "beginner", "casual", "club", "strong club / tournament", "master")

app = Flask(__name__)
lock = threading.Lock()
AGENTS: dict[str, checkers_rs.Agent] = {}
AGENT_INFO: dict[str, str] = {}
state: dict = {}


def std(s: int) -> int:
    return 32 - s


def notation(mv) -> str:
    sep = "x" if mv.cap else "-"
    return sep.join(str(std(s)) for s in mv.path)


def build_agents(network: str | None, use_db: bool, egdb_dir: str):
    if network != "expert":
        run = Path(network)
        with gzip.open(run / "checkpoint.pkl.gz", "rb") as f:
            config = load_neat_config(pickle.load(f)["args"]["config"])
        with gzip.open(run / "latest_champion.pkl.gz", "rb") as f:
            genome = pickle.load(f)
        strong = {s: network_agent(genome, config, 64, s) for s in (1.0, 5.0)}
        name = f"network {run.name}"
    else:
        strong = {s: checkers_rs.Agent.expert(64, s) for s in (1.0, 5.0)}
        name = "expert eval"
    db = None
    if use_db:
        db = checkers_rs.Egdb(egdb_dir, 6)
        strong = {s: a.with_egdb(db) for s, a in strong.items()}
    AGENTS.update({"easy": checkers_rs.Agent.benchmark(2),
                   "medium": checkers_rs.Agent.expert(4),
                   "hard": strong[1.0], "master": strong[5.0]})
    suffix = f" + {db.table_count}-table endgame DB" if db else ""
    AGENT_INFO.update({"easy": "basic eval, depth 2", "medium": "expert eval, depth 4",
                       "hard": f"{name}, 1 s/move{suffix}",
                       "master": f"{name}, 5 s/move{suffix}"})


# ------------------------------------------------------------------ game state
def new_game(human: int, level: str, player: str, study: bool = False,
             strength: str = "", consent: bool = False):
    state.clear()
    state.update({"id": datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6],
                  "game": CheckersGame(), "human": human, "level": level,
                  "player": player.strip()[:40], "undos": 0, "log": [],
                  "study": study, "strength": strength, "consent": consent,
                  "resigned": False,
                  "rng": random.Random(), "started": datetime.now(timezone.utc).isoformat()})
    save()


def winner_of(game: CheckersGame) -> int | None:
    """0 draw, 1/2 the winning side, None while the game is on."""
    if state["resigned"]:
        return 3 - state["human"]
    return game.get_winner() if game.is_game_over() else None


def result_text(game: CheckersGame) -> str | None:
    if state["resigned"]:
        return "You resigned: computer wins"
    if not game.is_game_over():
        return None
    winner = game.get_winner()
    if winner == 0:
        return f"Draw ({game.draw_reason()})"
    return "You win!" if winner == state["human"] else "Computer wins"


def save():
    game = state["game"]
    winner = winner_of(game)
    GAMES_DIR.mkdir(parents=True, exist_ok=True)
    atomic_json_dump({
        "id": state["id"], "player": state["player"], "started": state["started"],
        "updated": datetime.now(timezone.utc).isoformat(),
        "human_color": "black" if state["human"] == 1 else "white",
        "level": state["level"], "agent": AGENT_INFO[state["level"]],
        "moves": [notation(m) for m in game.move_history],
        "result": {None: "unfinished", 0: "draw", 1: "black wins", 2: "white wins"}[winner],
        "human_result": (None if winner is None else "draw" if winner == 0
                         else "win" if winner == state["human"] else "loss"),
        "draw_reason": game.draw_reason() if winner == 0 else None,
        "end_reason": ("resigned" if state["resigned"] else "rules" if winner is not None
                       else None),
        "study": state["study"], "consent": state["consent"],
        "strength": state["strength"],
        "undos": state["undos"], "ai_moves": state["log"],
    }, str(GAMES_DIR / f"{state['id']}.json"))


def snapshot(extra=None) -> dict:
    game = state["game"]
    pos = game.position
    pieces = []
    for s in range(32):
        bit = 1 << s
        kind = ("b" if pos.m1 & bit else "B" if pos.k1 & bit else
                "w" if pos.m2 & bit else "W" if pos.k2 & bit else None)
        if kind:
            r, c = sq_to_rc(s)
            pieces.append({"sq": s, "std": std(s), "r": r, "c": c, "kind": kind})
    human_turn = game.current_player == state["human"] and winner_of(game) is None
    moves = [{"path": list(m.path), "cap": [s for s in range(32) if m.cap >> s & 1]}
             for m in game.engine_moves()] if human_turn else []
    last = game.move_history[-1] if game.move_history else None
    return {"pieces": pieces, "human": state["human"], "turn": game.current_player,
            "human_turn": human_turn, "moves": moves, "level": state["level"],
            "levels": LEVELS, "agent": AGENT_INFO[state["level"]],
            "history": [notation(m) for m in game.move_history],
            "last": list(last.path) if last else [], "result": result_text(game),
            "squares": {s: dict(zip(("r", "c"), sq_to_rc(s))) for s in range(32)},
            "player": state["player"], "study": state["study"],
            "strengths": STRENGTHS, "over": winner_of(game) is not None,
            **(extra or {})}


# ------------------------------------------------------------------------- API
@app.post("/api/new")
def api_new():
    data = request.get_json(force=True)
    level = data.get("level", "hard")
    if level not in LEVELS:
        return jsonify(error="unknown level"), 400
    study, strength = bool(data.get("study")), data.get("strength", "")
    if strength not in STRENGTHS:
        return jsonify(error="unknown strength"), 400
    if study and not data.get("consent"):
        return jsonify(error="a study game needs the player's consent"), 400
    with lock:
        new_game(1 if data.get("color", "black") == "black" else 2, level,
                 data.get("player", ""), study, strength, bool(data.get("consent")))
        return jsonify(snapshot())


@app.get("/api/state")
def api_state():
    with lock:
        if not state:
            new_game(1, "hard", "")
        return jsonify(snapshot())


@app.post("/api/move")
def api_move():
    path = request.get_json(force=True).get("path", [])
    with lock:
        game = state["game"]
        if game.current_player != state["human"] or winner_of(game) is not None:
            return jsonify(error="not your turn"), 409
        match = [m for m in game.engine_moves() if list(m.path) == path]
        if len(match) != 1:
            return jsonify(error="illegal move"), 400
        game.make_engine_move(match[0])
        save()
        return jsonify(snapshot())


@app.post("/api/ai")
def api_ai():
    with lock:
        game = state["game"]
        if game.current_player == state["human"] or winner_of(game) is not None:
            return jsonify(snapshot())
        agent = AGENTS[state["level"]]
        start = time.monotonic()
        mv, score, depth, nodes, hits = agent.think(
            pos_tuple(game.position), list(game.hash_history), state["rng"].getrandbits(32))
        elapsed = time.monotonic() - start
        move = next(m for m in game.engine_moves()
                    if (m.fr, m.to, m.cap) == (mv[0], mv[1], mv[2]))
        game.make_engine_move(move)
        info = {"move": notation(move), "score": score, "depth": depth, "nodes": nodes,
                "db_hits": hits, "seconds": round(elapsed, 2),
                "db": ("win" if score > DB_SCORE else "loss" if score < -DB_SCORE else None)}
        state["log"].append(info)
        save()
        return jsonify(snapshot({"ai": info}))


@app.post("/api/undo")
def api_undo():
    with lock:
        if state["study"]:
            return jsonify(error="undo is off in study games"), 403
        if state["resigned"]:
            return jsonify(error="the game was resigned"), 409
        game = state["game"]
        moves = list(game.move_history)
        human_to_move = lambda k: (k % 2 == 0) == (state["human"] == 1)  # Black moves first
        # Drop the AI reply and the human's last move: back to the human's turn.
        if moves:
            moves.pop()
            while moves and not human_to_move(len(moves)):
                moves.pop()
        game.reset(initial_moves=moves)
        state["undos"] += 1
        save()
        return jsonify(snapshot())


@app.post("/api/resign")
def api_resign():
    with lock:
        if winner_of(state["game"]) is not None:
            return jsonify(error="the game is over"), 409
        state["resigned"] = True
        save()
        return jsonify(snapshot())


@app.get("/")
def index():
    return PAGE


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Checkers</title>
<style>
:root { --light:#f0d9b5; --dark:#8b5a3c; --hi:#f6f669; --target:#4caf50;
        --bg:#1e1f24; --panel:#2a2c33; --text:#eceff4; --muted:#9aa0ab; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text);
       font:15px/1.4 system-ui, -apple-system, sans-serif; }
main { display:flex; flex-wrap:wrap; gap:24px; justify-content:center; padding:24px 16px; }
#board { display:grid; grid-template:repeat(8,1fr)/repeat(8,1fr);
         width:min(88vw,560px); aspect-ratio:1; border:6px solid #3b2a1e; border-radius:4px; }
.sq { position:relative; display:flex; align-items:center; justify-content:center; }
.light { background:var(--light); } .dark { background:var(--dark); cursor:pointer; }
.num { position:absolute; top:2px; left:4px; font-size:10px; color:#e8cdb0; opacity:.7; }
.last { box-shadow:inset 0 0 0 100px rgba(246,246,105,.28); }
.sel { box-shadow:inset 0 0 0 4px var(--hi); }
.target::after { content:""; width:28%; height:28%; border-radius:50%;
                 background:var(--target); opacity:.85; }
.pc { width:78%; height:78%; border-radius:50%; display:flex; align-items:center;
      justify-content:center; font-size:min(5vw,30px); box-shadow:0 3px 0 rgba(0,0,0,.45); }
.b, .B { background:radial-gradient(circle at 35% 30%, #555, #111); color:#f5c542; }
.w, .W { background:radial-gradient(circle at 35% 30%, #fff, #d6cbb5); color:#b8860b; }
.mov { box-shadow:0 0 0 3px var(--hi), 0 3px 0 rgba(0,0,0,.45); }
aside { width:min(88vw,320px); background:var(--panel); border-radius:8px; padding:16px; }
h1 { font-size:20px; margin:0 0 12px; }
label { display:block; color:var(--muted); font-size:13px; margin-top:10px; }
select, input, button { width:100%; margin-top:4px; padding:8px; border-radius:6px;
        border:1px solid #444; background:#1b1c21; color:var(--text); font:inherit; }
button { cursor:pointer; background:#3d5afe; border:none; margin-top:12px; }
button.secondary { background:#444a57; }
#status { margin:14px 0 6px; font-size:17px; font-weight:600; min-height:1.4em; }
#ai { color:var(--muted); font-size:13px; min-height:2.8em; }
.check { display:flex; gap:8px; align-items:flex-start; }
.check input { width:auto; margin-top:3px; }
#mode { color:var(--muted); font-size:13px; margin-top:8px; }
#history { margin-top:10px; max-height:220px; overflow:auto; font-family:ui-monospace,monospace;
           font-size:13px; color:var(--muted); columns:2; }
</style></head><body><main>
<div id="board"></div>
<aside>
  <h1>Checkers vs computer</h1>
  <div id="status"></div><div id="ai"></div>
  <label>Your name (optional, saved with the game)<input id="player" maxlength="40"></label>
  <label>You play<select id="color"><option value="black">Black (moves first)</option>
    <option value="white">White</option></select></label>
  <label>Level<select id="level"></select></label>
  <label class="check"><input type="checkbox" id="study"> Study game (for the research
    paper): no undo, play it to the end or resign</label>
  <div id="studyopts" hidden>
    <label>Your playing strength<select id="strength"></select></label>
    <label class="check"><input type="checkbox" id="consent"> I am 18 or older and agree
      that this game (moves, result and strength; nickname replaced by a code) may be
      used in a research paper and its public data</label>
  </div>
  <button id="new">New game</button>
  <button id="undo" class="secondary">Undo my last move</button>
  <button id="resign" class="secondary">Resign</button>
  <div id="mode"></div>
  <div id="history"></div>
</aside></main>
<script>
let S = null, picked = [], busy = false;
const $ = id => document.getElementById(id);
async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} :
    {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
  const j = await r.json(); if (!r.ok) throw new Error(j.error || r.status); return j;
}
function view(r, c) { return S.human === 1 ? [r, c] : [7 - r, 7 - c]; }
function candidates() {
  return S.moves.filter(m => picked.every((s, i) => m.path[i] === s));
}
function render() {
  const board = $("board"); board.innerHTML = "";
  const at = {}; S.pieces.forEach(p => at[p.sq] = p);
  const cells = Array.from({length:64}, () => null);
  const sqAt = {}; for (const [s, rc] of Object.entries(S.squares)) {
    const [vr, vc] = view(rc.r, rc.c); sqAt[vr * 8 + vc] = +s; }
  const cand = candidates();
  const targets = new Set(picked.length ? cand.filter(m => m.path.length > picked.length)
                                              .map(m => m.path[picked.length]) : []);
  const movable = new Set(S.moves.map(m => m.path[0]));
  for (let i = 0; i < 64; i++) {
    const d = document.createElement("div"), s = sqAt[i];
    d.className = "sq " + (s === undefined ? "light" : "dark");
    if (s !== undefined) {
      d.innerHTML = `<span class="num">${32 - s}</span>`;
      if (S.last.includes(s)) d.classList.add("last");
      if (picked.length && picked[picked.length - 1] === s) d.classList.add("sel");
      if (targets.has(s)) d.classList.add("target");
      const p = at[s];
      if (p) { const e = document.createElement("div");
        e.className = "pc " + p.kind + (!picked.length && movable.has(s) ? " mov" : "");
        e.textContent = p.kind === "B" || p.kind === "W" ? "\\u265B" : ""; d.appendChild(e); }
      d.onclick = () => click(s);
    }
    board.appendChild(d);
  }
  $("status").textContent = S.result || (busy ? "Computer is thinking..." :
                            S.human_turn ? "Your move" : "");
  const moves = S.history; let h = "";
  for (let i = 0; i < moves.length; i += 2)
    h += `<div>${i / 2 + 1}. ${moves[i]} ${moves[i + 1] || ""}</div>`;
  $("history").innerHTML = h; $("history").scrollTop = 1e9;
  $("undo").disabled = busy || S.over;
  $("undo").hidden = S.study;
  $("resign").disabled = busy || S.over;
  $("mode").textContent = S.study ? "Study game: undo is off." : "";
}
async function click(s) {
  if (busy || !S.human_turn) return;
  if (!picked.length || (picked.length === 1 && S.moves.some(m => m.path[0] === s))) {
    if (S.moves.some(m => m.path[0] === s)) { picked = [s]; render(); }
    return;
  }
  const next = candidates().filter(m => m.path[picked.length] === s);
  if (!next.length) { picked = []; render(); return; }
  picked.push(s);
  const done = next.filter(m => m.path.length === picked.length);
  if (done.length === 1 && next.length === 1) {
    const path = picked; picked = [];
    S = await api("/api/move", {path}); render(); aiTurn();
  } else render();
}
async function aiTurn() {
  if (S.result || S.human_turn) return;
  busy = true; render();
  try { S = await api("/api/ai", {}); } finally { busy = false; }
  const a = S.ai;
  if (a) $("ai").textContent = `Computer played ${a.move} \\u00b7 depth ${a.depth} \\u00b7 ` +
    (a.db ? `endgame database: computer ${a.db === "win" ? "wins" : "loses"} with best play`
          : `eval ${(a.score / 100).toFixed(2)} (its view)`) + ` \\u00b7 ${a.seconds}s`;
  render();
}
$("new").onclick = async () => {
  picked = []; $("ai").textContent = "";
  if ($("study").checked && !$("consent").checked) {
    $("status").textContent = "Tick the consent box to start a study game."; return; }
  S = await api("/api/new", {color:$("color").value, level:$("level").value,
                             player:$("player").value, study:$("study").checked,
                             strength:$("strength").value, consent:$("consent").checked});
  render(); aiTurn();
};
$("study").onchange = () => { $("studyopts").hidden = !$("study").checked; };
$("resign").onclick = async () => {
  if (!confirm("Resign this game?")) return;
  picked = []; S = await api("/api/resign", {}); render();
};
$("undo").onclick = async () => {
  picked = []; S = await api("/api/undo", {}); render(); aiTurn();
};
(async () => {
  S = await api("/api/state");
  $("level").innerHTML = Object.entries(S.levels).map(([k, v]) =>
    `<option value="${k}" ${k === S.level ? "selected" : ""}>${v}</option>`).join("");
  $("strength").innerHTML = S.strengths.map(v =>
    `<option value="${v}">${v || "(prefer not to say)"}</option>`).join("");
  $("player").value = S.player; render(); aiTurn();
})();
</script></body></html>
"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--network", default=str(SHOWCASE_NETWORK),
                   help="run directory of a trained champion, or 'expert' (default: %(default)s)")
    p.add_argument("--no-db", action="store_true", help="do not load the endgame database")
    p.add_argument("--egdb", default=str(ROOT / "egdb"))
    p.add_argument("--port", type=int, default=5050)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args(argv)
    print("Loading agents...", flush=True)
    build_agents(args.network, not args.no_db, args.egdb)
    for level, info in AGENT_INFO.items():
        print(f"  {level:7s} {info}")
    url = f"http://127.0.0.1:{args.port}"
    print(f"Open {url}  (Ctrl-C to quit; games are saved in {GAMES_DIR})", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    app.run(host="127.0.0.1", port=args.port, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
