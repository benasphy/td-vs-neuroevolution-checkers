import csv
from pathlib import Path

import pytest

from experiments import phase0_learn

ROOT = Path(__file__).resolve().parent.parent


def _args(out, generations, engine="python"):
    return ["--engine", engine, "--config", str(ROOT / "configs" / "phase0_neat.txt"), "--out", str(out),
            "--generations", str(generations), "--pop", "6", "--depth", "1",
            "--peer", "1", "--hof", "1", "--anchors", "random:1", "--max-plies", "40",
            "--probe-every", "1", "--probe-depth", "1", "--probe-openings", "1",
            "--saturation-positions", "5", "--workers", "0"]


def _rows(path):
    with open(path) as f:
        return [{k: v for k, v in row.items() if k != "elapsed_s"}
                for row in csv.DictReader(f)]


@pytest.mark.parametrize("engine", ["python", "rust"])
def test_interrupted_run_resumes_identically(tmp_path, engine):
    if engine == "rust":
        pytest.importorskip("checkers_rs")
    straight, resumed = tmp_path / "straight", tmp_path / "resumed"
    assert phase0_learn.main(_args(straight, 3, engine)) == 0
    assert phase0_learn.main(_args(resumed, 1, engine)) == 0
    assert phase0_learn.main(_args(resumed, 3, engine)) == 0
    assert len(_rows(straight / "history.csv")) == 3
    assert _rows(straight / "history.csv") == _rows(resumed / "history.csv")
    assert _rows(straight / "probes.csv") == _rows(resumed / "probes.csv")


def test_resume_rejects_changed_settings(tmp_path):
    out = tmp_path / "run"
    assert phase0_learn.main(_args(out, 1)) == 0
    changed = _args(out, 2)
    changed[changed.index("--peer") + 1] = "2"
    with pytest.raises(ValueError, match="Arguments differ"):
        phase0_learn.main(changed)


def test_parse_anchors_rejects_unknown_opponent():
    assert phase0_learn.parse_anchors("random:1,material1:2") == [
        ("random", 1), ("material1", 2)]
    with pytest.raises(ValueError):
        phase0_learn.parse_anchors("chinook:1")
