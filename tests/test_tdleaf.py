"""TD-Leaf baseline: network maths, PV leaves and exact resume."""

import csv
import random
from pathlib import Path

import numpy as np
import pytest

from ai.features import encode
from ai.ladder import load_neat_config
from checkers.bitboard import Position
from experiments import tdleaf

checkers_rs = pytest.importorskip("checkers_rs")
from ai.rust_backend import network_agent, pos_tuple  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = {"linear": ROOT / "configs" / "phase0_fixed_linear.txt",
           "skip": ROOT / "configs" / "phase0_fixed_skip.txt"}


def _net(arch, seed=0, scale=0.3):
    config = load_neat_config(str(CONFIGS[arch]), fresh=True)
    net = tdleaf.TDNet(tdleaf.make_template(config), rng=np.random.default_rng(seed))
    net.theta = net.theta * scale / 0.1
    return net, config


def _positions(n, seed=1):
    rng, out = random.Random(seed), []
    while len(out) < n:
        pos = Position.initial()
        for _ in range(rng.randint(0, 50)):
            moves = pos.legal_moves()
            if not moves:
                break
            pos = pos.apply(rng.choice(moves))
        if pos.legal_moves():
            out.append(pos)
    return out


@pytest.mark.parametrize("arch", ["linear", "skip"])
def test_numpy_network_matches_genome_in_rust(arch):
    net, config = _net(arch)
    agent = network_agent(net.genome(), config, depth=1)
    positions = _positions(50)
    v, _ = net.value_and_grad(np.asarray([encode(p) for p in positions]))
    rust = [agent.static_value(pos_tuple(p)) for p in positions]
    assert np.allclose(v, rust, rtol=0, atol=1e-12)


@pytest.mark.parametrize("arch", ["linear", "skip"])
def test_gradient_matches_finite_differences(arch):
    net, _ = _net(arch)
    X = np.asarray([encode(p) for p in _positions(5)])
    _, grad = net.value_and_grad(X)
    rng = np.random.default_rng(3)
    for i in rng.choice(len(net.theta), 12, replace=False):
        base = net.theta.copy()
        eps = 1e-6
        net.theta = base.copy(); net.theta[i] += eps
        up, _ = net.value_and_grad(X)
        net.theta = base.copy(); net.theta[i] -= eps
        down, _ = net.value_and_grad(X)
        net.theta = base
        assert np.allclose((up - down) / (2 * eps), grad[:, i], atol=1e-6)


def test_pv_leaf_value_is_the_search_value():
    net, config = _net("skip")
    agent = network_agent(net.genome(), config, depth=3)
    for pos in _positions(30, seed=5):
        winner, _, _, records = agent.tdleaf_game(
            7, pos_tuple(pos), [pos.hash], 0, 1)
        assert len(records) == 1
        root_turn, value, leaf, kind = records[0]
        assert value == pytest.approx(agent.root_value(pos_tuple(pos), [pos.hash], 3),
                                      abs=1e-9)
        if kind == tdleaf.LEAF_EVAL:
            leaf_value = agent.static_value((*leaf, 0)) * 600.0
            sign = 1.0 if leaf[4] == root_turn else -1.0
            assert value == pytest.approx(sign * leaf_value, abs=1e-9)


def test_game_update_moves_value_toward_result():
    # A won game for player 1 must raise J at player-1 network leaves.
    net, _ = _net("linear")
    leaf = Position.initial()
    leaf_t = (leaf.m1, leaf.k1, leaf.m2, leaf.k2, 1)
    records = [(1, 0.0, leaf_t, tdleaf.LEAF_EVAL)] * 3
    delta, _ = tdleaf.game_update(net, 1, records, 0.7)
    before, _ = net.value_and_grad(np.asarray([encode(leaf)]))
    net.theta = net.theta + 0.01 * delta
    after, _ = net.value_and_grad(np.asarray([encode(leaf)]))
    assert after[0] > before[0]


def _args(out):
    return ["--config", str(CONFIGS["linear"]), "--out", str(out), "--games", "12",
            "--games-per-gen", "4", "--batch", "4", "--depth", "1", "--max-plies", "40",
            "--probe-every", "1", "--probe-depth", "1", "--probe-openings", "1",
            "--saturation-positions", "5", "--workers", "2"]


def _rows(path):
    with open(path) as f:
        return [{k: v for k, v in row.items() if k != "elapsed_s"} for row in csv.DictReader(f)]


def test_interrupted_run_resumes_identically(tmp_path, monkeypatch):
    straight, resumed = tmp_path / "straight", tmp_path / "resumed"
    assert tdleaf.main(_args(straight)) == 0
    calls = {"n": 0}
    real_save = tdleaf.save

    def save_then_stop(*a):
        real_save(*a)
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(tdleaf, "save", save_then_stop)
    assert tdleaf.main(_args(resumed)) == 130
    monkeypatch.setattr(tdleaf, "save", real_save)
    assert tdleaf.main(_args(resumed)) == 0
    assert _rows(straight / "history.csv") == _rows(resumed / "history.csv")
    assert _rows(straight / "probes.csv") == _rows(resumed / "probes.csv")
    assert len(_rows(straight / "probes.csv")) == 3
