"""Preregistered statistics: checked against scipy and on synthetic data."""

import math

import numpy as np
import pytest
from scipy import stats

from experiments import main_analysis as ma
from experiments.main_eval import CONDITIONS, REFERENCES


def test_welch_matches_scipy():
    rng = np.random.default_rng(1)
    x, y = rng.normal(0.5, 0.1, 10), rng.normal(0.4, 0.2, 10)
    for alt in ("greater", "two-sided"):
        ours = ma.welch(x, y, alt)
        ref = stats.ttest_ind(x, y, equal_var=False, alternative=alt)
        assert ours["t"] == pytest.approx(ref.statistic)
        assert ours["p"] == pytest.approx(ref.pvalue)
    ci = ma.welch(x, y, "greater")["ci95"]
    two = stats.ttest_ind(x, y, equal_var=False).confidence_interval()
    assert ci == pytest.approx([two.low, two.high])


def test_interaction_equals_welch_when_one_arm_is_constant_shift():
    # With evo cells identical up to a shift, the contrast reduces to the
    # td difference minus a known constant.
    rng = np.random.default_rng(2)
    cells = {c: rng.normal(0.4, 0.05, 10) for c in ("evo_linear", "evo_skip",
                                                    "td_linear", "td_skip")}
    r = ma.interaction(cells)
    expected = ((cells["td_skip"].mean() - cells["td_linear"].mean())
                - (cells["evo_skip"].mean() - cells["evo_linear"].mean()))
    assert r["estimate"] == pytest.approx(expected)
    se = math.sqrt(sum(np.var(v, ddof=1) / 10 for v in cells.values()))
    assert r["se"] == pytest.approx(se)
    assert 0 <= r["p"] <= 1 and r["ci95"][0] < r["estimate"] < r["ci95"][1]


def test_holm_step_down():
    adj = ma.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.20})
    assert adj == pytest.approx({"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.20})


def test_permutation_tests_detect_and_ignore():
    rng = np.random.default_rng(3)
    big = ma.permutation_two_sample(np.full(10, 0.6) + rng.normal(0, .01, 10),
                                    np.full(10, 0.4) + rng.normal(0, .01, 10),
                                    "greater", rng, n=5000)
    same = ma.permutation_two_sample(rng.normal(0, 1, 10), rng.normal(0, 1, 10),
                                     "two-sided", rng, n=5000)
    assert big < 0.001 and same > 0.01
    no_inter = {"evo_linear": rng.normal(.2, .02, 10), "evo_skip": rng.normal(.3, .02, 10),
                "td_linear": rng.normal(.5, .02, 10), "td_skip": rng.normal(.6, .02, 10)}
    inter = dict(no_inter, td_skip=no_inter["td_skip"] + 0.15)
    assert ma.permutation_interaction(inter, rng, n=3000) < 0.001
    assert ma.permutation_interaction(no_inter, rng, n=3000) > 0.01


def test_bradley_terry_recovers_ratings():
    rng = np.random.default_rng(4)
    players = ["p0", "p1", "p2", "expert"]
    true = {"p0": -200.0, "p1": 0.0, "p2": 150.0, "expert": 0.0}
    games = []
    for i, a in enumerate(players):
        for b in players[i + 1:]:
            pa = 1 / (1 + 10 ** ((true[b] - true[a]) / 400))
            games += [(a, b, float(rng.random() < pa)) for _ in range(4000)]
    est = ma.bradley_terry(*ma.tally(games, players), players)
    for p in players:
        assert est[p] == pytest.approx(true[p], abs=25)


def _synthetic(effect_td=0.2, n_open=6, seeds=range(100, 110)):
    """Manifest + games where td beats evo by ``effect_td`` vs expert."""
    rng = np.random.default_rng(5)
    base = {"evo_linear": 0.2, "evo_skip": 0.2, "evo_neat": 0.15,
            "td_linear": 0.2 + effect_td, "td_skip": 0.25 + effect_td}
    champs = [{"name": f"{c}_s{s}", "condition": c, "seed": s, "sha256": "x",
               "finished": True} for c in CONDITIONS for s in seeds]
    openings = [f"ballot_test_{i:02d}" for i in range(n_open)]
    games = []
    strength = {c["name"]: base[c["condition"]] + rng.normal(0, 0.03) for c in champs}
    strength.update({"expert": 0.5, "basic": 0.3})
    names = list(strength)

    def play(a, b, depth):
        a, b = sorted((a, b))
        for o in openings:
            for a_is_p1 in (True, False):
                pa = 0.5 + (strength[a] - strength[b]) + 0.01 * (depth - 4)
                s = 1.0 if rng.random() < pa - 0.25 else (0.0 if rng.random() < 0.5 else 0.5)
                games.append({"a": a, "b": b, "depth": depth, "opening_id": o,
                              "a_is_p1": a_is_p1, "score_a": s})
    for c in champs:
        for d in (2, 6, 8):
            play(c["name"], "expert", d)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            play(a, b, 4)
    endgame = [{"player": n, "error_rate": 0.1} for n in names]
    manifest = {"eval_version": "t", "split": "dev", "git": {"commit": "0" * 40},
                "openings": openings, "champions": champs}
    return manifest, games, endgame


def test_full_analysis_on_synthetic_data(monkeypatch):
    monkeypatch.setattr(ma, "PERMUTATIONS", 2000)
    monkeypatch.setattr(ma, "BOOTSTRAP", 30)
    manifest, games, endgame = _synthetic()
    r = ma.analyse(manifest, games, endgame)
    assert set(r["confirmatory"]) == {"H1a", "H1b", "H2", "H3"}
    assert r["confirmatory"]["H1a"]["reject"] and r["confirmatory"]["H1b"]["reject"]
    assert r["confirmatory"]["H1a"]["estimate"] > 0.1
    assert not r["incomplete_matches"]
    assert set(r["ratings"]["players"]) == {c["name"] for c in manifest["champions"]} | set(REFERENCES)
    assert r["ratings"]["players"]["expert"]["elo"] == 0
    assert r["ratings"]["conditions"]["td_skip"]["elo"] > r["ratings"]["conditions"]["evo_skip"]["elo"]
    text = ma.report(r)
    assert "Confirmatory tests" in text and "| H3 |" in text and "Depth transfer" in text


def test_eval_plan_and_test_split_guard():
    from argparse import Namespace

    from experiments import main_eval as me

    champs = [{"name": f"{c}_s{s}"} for c in CONDITIONS for s in me.REGISTERED_SEEDS]
    keys = me.plan_matches(champs, me.BLOCKS)
    k = len(champs)
    assert len(keys) == len(set(keys))
    # primary + depth sweep + round robin, with the primary match shared.
    assert len(keys) == k + 3 * k + (k + 2) * (k + 1) // 2 - k
    clean = {"dirty": False, "eval_code_committed": True}
    ok = Namespace(openings=None, allow_incomplete=False)
    assert me.test_split_problems(clean, champs, ok) == []
    assert me.test_split_problems({"dirty": False, "eval_code_committed": False}, champs, ok)
    assert me.test_split_problems(clean, champs[:-1], ok)
    assert me.test_split_problems(clean, champs + [{"name": "evo_linear_s900"}], ok)
    assert me.test_split_problems(clean, champs, Namespace(openings=2, allow_incomplete=False))
