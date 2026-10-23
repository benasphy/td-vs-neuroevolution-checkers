"""Endgame database checks: independent solver, both Rust solvers, counts."""

import itertools
import json
from math import comb
from pathlib import Path

import pytest

from checkers.bitboard import Position

checkers_rs = pytest.importorskip("checkers_rs")

# Chinook's published position counts (no side to move; one side may be empty).
CHINOOK_COUNTS = {1: 120, 2: 6_972, 3: 261_224, 4: 7_092_774,
                  5: 148_688_232, 6: 2_503_611_964}


@pytest.fixture(scope="module")
def db4(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("egdb4"))
    checkers_rs.egdb_build(path, 4)
    return path


def _key(p):
    return (p.m1, p.k1, p.m2, p.k2, p.turn)


def _all_positions(max_pieces):
    """Every legal placement with 1..max_pieces pieces, both sides to move."""
    men1, men2 = range(4, 32), range(0, 28)  # men never stand on their crown row
    for n in range(1, max_pieces + 1):
        for a, b, c in itertools.product(range(n + 1), repeat=3):
            d = n - a - b - c
            if d < 0:
                continue
            for m1 in itertools.combinations(men1, a):
                for m2 in itertools.combinations([s for s in men2 if s not in m1], c):
                    rest = [s for s in range(32) if s not in m1 and s not in m2]
                    for k1 in itertools.combinations(rest, b):
                        for k2 in itertools.combinations([s for s in rest if s not in k1], d):
                            masks = [sum(1 << s for s in sq) for sq in (m1, k1, m2, k2)]
                            for turn in (1, 2):
                                yield Position(*masks, turn=turn)


def _python_solve(max_pieces):
    """Plain fixpoint iteration on the Python engine: +1/-1/0 for side to move."""
    children, value = {}, {}
    for p in _all_positions(max_pieces):
        mine = (p.m1 | p.k1) if p.turn == 1 else (p.m2 | p.k2)
        moves = p.legal_moves() if mine else []
        children[_key(p)] = [_key(p.apply(m)) for m in moves]
    changed = True
    while changed:
        changed = False
        for k, kids in children.items():
            if k in value:
                continue
            vals = [value.get(c) for c in kids]
            if -1 in vals:
                value[k] = 1
            elif all(v == 1 for v in vals):
                value[k] = -1
            else:
                continue
            changed = True
    return {k: value.get(k, 0) for k in children}


def test_matches_independent_python_solver(db4):
    probe = checkers_rs.Egdb(db4, 4)
    expected = _python_solve(3)
    assert len(expected) == 2 * sum(CHINOOK_COUNTS[n] for n in (1, 2, 3))
    mismatches = [k for k, v in expected.items()
                  if probe.value((*k, 0)) != v]
    assert not mismatches, mismatches[:5]


def test_retrograde_equals_iterative(tmp_path, db4):
    checkers_rs.egdb_build(str(tmp_path), 4, iterative=True)
    for table in sorted(tmp_path.glob("*/*.egdb")):
        other = table.relative_to(tmp_path)
        assert table.read_bytes() == (Path(db4) / other).read_bytes(), other


def _one_side_empty(n):
    """Placements of n pieces of a single colour, both colours."""
    return 2 * sum(comb(28, m) * comb(32 - m, n - m) for m in range(n + 1))


def test_stored_counts_match_chinook(db4):
    rows = [json.loads(line) for line in open(f"{db4}/stats.jsonl")]
    for n in (2, 3, 4):
        stored = sum(r["win"] + r["loss"] + r["draw"] for r in rows if r["pieces"] == n)
        assert stored + _one_side_empty(n) == CHINOOK_COUNTS[n]


def test_values_consistent_with_children(db4):
    probe = checkers_rs.Egdb(db4, 4)
    assert probe.check(20_000, 7) == 0


def test_resume_skips_finished_and_out_of_range(db4):
    assert checkers_rs.egdb_build(db4, 4) == 0
    probe = checkers_rs.Egdb(db4, 4)
    start = Position.initial()
    assert probe.value((start.m1, start.k1, start.m2, start.k2, 1, 0)) is None


def test_db_accuracy_tool(db4):
    from experiments import db_accuracy

    probe = checkers_rs.Egdb(db4, 4)
    items = db_accuracy.sample_positions(probe, 4, 60, seed=3, balanced=False)
    assert len(items) == 60
    assert all(len(set(values.values())) > 1 for _, values in items)
    again = db_accuracy.sample_positions(probe, 4, 60, seed=3, balanced=False)
    assert db_accuracy.set_digest(items) == db_accuracy.set_digest(again)
    rand = db_accuracy.score(None, items, seed=0)
    deep = db_accuracy.score(checkers_rs.Agent.benchmark(6), items, seed=0)
    assert 0 < rand["error_rate"] < 1
    assert deep["error_rate"] < rand["error_rate"]
    assert rand["ci95"][0] <= rand["error_rate"] <= rand["ci95"][1]
