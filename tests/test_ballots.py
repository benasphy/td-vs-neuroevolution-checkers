"""The ACF 3-move ballot suite: legality, distinctness and a frozen split."""

from ai.arena import pair_opening_tasks
from ai.ballots import BALLOT_SUITE_VERSION, BALLOTS, get_ballot_openings
from checkers.bitboard import Position


def _key(pos):
    return (pos.m1, pos.k1, pos.m2, pos.k2, pos.turn)


def test_three_ply_count_matches_pask():
    # Pask (Logical Checkers Book 5, Ch. 35): 302 ways to play the first
    # three moves. Agreement checks movegen and the notation mapping together.
    pos = Position.initial()
    count = sum(len(p2.legal_moves())
                for m1 in pos.legal_moves() for p1 in [pos.apply(m1)]
                for m2 in p1.legal_moves() for p2 in [p1.apply(m2)])
    assert count == 302


def test_deck_is_legal_and_distinct():
    openings = get_ballot_openings("all")
    assert len(BALLOTS) == len(set(BALLOTS)) == len(openings) == 156
    assert len({_key(op.position) for op in openings}) == 156
    assert all(op.position.turn == 2 and len(op.move_history) == 3 for op in openings)
    assert all(op.position.legal_moves() for op in openings)


def test_split_is_disjoint_balanced_and_frozen():
    dev, test = get_ballot_openings("dev"), get_ballot_openings("test")
    assert len(dev) == len(test) == 78
    assert not {op.name for op in dev} & {op.name for op in test}
    assert {op.name for op in dev} | {op.name for op in test} == set(BALLOTS)
    # Changing these pins would silently move ballots between halves.
    assert dev[0].name == "9-13 24-20 6-9"
    assert test[0].name == "9-13 22-18 10-15"
    assert dev[-1].name == "12-16 23-18 16-19"


def test_match_records_carry_ballot_suite():
    ops = get_ballot_openings("dev", 2)
    tasks = pair_opening_tasks(("random",), ("random",), ops, base_seed=1)
    assert len(tasks) == 4
    assert {t.meta["opening_suite"] for t in tasks} == {BALLOT_SUITE_VERSION}


def test_probe_suite_selects_dev_ballots():
    from argparse import Namespace

    from experiments.phase0_learn import probe_openings

    dev = probe_openings(Namespace(probe_suite="ballots-dev", probe_openings=8))
    assert [o.name for o in dev] == [o.name for o in get_ballot_openings("dev")]
    assert len(probe_openings(Namespace(probe_suite="validation", probe_openings=8))) == 8
    assert len(probe_openings(Namespace(probe_openings=8))) == 8  # pilot checkpoints
