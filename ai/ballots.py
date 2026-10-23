"""The ACF 3-move ballot deck (156 openings) as an opening suite.

Tournament checkers starts each game pair from a ballot: Black's first move,
White's reply and Black's second move, then the players swap colors. The deck
is the 174 sound, non-transposing 3-move sequences minus 18 judged unsound
(R. Pask, *Logical Checkers Book 5*, Ch. 35 and Appendix 6). Every ballot here
is legal under ``checkers.bitboard`` and reaches a distinct position.

Notation is standard: Black (engine player 1, moves first) starts on 1-12,
and standard square ``n`` is engine square ``32 - n``. Captures are written
with ``-`` as in the source.

The deck is split once into two frozen halves, stratified by first move,
with membership decided by a SHA-256 of the ballot text (no RNG):
- ``dev``: 78 ballots for probes, pilots and champion selection;
- ``test``: 78 ballots reserved for final held-out evaluation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from checkers.bitboard import Move, Position
from ai.openings import Opening

BALLOT_SUITE_VERSION = "acf-3move-156-v1"

BALLOTS = (
    "9-13 21-17 5-9", "9-13 21-17 6-9", "9-13 22-17 13-22", "9-13 22-18 6-9", "9-13 22-18 10-14", "9-13 22-18 10-15",
    "9-13 22-18 11-15", "9-13 22-18 11-16", "9-13 22-18 12-16", "9-13 23-18 5-9", "9-13 23-18 6-9", "9-13 23-18 10-15",
    "9-13 23-18 11-15", "9-13 23-18 11-16", "9-13 23-18 12-16", "9-13 23-19 5-9", "9-13 23-19 6-9", "9-13 23-19 10-14",
    "9-13 23-19 10-15", "9-13 23-19 11-16", "9-13 24-19 5-9", "9-13 24-19 6-9", "9-13 24-19 10-14", "9-13 24-19 11-15",
    "9-13 24-19 11-16", "9-13 24-20 5-9", "9-13 24-20 6-9", "9-13 24-20 10-14", "9-13 24-20 10-15", "9-13 24-20 11-15",
    "9-13 24-20 11-16", "9-14 22-17 5-9", "9-14 22-17 6-9", "9-14 22-17 11-15", "9-14 22-17 11-16", "9-14 22-18 5-9",
    "9-14 22-18 10-15", "9-14 22-18 11-15", "9-14 22-18 11-16", "9-14 23-18 14-23", "9-14 23-19 5-9", "9-14 23-19 11-16",
    "9-14 23-19 14-18", "9-14 24-19 5-9", "9-14 24-19 11-15", "9-14 24-19 11-16", "9-14 24-20 5-9", "9-14 24-20 10-15",
    "9-14 24-20 11-15", "9-14 24-20 11-16", "10-14 22-17 7-10", "10-14 22-17 9-13", "10-14 22-17 11-15", "10-14 22-17 11-16",
    "10-14 22-17 14-18", "10-14 22-18 6-10", "10-14 22-18 7-10", "10-14 22-18 11-15", "10-14 22-18 11-16", "10-14 22-18 12-16",
    "10-14 23-18 14-23", "10-14 23-19 6-10", "10-14 23-19 7-10", "10-14 23-19 11-15", "10-14 23-19 11-16", "10-14 23-19 14-18",
    "10-14 24-19 6-10", "10-14 24-19 7-10", "10-14 24-19 11-16", "10-14 24-19 14-18", "10-14 24-20 6-10", "10-14 24-20 7-10",
    "10-14 24-20 11-15", "10-14 24-20 11-16", "10-14 24-20 14-18", "10-15 21-17 6-10", "10-15 21-17 7-10", "10-15 21-17 9-13",
    "10-15 21-17 11-16", "10-15 21-17 15-18", "10-15 22-17 6-10", "10-15 22-17 7-10", "10-15 22-17 9-13", "10-15 22-17 11-16",
    "10-15 22-17 15-19", "10-15 22-18 15-22", "10-15 23-18 6-10", "10-15 23-18 7-10", "10-15 23-18 9-14", "10-15 23-18 11-16",
    "10-15 23-18 12-16", "10-15 23-19 6-10", "10-15 23-19 7-10", "10-15 23-19 11-16", "10-15 24-19 15-24", "10-15 24-20 6-10",
    "10-15 24-20 7-10", "10-15 24-20 15-19", "11-15 21-17 8-11", "11-15 21-17 9-13", "11-15 21-17 9-14", "11-15 21-17 15-19",
    "11-15 22-17 8-11", "11-15 22-17 9-13", "11-15 22-17 15-18", "11-15 22-17 15-19", "11-15 22-18 15-22", "11-15 23-18 8-11",
    "11-15 23-18 9-14", "11-15 23-18 10-14", "11-15 23-18 12-16", "11-15 23-18 15-19", "11-15 23-19 8-11", "11-15 23-19 9-13",
    "11-15 23-19 9-14", "11-15 24-19 15-24", "11-15 24-20 8-11", "11-15 24-20 12-16", "11-15 24-20 15-18", "11-16 21-17 7-11",
    "11-16 21-17 8-11", "11-16 21-17 9-13", "11-16 21-17 9-14", "11-16 21-17 16-20", "11-16 22-17 7-11", "11-16 22-17 8-11",
    "11-16 22-17 9-13", "11-16 22-17 16-20", "11-16 22-18 7-11", "11-16 22-18 8-11", "11-16 22-18 16-19", "11-16 22-18 16-20",
    "11-16 23-18 7-11", "11-16 23-18 8-11", "11-16 23-18 9-14", "11-16 23-18 10-14", "11-16 23-18 16-20", "11-16 23-19 16-23",
    "11-16 24-19 7-11", "11-16 24-19 8-11", "11-16 24-19 16-20", "11-16 24-20 7-11", "11-16 24-20 16-19", "12-16 21-17 9-13",
    "12-16 21-17 9-14", "12-16 21-17 16-19", "12-16 21-17 16-20", "12-16 22-17 16-19", "12-16 22-17 16-20", "12-16 22-18 16-19",
    "12-16 22-18 16-20", "12-16 23-18 16-19", "12-16 23-18 16-20", "12-16 24-19 16-20", "12-16 24-20 8-12", "12-16 24-20 10-15",
)


@dataclass(frozen=True)
class BallotOpening(Opening):
    suite: str = BALLOT_SUITE_VERSION


def _std_move(pos: Position, text: str) -> Move:
    a, b = (int(x) for x in text.split("-"))
    matches = [m for m in pos.legal_moves() if 32 - m.fr == a and 32 - m.to == b]
    if len(matches) != 1:
        raise ValueError(f"{text}: {len(matches)} matching legal moves")
    return matches[0]


def ballot_opening(ballot: str, opening_id: str) -> BallotOpening:
    pos, history = Position.initial(), []
    for text in ballot.split():
        mv = _std_move(pos, text)
        history.append(mv)
        pos = pos.apply(mv)
    return BallotOpening(opening_id, ballot, pos, tuple(history))


def _digest(ballot: str) -> str:
    return hashlib.sha256(ballot.encode()).hexdigest()


def _split() -> tuple[list[str], list[str]]:
    dev, test = [], []
    for first in dict.fromkeys(b.split()[0] for b in BALLOTS):
        group = sorted((b for b in BALLOTS if b.split()[0] == first), key=_digest)
        # Fill whichever half is smaller, so the split stays 78/78 overall.
        for b in group:
            (dev if len(dev) <= len(test) else test).append(b)
    return dev, test


_DEV, _TEST = _split()
_DEV_OPENINGS = [ballot_opening(b, f"ballot_dev_{i:02d}") for i, b in enumerate(_DEV)]
_TEST_OPENINGS = [ballot_opening(b, f"ballot_test_{i:02d}") for i, b in enumerate(_TEST)]


def get_ballot_openings(split: str = "dev", count: int | None = None) -> list[BallotOpening]:
    """Return the frozen ``dev`` or ``test`` half (``all`` = both, deck order)."""
    if split == "all":
        suite = [ballot_opening(b, f"ballot_{i:03d}") for i, b in enumerate(BALLOTS)]
    else:
        suite = {"dev": _DEV_OPENINGS, "test": _TEST_OPENINGS}[split]
    if count is not None:
        if not 0 <= count <= len(suite):
            raise ValueError(f"Requested {count} {split} ballots; suite has {len(suite)}")
        suite = suite[:count]
    return list(suite)
