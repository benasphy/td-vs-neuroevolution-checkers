"""Versioned, disjoint opening suites for the research protocol.

Provides deterministic, reproducible opening positions for paired matches:
- Training openings (32 four-ply positions): fitness and HOF games.
- Calibration openings (32 disjoint four-ply positions): reference ladder only.
- Validation openings (32 disjoint four-ply positions): champion selection.
- Test openings (32 disjoint four-ply positions): one final evaluation only.

Version 4 deliberately excludes every position used by the previous v3 suites,
including all two-ply positions exposed by historical test artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass

from checkers.bitboard import Position, Move

OPENING_SUITE_VERSION = "american-checkers-split-v4-fresh"


@dataclass(frozen=True)
class Opening:
    id: str
    name: str
    position: Position
    move_history: tuple[Move, ...]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "turn": self.position.turn,
            "moves": [(m.fr, m.to, m.cap, m.path) for m in self.move_history],
        }


def _generate_all_2ply_openings() -> list[tuple[str, tuple[Move, ...], Position]]:
    """Generate all 49 legal 2-ply opening positions from the initial board."""
    initial = Position.initial()
    openings = []
    p1_moves = sorted(initial.legal_moves(), key=lambda m: (m.fr, m.to))
    for m1 in p1_moves:
        p1_pos = initial.apply(m1)
        p2_moves = sorted(p1_pos.legal_moves(), key=lambda m: (m.fr, m.to))
        for m2 in p2_moves:
            p2_pos = p1_pos.apply(m2)
            name = f"{m1.fr}-{m1.to}/{m2.fr}-{m2.to}"
            openings.append((name, (m1, m2), p2_pos))
    return openings


def _position_key(position: Position) -> tuple[int, int, int, int, int, int]:
    return (position.m1, position.k1, position.m2, position.k2,
            position.turn, position.hmc)


def _generate_all_4ply_openings():
    candidates = []
    seen = set()
    for prefix, history, pos in _generate_all_2ply_openings():
        for m3 in sorted(pos.legal_moves(), key=lambda m: (m.fr, m.to, m.cap)):
            p3 = pos.apply(m3)
            for m4 in sorted(p3.legal_moves(), key=lambda m: (m.fr, m.to, m.cap)):
                p4 = p3.apply(m4)
                key = _position_key(p4)
                if key in seen or not p4.legal_moves():
                    continue
                seen.add(key)
                name = f"{prefix}/{m3.fr}-{m3.to}/{m4.fr}-{m4.to}"
                candidates.append((name, history + (m3, m4), p4))
    return candidates


def _build_suites() -> tuple[list[Opening], list[Opening], list[Opening],
                             list[Opening]]:
    all_2ply = _generate_all_2ply_openings()
    candidates = _generate_all_4ply_openings()

    # Reserve all historical v3 positions. v3 used every two-ply candidate and
    # 64 stratified four-ply positions split between training and calibration.
    reserved = {_position_key(position) for _, _, position in all_2ply}
    old_count = 32
    old_indices = [2 * i * len(candidates) // (2 * old_count)
                   for i in range(old_count)]
    old_indices += [(2 * i + 1) * len(candidates) // (2 * old_count)
                    for i in range(old_count)]
    reserved.update(_position_key(candidates[index][2]) for index in old_indices)

    fresh = [candidate for candidate in candidates
             if _position_key(candidate[2]) not in reserved]
    total = 4 * 32
    if len(fresh) < total:
        raise RuntimeError("Not enough fresh four-ply openings")
    selected = [fresh[index * len(fresh) // total] for index in range(total)]

    def build(prefix: str, slot: int) -> list[Opening]:
        suite = selected[slot::4]
        return [Opening(f"{prefix}_{index:02d}", name, position, history)
                for index, (name, history, position) in enumerate(suite)]

    return (build("train", 0), build("cal", 1),
            build("val", 2), build("test", 3))


_TRAIN_OPENINGS, _CALIBRATION_OPENINGS, _VAL_OPENINGS, _TEST_OPENINGS = _build_suites()
_ALL_OPENINGS = {
    op.id: op for op in (_TRAIN_OPENINGS + _CALIBRATION_OPENINGS +
                         _VAL_OPENINGS + _TEST_OPENINGS)
}


def _take(suite: list[Opening], count: int | None, name: str) -> list[Opening]:
    if count is None:
        return list(suite)
    if count < 0 or count > len(suite):
        raise ValueError(f"Requested {count} {name} openings; suite has {len(suite)}")
    return list(suite[:count])


def get_training_openings(count: int | None = None) -> list[Opening]:
    """Return frozen fitness openings (up to 32 positions)."""
    return _take(_TRAIN_OPENINGS, count, "training")


def get_calibration_openings(count: int | None = None) -> list[Opening]:
    """Return frozen reference-ladder openings (up to 32 positions)."""
    return _take(_CALIBRATION_OPENINGS, count, "calibration")


def get_validation_openings(count: int | None = None) -> list[Opening]:
    """Return frozen development/champion-selection openings (up to 32)."""
    return _take(_VAL_OPENINGS, count, "validation")


def get_test_openings(count: int | None = None) -> list[Opening]:
    """Return frozen held-out test openings (up to 32 positions)."""
    return _take(_TEST_OPENINGS, count, "test")


def get_opening_by_id(opening_id: str) -> Opening | None:
    return _ALL_OPENINGS.get(opening_id)
