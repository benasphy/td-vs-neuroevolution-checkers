"""Compare alpha-beta move choices with exact, unpruned values."""

from types import SimpleNamespace

import pytest

from ai.search import MATE, Searcher, material_eval
from checkers.bitboard import Position
from checkers.game import MAX_HMC_PLIES


def test_fail_low_bound_is_not_an_exact_root_tie():
    class Node:
        def __init__(self, key, value, children=()):
            self.hash, self.hmc, self.value = key, 0, value
            self.children = children

        def legal_moves(self):
            return [SimpleNamespace(fr=self.hash, to=i, cap=0)
                    for i in range(len(self.children) or 1)]

        def apply(self, move):
            return self.children[move.to]

    a = Node(2, -1, [Node(4, 1), Node(5, 1)])
    b = Node(3, 0, [Node(6, 1), Node(7, -1)])
    root = Node(1, 0, [a, b])
    # Exact values: A=+1, B=-1. B's first reply can return a bound of +1.
    for seed in range(100):
        assert Searcher(lambda p: p.value, depth=2, seed=seed).best_move(root).to == 0


def _minimax(pos, depth, ply, history):
    moves = pos.legal_moves()
    if not moves:
        return -(MATE - ply)
    if pos.hmc >= MAX_HMC_PLIES or history.count(pos.hash) >= 2:
        return 0.0
    if (depth <= 0 and not moves[0].cap) or ply >= 100:
        return material_eval(pos)
    child_depth = depth if len(moves) == 1 and depth > 0 else depth - 1
    return max(-_minimax(pos.apply(move), child_depth, ply + 1,
                         history + [pos.hash]) for move in moves)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_checkers_moves_match_exhaustive_minimax(depth):
    import random

    rng = random.Random(183)
    pos = Position.initial()
    history = []
    positions = []
    for ply in range(24):
        moves = pos.legal_moves()
        if not moves:
            break
        if ply % 4 == 0:
            positions.append((pos, history[:]))
        history.append(pos.hash)
        pos = pos.apply(rng.choice(moves))
    for pos, history in positions:
        moves = pos.legal_moves()
        values = {move: -_minimax(pos.apply(move), depth - 1, 1,
                                 history + [pos.hash]) for move in moves}
        for seed in range(4):
            searcher = Searcher(material_eval, depth=depth, seed=seed, tt_max=8)
            selected = searcher.best_move(pos, history + [pos.hash])
            assert values[selected] == max(values.values())
            assert len(searcher.tt) <= 8
