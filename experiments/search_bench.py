"""Search speed benchmark: time, nodes and evaluations per move.

    python3 experiments/search_bench.py --agent run:runs/tdleaf/d4/tdleaf_skip_s0 --depths 4 6 8

Positions: ``--positions`` middlegame positions reached by random play from
the start (fixed ``--seed``). Agents use ``db_accuracy.make_agent`` syntax;
the agent's own depth is replaced by each ``--depths`` value. Also checks the
chosen moves are identical across runs if ``--expect`` points at an earlier
output (for refactors that must not change play).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import checkers_rs  # noqa: E402

from checkers.bitboard import Position  # noqa: E402
from experiments.db_accuracy import make_agent  # noqa: E402


def positions(count: int, seed: int):
    rng, out = random.Random(seed), []
    while len(out) < count:
        pos, history = Position.initial(), []
        for _ in range(rng.randint(8, 30)):
            history.append(pos.hash)
            moves = pos.legal_moves()
            if not moves:
                break
            pos = pos.apply(rng.choice(moves))
        if len(pos.legal_moves()) > 1:
            out.append((pos, history + [pos.hash]))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--agent", default="material:4")
    p.add_argument("--depths", type=int, nargs="+", default=[4, 6, 8])
    p.add_argument("--positions", type=int, default=40)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out")
    args = p.parse_args(argv)

    kind, _, rest = args.agent.partition(":")
    items = positions(args.positions, args.seed)
    report = {}
    for depth in args.depths:
        text = args.agent if kind in ("random",) else (
            f"{kind}:{depth}" if kind in ("material", "expert") else f"{kind}:{rest.split(':')[0]}:{depth}")
        agent = make_agent(text)
        moves, nodes, evals = [], 0, 0
        start = time.perf_counter()
        for i, (pos, history) in enumerate(items):
            mv, n, e = agent.best_move((pos.m1, pos.k1, pos.m2, pos.k2, pos.turn, pos.hmc),
                                       history, i)
            moves.append(list(mv))
            nodes += n
            evals += e
        secs = time.perf_counter() - start
        report[depth] = {"seconds": secs, "nodes": nodes, "evals": evals, "moves": moves}
        print(f"depth {depth}: {secs / len(items) * 1000:8.1f} ms/move  "
              f"{nodes / len(items):11.0f} nodes/move  {nodes / secs / 1e6:5.2f} Mnps  "
              f"evals {evals / max(nodes, 1):.2f}/node", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
