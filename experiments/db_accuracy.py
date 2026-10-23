"""Move accuracy against perfect play, scored with the endgame database.

    python3 experiments/db_accuracy.py --agent random --agent material:4 \
        --agent run:runs/phase0_rust/d4_g300/linear_anchored_s0 --pieces 6

Test set: ``--positions`` positions drawn uniformly from all legal placements
with exactly ``--pieces`` pieces (both sides present, random side to move;
optionally ``--balanced`` = equal piece counts), kept only if *critical*: some
legal move is worse than the best one under perfect play. The set depends
only on ``--seed``, ``--pieces`` and ``--balanced``; its SHA-256 is reported.

A move is an error when it lowers the game-theoretic value (win -> draw/loss,
draw -> loss). The random mover's error rate is its exact expectation (share
of value-losing moves), not a sample. Values follow the pure rules: no
40-move or repetition draws (see ``engine/src/egdb.rs``).

Agents: ``random``, ``material:<depth>``, ``expert:<depth>``, ``run:<dir>[:<depth>]`` (the run's
latest champion, at the run's probe depth by default) or
``genome:<pkl.gz>:<config>:<depth>``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import pickle
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import checkers_rs  # noqa: E402

from ai.ladder import load_neat_config  # noqa: E402
from ai.rust_backend import network_agent  # noqa: E402
from checkers.bitboard import CROWN_MASK, Position  # noqa: E402


def sample_positions(db, pieces: int, count: int, seed: int, balanced: bool):
    """Uniform legal placements, kept if critical; returns [(pos, values)]."""
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        squares = rng.sample(range(32), pieces)
        masks = [0, 0, 0, 0]  # m1, k1, m2, k2
        for s in squares:
            masks[rng.randrange(4)] |= 1 << s
        m1, k1, m2, k2 = masks
        if m1 & CROWN_MASK[1] or m2 & CROWN_MASK[2] or not (m1 | k1) or not (m2 | k2):
            continue
        if balanced and bin(m1 | k1).count("1") != bin(m2 | k2).count("1"):
            continue
        pos = Position(m1, k1, m2, k2, turn=rng.choice((1, 2)))
        moves = pos.legal_moves()
        # Value of each move for the mover = minus the child's value.
        values = [-db.value(_tuple(pos.apply(m))) for m in moves]
        if len(set(values)) > 1:
            out.append((pos, dict(zip(((m.fr, m.to, m.cap) for m in moves), values))))
    return out


def _tuple(pos) -> tuple:
    return (pos.m1, pos.k1, pos.m2, pos.k2, pos.turn, 0)


def set_digest(items) -> str:
    h = hashlib.sha256()
    for pos, _ in items:
        h.update(repr(_tuple(pos)).encode())
    return h.hexdigest()


def make_agent(text: str):
    kind, _, rest = text.partition(":")
    if kind == "random":
        return None
    if kind == "material":
        return checkers_rs.Agent.benchmark(int(rest))
    if kind == "expert":
        return checkers_rs.Agent.expert(int(rest))
    if kind == "run":
        path, _, depth = rest.partition(":")
        with gzip.open(Path(path) / "checkpoint.pkl.gz", "rb") as f:
            run_args = pickle.load(f)["args"]
        with gzip.open(Path(path) / "latest_champion.pkl.gz", "rb") as f:
            genome = pickle.load(f)
        return network_agent(genome, load_neat_config(run_args["config"]),
                             int(depth or run_args["probe_depth"]))
    if kind == "genome":
        path, config, depth = rest.split(":")
        with gzip.open(path, "rb") as f:
            genome = pickle.load(f)
        return network_agent(genome, load_neat_config(config), int(depth))
    raise ValueError(f"unknown agent {text!r}")


def wilson(errors: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = errors / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def score(agent, items, seed: int) -> dict:
    """Error rates overall and by the position's perfect-play value."""
    by_best = {1: [0.0, 0], 0: [0.0, 0]}  # best value -> [errors, positions]
    for i, (pos, values) in enumerate(items):
        best = max(values.values())
        if agent is None:
            err = sum(v < best for v in values.values()) / len(values)
        else:
            mv, _, _ = agent.best_move(_tuple(pos), [], seed + i)
            err = float(values[(mv[0], mv[1], mv[2])] < best)
        by_best[best][0] += err
        by_best[best][1] += 1
    errors = sum(e for e, _ in by_best.values())
    lo, hi = wilson(errors, len(items))
    return {
        "positions": len(items), "error_rate": errors / len(items),
        "ci95": [lo, hi],
        "win_kept": 1 - by_best[1][0] / by_best[1][1] if by_best[1][1] else None,
        "draw_kept": 1 - by_best[0][0] / by_best[0][1] if by_best[0][1] else None,
        "win_positions": by_best[1][1], "draw_positions": by_best[0][1],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--agent", action="append", required=True)
    p.add_argument("--db", default="egdb")
    p.add_argument("--pieces", type=int, default=6)
    p.add_argument("--positions", type=int, default=2000)
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", help="write results as JSON")
    args = p.parse_args(argv)

    db = checkers_rs.Egdb(args.db, args.pieces)
    items = sample_positions(db, args.pieces, args.positions, args.seed, args.balanced)
    digest = set_digest(items)
    print(f"{len(items)} critical {args.pieces}-piece positions"
          f"{' (balanced)' if args.balanced else ''}, set sha256 {digest[:16]}")
    results = {}
    for text in args.agent:
        r = score(make_agent(text), items, args.seed)
        results[text] = r
        wk = "-" if r["win_kept"] is None else f"{r['win_kept']:.3f}"
        dk = "-" if r["draw_kept"] is None else f"{r['draw_kept']:.3f}"
        print(f"{text:60s} error {r['error_rate']:.3f} "
              f"[{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]  win kept {wk}  draw kept {dk}",
              flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(
            {"args": vars(args), "set_sha256": digest, "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
