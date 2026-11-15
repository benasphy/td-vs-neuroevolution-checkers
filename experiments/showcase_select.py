"""Pick the showcase network: candidate champions vs the expert, both sides
probing the 6-piece endgame database, on the dev ballots (never test).

    python3 experiments/showcase_select.py runs/main/td_skip_s102 runs/main/td_skip_s107 \\
        --depth 8 --workers 5

Not part of the preregistered analysis. Each candidate plays every dev ballot
with both colours (156 games) at a fixed depth, so results are deterministic
(``--seconds`` plays timed games instead, as in play.py; not deterministic).
Each worker loads the database once (~650 MB RAM per worker).
"""

from __future__ import annotations

import argparse
import gzip
import pickle
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import checkers_rs  # noqa: E402

from ai.ballots import get_ballot_openings  # noqa: E402
from ai.ladder import load_neat_config  # noqa: E402
from ai.rust_backend import network_agent, pos_tuple  # noqa: E402
from checkers.game import CheckersGame  # noqa: E402

MAX_PLIES = 200
_W: dict = {}


def _init(runs, depth, egdb_dir, seconds=None):
    db = checkers_rs.Egdb(egdb_dir, 6)
    if seconds:
        depth = 64  # iterative deepening until the time limit
    _W["agents"] = {"expert": checkers_rs.Agent.expert(depth, seconds).with_egdb(db)}
    for run in runs:
        with gzip.open(Path(run) / "checkpoint.pkl.gz", "rb") as f:
            config = load_neat_config(pickle.load(f)["args"]["config"])
        with gzip.open(Path(run) / "latest_champion.pkl.gz", "rb") as f:
            genome = pickle.load(f)
        _W["agents"][run] = network_agent(genome, config, depth, seconds).with_egdb(db)
    _W["openings"] = {op.id: op for op in get_ballot_openings("dev")}


def _play(task):
    run, opening_id, net_is_p1 = task
    op = _W["openings"][opening_id]
    game = CheckersGame(initial_pos=op.position, initial_moves=op.move_history)
    net, exp = _W["agents"][run], _W["agents"]["expert"]
    p1, p2 = (net, exp) if net_is_p1 else (exp, net)
    winner, reason, plies, *_ = checkers_rs.play_game(
        p1, 1, p2, 2, pos_tuple(game.position), list(game.hash_history),
        len(game.move_history), MAX_PLIES)
    if winner <= 0:
        score = 0.5
    else:
        score = 1.0 if (winner == 1) == net_is_p1 else 0.0
    return run, score, reason


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+")
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--seconds", type=float,
                   help="time per move instead of a fixed depth (not deterministic)")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--egdb", default="egdb")
    args = p.parse_args(argv)
    ids = [op.id for op in get_ballot_openings("dev")]
    tasks = [(r, i, c) for r in args.runs for i in ids for c in (True, False)]
    res = defaultdict(lambda: [0, 0, 0])  # wins, draws, losses for the network
    with ProcessPoolExecutor(args.workers, initializer=_init,
                             initargs=(args.runs, args.depth, args.egdb, args.seconds)) as ex:
        for n, (run, score, _) in enumerate(ex.map(_play, tasks, chunksize=2), 1):
            res[run][{1.0: 0, 0.5: 1, 0.0: 2}[score]] += 1
            if n % 50 == 0:
                print(f"  {n}/{len(tasks)}", flush=True)
    limit = f"{args.seconds} s/move" if args.seconds else f"depth {args.depth}"
    print(f"\nvs expert, both + 6-piece DB, {limit}, dev ballots x 2 colours")
    for run in args.runs:
        w, d, l = res[run]
        print(f"  {Path(run).name:16s} score {(w + d / 2) / (w + d + l):.3f}  (W{w} D{d} L{l})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
