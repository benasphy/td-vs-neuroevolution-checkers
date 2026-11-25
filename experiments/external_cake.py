"""External yardstick: our players against Cake (paper/REVISION_PLAN.md, D).

NOT preregistered. Cake is Martin Fierz's English-checkers engine; the GPL
fork 1.22 (2005) ships with the Capers GUI (github.com/hungerburg/capers,
commit 90cf176). Cake is not part of this repository; build it as a shared
library with its opening book disabled (see ``paper/REVISION_PLAN.md`` D for
the exact commands) and pass ``--lib``. Cake keeps its 4-piece database.

Every game: one dev ballot, both colours, 200-ply cap, same draw rules as the
main evaluation (threefold repetition, 40-move rule via the game object).
Our side moves with ``checkers_rs.Agent.best_move`` (fixed depth, seeded
tie-breaking); Cake searches to a fixed nominal depth (its own extensions
apply, so its depth is not comparable to ours). Cake deepens in odd steps
(1, 3, 5, ...) and stops at the first step >= the requested depth, so
requested depths 2 and 3 run the same search. Each Cake move is checked
against our legal-move list and must match exactly one legal move.

    python3 experiments/external_cake.py --lib <libcake.dylib> --cake-depths 2,4,6

Resumable: games are appended to ``<out>/games.jsonl`` and skipped on rerun.
"""

from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai.ballots import get_ballot_openings  # noqa: E402
from checkers.game import CheckersGame  # noqa: E402
from experiments.main_eval import CONDITIONS, append_jsonl, find_champions, read_jsonl  # noqa: E402

MAX_PLIES = 200
BLACK, WHITE = 2, 1                 # Cake's colours; Black (squares 1-12) = our player 1
# Cake bit -> standard square (cakepp.c, movetonotation)
CAKE_SQUARE = [4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9, 16, 15, 14, 13,
               20, 19, 18, 17, 24, 23, 22, 21, 28, 27, 26, 25, 32, 31, 30, 29]
OUR_TO_CAKE = [CAKE_SQUARE.index(32 - k) for k in range(32)]  # our index k = 32 - square

_lib = None


def lib(path: str):
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(path)
        u = ctypes.POINTER(ctypes.c_uint)
        _lib.cw_move.argtypes = [u, u, u, u, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_char_p]
        _lib.cw_init()
    return _lib


def to_cake(bits: int) -> int:
    return sum(1 << OUR_TO_CAKE[k] for k in range(32) if bits >> k & 1)


def cake_key(pos) -> tuple:
    return (to_cake(pos.m1), to_cake(pos.k1), to_cake(pos.m2), to_cake(pos.k2))


def cake_move(libpath: str, game: CheckersGame, depth: int, reset: bool):
    pos = game.position
    bm, bk, wm, wk = (ctypes.c_uint(x) for x in cake_key(pos))
    info = ctypes.create_string_buffer(256)
    lib(libpath).cw_move(bm, bk, wm, wk, BLACK if pos.turn == 1 else WHITE, depth,
                         int(reset), info)
    target = (bm.value, bk.value, wm.value, wk.value)
    matches = [mv for mv in pos.legal_moves() if cake_key(pos.apply(mv)) == target]
    if len(matches) != 1:
        raise RuntimeError(f"Cake move matched {len(matches)} legal moves: "
                           f"{info.value.decode(errors='replace')}")
    return matches[0]


def play(task) -> dict:
    """One game; ``task`` is a dict (picklable)."""
    import checkers_rs  # noqa: F401

    from ai.ladder import load_neat_config
    from ai.rust_backend import make_rust_agent, network_agent, pos_tuple
    op = next(o for o in get_ballot_openings("dev") if o.id == task["opening_id"])
    if task["player"] in ("expert", "basic"):
        agent = make_rust_agent(("expert" if task["player"] == "expert" else "material",
                                 task["depth"]))
    else:
        with gzip.open(task["path"], "rb") as f:
            agent = network_agent(pickle.load(f), load_neat_config(task["config"]),
                                  task["depth"])
    game = CheckersGame(initial_pos=op.position, initial_moves=op.move_history)
    ours = 1 if task["ours_p1"] else 2
    plies, first_cake, nodes = len(game.move_history), True, 0
    seed = task["seed"]
    while not game.is_game_over() and plies < MAX_PLIES:
        if game.position.turn == ours:
            (fr, to, cap, _path), n, _ = agent.best_move(
                pos_tuple(game.position), list(game.hash_history), (seed + plies) & 0xFFFFFFFF)
            nodes += n
            mv = next(m for m in game.position.legal_moves()
                      if (m.fr, m.to, m.cap) == (fr, to, cap))
        else:
            mv = cake_move(task["lib"], game, task["cake_depth"], first_cake)
            first_cake = False
        game.make_engine_move(mv)
        plies += 1
    winner = game.get_winner() if game.is_game_over() else 0
    score = 1.0 if winner == ours else (0.5 if winner == 0 else 0.0)
    reason = ("natural" if game.is_game_over() and winner else
              (game.draw_reason() or "max_plies"))
    return {k: task[k] for k in ("player", "condition", "depth", "cake_depth", "opening_id",
                                 "ours_p1", "seed")} | {
        "score": score, "winner": winner, "plies": plies, "reason": reason, "nodes": nodes}


def game_id(r) -> tuple:
    return (r["player"], r["depth"], r["cake_depth"], r["opening_id"], r["ours_p1"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lib", required=True, help="Cake shared library (libcake.dylib)")
    p.add_argument("--runs", type=Path, default=Path("runs/main"))
    p.add_argument("--out", type=Path, default=Path("runs/external_cake"))
    p.add_argument("--players", default="expert,basic,all",
                   help="comma list: expert, basic, a run name, or 'all' (50 champions)")
    p.add_argument("--depth", type=int, default=4, help="our search depth")
    p.add_argument("--cake-depths", default="2,4,6")
    p.add_argument("--openings", type=int, default=None, help="first N dev ballots")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args(argv)
    libpath = str(Path(args.lib).resolve())
    champions = {c["name"]: c for c in find_champions(args.runs, False)}
    names = []
    for item in args.players.split(","):
        names += sorted(champions) if item == "all" else [item]
    openings = get_ballot_openings("dev", args.openings)
    tasks = []
    for cd in (int(x) for x in args.cake_depths.split(",")):
        for name in names:
            c = champions.get(name, {})
            for op in openings:
                for ours_p1 in (True, False):
                    key = f"{name}/{args.depth}/{cd}/{op.id}"
                    tasks.append({
                        "player": name, "condition": c.get("condition", name),
                        "path": c.get("path"), "config": c.get("config"),
                        "depth": args.depth, "cake_depth": cd, "opening_id": op.id,
                        "ours_p1": ours_p1, "lib": libpath,
                        "seed": int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)})
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "games.jsonl"
    done = {game_id(r) for r in read_jsonl(path)}
    todo = [t for t in tasks if game_id(t) not in done]
    print(f"games: {len(done)} done, {len(todo)} to play", flush=True)
    try:
        with ProcessPoolExecutor(args.workers) as ex:
            batch = []
            for i, r in enumerate(ex.map(play, todo, chunksize=2), 1):
                batch.append(r)
                if len(batch) >= 60 or i == len(todo):
                    append_jsonl(path, batch)
                    batch = []
                    print(f"  {len(done) + i}/{len(tasks)}", flush=True)
    except KeyboardInterrupt:
        print("\nPaused. Rerun the same command to resume.", flush=True)
        return 130
    print("Done.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
