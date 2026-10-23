"""Build or resume the endgame database (perfect-play win/loss/draw).

    caffeinate -i python3 experiments/build_egdb.py --max-pieces 6

Safe to stop (Ctrl-C) or lose power at any time: each finished piece
composition is saved atomically and skipped on the next run, so rerunning the
same command continues where it stopped. Ctrl-C takes effect when the current
composition finishes. Per-composition results go to ``<dir>/stats.jsonl``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import checkers_rs  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dir", default="egdb")
    p.add_argument("--max-pieces", type=int, default=6)
    p.add_argument("--threads", type=int, default=0, help="0 = all cores")
    p.add_argument("--check", type=int, default=200_000,
                   help="random consistency checks after the build (0 = skip)")
    args = p.parse_args(argv)
    start = time.time()
    built = checkers_rs.egdb_build(args.dir, args.max_pieces, args.threads)
    print(f"built {built} composition groups in {time.time() - start:.0f}s", flush=True)
    if args.check:
        probe = checkers_rs.Egdb(args.dir, args.max_pieces)
        bad = probe.check(args.check, 1)
        print(f"consistency check: {bad} of {args.check} random positions inconsistent")
        if bad:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
