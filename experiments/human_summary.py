"""Summarise human study games as fixed in paper/HUMAN_GAMES_PROTOCOL.md.

    python3 experiments/human_summary.py               # table for the paper
    python3 experiments/human_summary.py --anonymised out.jsonl   # release file

Counts only study games with consent at Hard/Master, first two complete games
per player and level; resignations are losses for the human. Results are
from the program's point of view (W = program wins).
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GAMES = ROOT / "runs" / "human_games"
LEVELS = ("hard", "master")
PER_PLAYER = 2


def load(games_dir: Path) -> list[dict]:
    recs = [json.loads(p.read_text()) for p in sorted(games_dir.glob("*.json"))]
    return sorted(recs, key=lambda r: r["started"])


def select(recs: list[dict]):
    """(counted games, unfinished study games, informal pre-protocol games)."""
    study = [r for r in recs if r.get("study") and r.get("consent") and r["level"] in LEVELS]
    informal = [r for r in recs if not r.get("study") and r["moves"]]
    done = [r for r in study if r["human_result"] is not None]
    unfinished = [r for r in study if r["human_result"] is None and r["moves"]]
    taken = Counter()
    counted = []
    for r in done:
        key = (r["player"].strip().lower() or f"anon-{r['id']}", r["level"])
        if taken[key] < PER_PLAYER:
            taken[key] += 1
            counted.append(r)
    return counted, unfinished, informal


def program_result(r: dict) -> str:
    return {"loss": "W", "draw": "D", "win": "L"}[r["human_result"]]


def table(counted: list[dict]) -> str:
    rows = defaultdict(Counter)
    for r in counted:
        for group in ((r["level"], "all"), (r["level"], r.get("strength") or "not given")):
            rows[group][program_result(r)] += 1
    lines = ["| Level | Player strength | Games | Program W | D | L |", "|---|---|---|---|---|---|"]
    for (level, band), c in sorted(rows.items(), key=lambda kv: (LEVELS.index(kv[0][0]),
                                                                  kv[0][1] != "all", kv[0][1])):
        n = sum(c.values())
        lines.append(f"| {level} | {band} | {n} | {c['W']} | {c['D']} | {c['L']} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--games", type=Path, default=GAMES)
    p.add_argument("--anonymised", type=Path, help="write counted games as JSONL, P01.. ids")
    args = p.parse_args(argv)
    counted, unfinished, informal = select(load(args.games))
    players = sorted({r["player"].strip().lower() or f"anon-{r['id']}" for r in counted})
    print(f"Counted study games: {len(counted)} from {len(players)} players "
          f"(target >= 30 games, >= 10 players)")
    print(f"Unfinished study games: {len(unfinished)}; informal pre-protocol games: "
          f"{len(informal)}")
    if counted:
        print(f"Median length: {statistics.median(len(r['moves']) for r in counted):.0f} plies\n")
        print(table(counted))
    if args.anonymised:
        ids = {pl: f"P{i + 1:02d}" for i, pl in enumerate(players)}
        with open(args.anonymised, "w") as f:
            for r in counted:
                pl = r["player"].strip().lower() or f"anon-{r['id']}"
                f.write(json.dumps({"player": ids[pl], "strength": r.get("strength") or None,
                                    "level": r["level"], "human_color": r["human_color"],
                                    "moves": r["moves"], "result": r["result"],
                                    "end_reason": r.get("end_reason"),
                                    "agent": r["agent"]}) + "\n")
        print(f"\nwrote {args.anonymised}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
