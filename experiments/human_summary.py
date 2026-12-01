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
# Two different people used the same nickname (confirmed by the organiser on
# 2026-12-01). Games from the second person get their own key, by start time.
SAME_NICKNAME = {"benjamin": ("2026-12-01", "benjamin-2")}


def load(games_dir: Path) -> list[dict]:
    recs = [json.loads(p.read_text()) for p in sorted(games_dir.glob("*.json"))]
    return sorted(recs, key=lambda r: r["started"])


def player_key(r: dict) -> str:
    name = r["player"].strip().lower()
    if name in SAME_NICKNAME and r["started"] >= SAME_NICKNAME[name][0]:
        return SAME_NICKNAME[name][1]
    return name or f"anon-{r['id']}"


def select(recs: list[dict]):
    """(counted games, unfinished study games, informal pre-protocol games)."""
    study = [r for r in recs if r.get("study") and r.get("consent") and r["level"] in LEVELS]
    informal = [r for r in recs if not r.get("study") and r["moves"]]
    done = [r for r in study if r["human_result"] is not None]
    unfinished = [r for r in study if r["human_result"] is None and r["moves"]]
    taken = Counter()
    counted = []
    for r in done:
        key = (player_key(r), r["level"])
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
    players = sorted({player_key(r) for r in counted})
    print(f"Counted study games: {len(counted)} from {len(players)} players "
          f"(target >= 30 games, >= 10 players)")
    print(f"Unfinished study games: {len(unfinished)}; informal pre-protocol games: "
          f"{len(informal)}")
    if counted:
        print(f"Median length: {statistics.median(len(r['moves']) for r in counted):.0f} plies\n")
        print(table(counted))
    if args.anonymised:
        # codes in order of each player's first counted game, not by nickname
        order = list(dict.fromkeys(player_key(r) for r in counted))
        ids = {pl: f"P{i + 1:02d}" for i, pl in enumerate(order)}
        with open(args.anonymised, "w") as f:
            for r in counted:
                pl = player_key(r)
                f.write(json.dumps({"player": ids[pl], "strength": r.get("strength") or None,
                                    "level": r["level"], "human_color": r["human_color"],
                                    "moves": r["moves"], "result": r["result"],
                                    "end_reason": r.get("end_reason"),
                                    "agent": r["agent"]}) + "\n")
        print(f"\nwrote {args.anonymised}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
