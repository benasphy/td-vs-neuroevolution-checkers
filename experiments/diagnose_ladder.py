"""Diagnose the reference ladder: play material-dN rungs against each other
using frozen calibration openings and report W/D/L per pair plus fitted Elo.
A healthy ladder must be monotonic in search depth (d1 < d2 < d4).

Usage: python experiments/diagnose_ladder.py --games 64 --min-gap 0
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai.elo import fit_elo
from ai.openings import OPENING_SUITE_VERSION, get_calibration_openings
from ai.persist import atomic_json_dump
from ai.train_path_a import (LADDER_CACHE_PATH, calibrate_ladder,
                             require_monotonic_ladder)

RUNGS = [("random", ("random",)), ("material-d1", ("material", 1)),
         ("material-d2", ("material", 2)), ("material-d4", ("material", 4))]


def _score_for_a(record: dict) -> float:
    return (record["p1_strict"] if record["meta"]["a_is_p1"]
            else 1.0 - record["p1_strict"])


def _opening_bootstrap_ci(records: list[dict], seed: int,
                          samples: int = 5000) -> tuple[float, float]:
    """Bootstrap paired-color opening blocks, not individual games."""
    grouped = defaultdict(list)
    for record in records:
        grouped[record["meta"]["opening_id"]].append(_score_for_a(record))
    values = [sum(scores) / len(scores) for scores in grouped.values()]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values)
                   for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--games", type=int, default=64,
                   help="games per pair (must be an even number between 2 and 64; "
                        "the calibration suite has 32 openings, so games=64 plays "
                        "every opening once per color)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--min-gap", type=float,
                   help="optional preregistered engineering Elo-gap check")
    p.add_argument("--require-confidence", action="store_true",
                   help="fail unless paired-opening 95%% CIs favor d2 over d1 and d4 over d2")
    p.add_argument("--out", default=os.path.join("runs", "evaluation", "ladder_diagnosis_v5.json"),
                   help="path to save diagnosis artifact")
    p.add_argument("--calibration-cache", default=LADDER_CACHE_PATH,
                   help="shared provenance-bearing calibration cache")
    p.add_argument("--max-plies", type=int, default=150)
    args = p.parse_args(argv)

    if args.games <= 0 or args.games > 64 or args.games % 2:
        p.error("games must be an even number from 2 to 64")

    openings = get_calibration_openings(args.games // 2)
    pair_count = len(RUNGS) * (len(RUNGS) - 1) // 2
    expected_games = pair_count * args.games

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        ratings = calibrate_ladder(
            ex, args.calibration_cache, seed=args.seed,
            games_per_pair=args.games, max_plies=args.max_plies)
    with open(args.calibration_cache, encoding="utf-8") as file:
        records = json.load(file)["games"]
    if len(records) != expected_games:
        raise RuntimeError(f"Recorded {len(records)} games; expected {expected_games}")

    stats = defaultdict(lambda: [0, 0, 0])  # pair -> [W_a, D, L_a]
    plies = defaultdict(list)
    games = []
    pair_records = defaultdict(list)
    for rec in records:
        na, nb = rec["meta"]["pair"]
        a_won = rec["winner"] == 1
        draw = rec["winner"] == 0
        if not rec["meta"]["a_is_p1"]:
            a_won = rec["winner"] == 2
        s = stats[(na, nb)]
        if draw:
            s[1] += 1
        elif a_won:
            s[0] += 1
        else:
            s[2] += 1
        plies[(na, nb)].append(rec["plies"])
        pair_records[(na, nb)].append(rec)
        s_a = _score_for_a(rec)
        games.append((na, nb, s_a))

    print(f"\n{args.games} games/pair across {len(openings)} calibration openings (non-adjudicated)")
    print(f"{'pair':<24} {'W(A)':>5} {'D':>5} {'L(A)':>5} {'scoreA':>7} {'95% CI':>17} {'plies':>6}")
    summaries = {}
    for (na, nb), (w, d, l) in stats.items():
        n = w + d + l
        if n != args.games:
            raise RuntimeError(f"{na} vs {nb} recorded {n} games; expected {args.games}")
        ci = _opening_bootstrap_ci(pair_records[(na, nb)], args.seed + len(summaries))
        score = (w + 0.5 * d) / n
        summaries[(na, nb)] = {"wins": w, "draws": d, "losses": l,
                               "score": score, "score_ci95": list(ci)}
        print(f"{na + ' vs ' + nb:<24} {w:>5} {d:>5} {l:>5} "
              f"{score:>7.3f} [{ci[0]:.3f}, {ci[1]:.3f}] "
              f"{sum(plies[(na, nb)]) / n:>6.1f}")

    diagnosed_ratings = fit_elo(games, anchor="random", anchor_rating=0.0)
    if any(abs(diagnosed_ratings[name] - ratings[name]) > 1e-9 for name, _ in RUNGS):
        raise RuntimeError("Calibration cache ratings do not reconcile with raw games")
    print("\nFitted Elo (random=0):")
    for name, _ in RUNGS:
        print(f"  {name:<12} {ratings.get(name, float('nan')):>7.0f}")

    vals = [ratings.get(n) for n in ("material-d1", "material-d2", "material-d4")]
    is_monotonic = all(left < right for left, right in zip(vals, vals[1:]))
    print("\nMonotonic d1<d2<d4 (probe ladder):",
          "YES" if is_monotonic else "NO <-- problem")

    gate_pass = True
    gate_messages = []
    if args.min_gap is not None:
        try:
            require_monotonic_ladder(ratings, args.min_gap)
            print(f"Monotonic gap check passed (min_gap={args.min_gap})")
        except ValueError as err:
            print(f"Monotonic gap check FAILED: {err}")
            gate_pass = False
            gate_messages.append(str(err))

    adjacent = [("material-d1", "material-d2"),
                ("material-d2", "material-d4")]
    confidence_pass = all(summaries[pair]["score_ci95"][1] < 0.5
                          for pair in adjacent)
    print("Paired-opening confidence check:",
          "PASS" if confidence_pass else "INCONCLUSIVE")
    if args.require_confidence and not confidence_pass:
        gate_pass = False
        gate_messages.append("adjacent-rung score confidence intervals cross 0.5")

    if args.out:
        payload = {
            "version": "ladder-diagnosis-v4",
            "opening_suite": OPENING_SUITE_VERSION,
            "seed": args.seed,
            "games_per_pair": args.games,
            "actual_game_count": len(records),
            "expected_game_count": expected_games,
            "ratings": ratings,
            "monotonic": is_monotonic,
            "confidence_monotonic": confidence_pass,
            "gate_pass": gate_pass,
            "gate_messages": gate_messages,
            "pair_summaries": {f"{a}_vs_{b}": value
                               for (a, b), value in summaries.items()},
            "stats": {f"{a}_vs_{b}": counts for (a, b), counts in stats.items()},
            "games": records,
        }
        atomic_json_dump(payload, args.out)
        print(f"Saved diagnosis artifact to {args.out}")
    if not gate_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
