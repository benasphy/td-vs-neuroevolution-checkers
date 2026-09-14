"""Final head-to-head evaluation at a COMMON deep search depth.

For every condition x seed cell of an RQ, loads the best-EVER measured
genome (best_ever_genome.pkl, falling back to best_value_genome.pkl) and
measures its performance Elo vs the calibrated ladder at one shared depth
(default 8). This is the number that goes in the paper's results table:
for RQ2 it removes the confound that deeper-trained agents also probe at
deeper depth during training.

Writes paper/figures/<rq>_final_eval.csv:
  condition, seed, eval_depth, games_per_rung, total_games, wins, draws, losses,
  score, draw_rate, elo

Usage:
  python experiments/final_eval.py --rq rq1_topo --depth 8 --games 32
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai.arena import append_raw_records, pair_opening_tasks, run_tasks, score_for_a
from ai.ladder import LADDER, neat_spec
from ai.openings import get_test_openings
from ai.persist import atomic_json_dump
from ai.train_path_a import (LADDER_CACHE_PATH, PROBE_RUNGS, calibrate_ladder,
                             performance_rating)
from experiments.run_experiment import (CONDITIONS, DEFAULT_RUN_ROOT,
                                         load_protocol_manifest,
                                         validate_cell_manifest,
                                         validate_run_complete)

FIG_DIR = os.path.join("paper", "figures")


def student_t_ci95(vals: list[float]) -> float:
    """Compute 95% confidence interval using Student's t-distribution."""
    n = len(vals)
    if n < 2:
        return 0.0
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    se = math.sqrt(var / n)
    t_table = {
        1: 12.706,
        2: 4.303,
        3: 3.182,
        4: 2.776,
        5: 2.571,
        6: 2.447,
        7: 2.365,
        8: 2.306,
        9: 2.262,
    }
    df = n - 1
    t_crit = t_table.get(df, 1.96 + (2.262 - 1.96) * 9.0 / max(df, 9))
    return t_crit * se


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rq", choices=sorted(CONDITIONS), required=True)
    p.add_argument("--depth", type=int, default=8,
                   help="common evaluation depth for all conditions")
    p.add_argument("--games", type=int, default=32,
                   help="games per rung (even number between 2 and 64)")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--run-root", default=DEFAULT_RUN_ROOT,
                   help="root directory of experiment runs")
    p.add_argument("--ladder-cache", default=LADDER_CACHE_PATH,
                   help="path to calibrated ladder JSON cache")
    p.add_argument("--allow-unmanifested", action="store_true",
                   help="allow evaluation of cells without protocol manifest")
    p.add_argument("--overwrite", action="store_true",
                   help="explicitly replace an existing held-out evaluation")
    args = p.parse_args(argv)

    if args.games <= 0 or args.games > 64 or args.games % 2:
        p.error("games must be an even number between 2 and 64")

    # If run_root does not contain rq, check fallback
    run_dir = os.path.join(args.run_root, args.rq)
    if not os.path.isdir(run_dir) and os.path.isdir(os.path.join("runs", args.rq)):
        run_dir = os.path.join("runs", args.rq)
        run_root = "runs"
    else:
        run_root = args.run_root

    protocol_manifest = None
    expected_cells = {}
    manifest_file = os.path.join(run_dir, "protocol_manifest.json")
    if os.path.exists(manifest_file):
        protocol_manifest = load_protocol_manifest(run_root, args.rq)
        expected_cells = {
            c["directory"]: c for c in protocol_manifest.get("cells", [])
        }
    elif not args.allow_unmanifested:
        p.error(f"Missing protocol manifest in {run_dir}. Use a valid pilot root or --allow-unmanifested.")

    if expected_cells:
        incomplete = []
        for cell, expected in expected_cells.items():
            cell_dir = os.path.join(run_dir, cell)
            genome = os.path.join(cell_dir, "best_value_genome.pkl")
            if not os.path.exists(genome):
                incomplete.append(cell)
                continue
            try:
                cell_manifest = validate_cell_manifest(cell_dir, expected)
                validate_run_complete(cell_dir, cell_manifest)
            except ValueError:
                incomplete.append(cell)
                continue
            condition = expected["condition"]
            config_path = CONDITIONS[args.rq][condition]["config"]
            current_hash = hashlib.sha256(Path(config_path).read_bytes()).hexdigest()
            if current_hash != expected["config_sha256"]:
                p.error(f"Current config differs from frozen protocol for {cell}")
        if incomplete:
            p.error("Refusing held-out evaluation; incomplete cells: " +
                    ", ".join(sorted(incomplete)))

    os.makedirs(FIG_DIR, exist_ok=True)
    raw_out = os.path.join(FIG_DIR, f"{args.rq}_final_eval_games.jsonl")
    out = os.path.join(FIG_DIR, f"{args.rq}_final_eval.csv")
    if not args.overwrite and (os.path.exists(raw_out) or os.path.exists(out)):
        raise SystemExit(f"Held-out evaluation already exists at {out}; use --overwrite explicitly")

    test_openings = get_test_openings(args.games // 2)
    all_eval_records = []

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        ladder_elo = calibrate_ladder(executor, args.ladder_cache)
        rung_specs = dict(LADDER)

        rows = []
        for cond in CONDITIONS[args.rq]:
            if not os.path.isdir(run_dir):
                continue
            for cell in sorted(os.listdir(run_dir)):
                if not cell.startswith(f"{cond}_s"):
                    continue
                cell_dir = os.path.join(run_dir, cell)
                if not os.path.isdir(cell_dir):
                    continue

                if expected_cells:
                    if cell not in expected_cells:
                        print(f"  skip {cell}: not declared in protocol manifest")
                        continue
                    validate_cell_manifest(cell_dir, expected_cells[cell])

                seed = int(cell.rsplit("_s", 1)[1])
                genome_path = os.path.join(cell_dir, "best_ever_genome.pkl")
                if not os.path.exists(genome_path):
                    genome_path = os.path.join(cell_dir, "best_value_genome.pkl")
                if not os.path.exists(genome_path):
                    print(f"  skip {cell}: no genome found")
                    continue

                with open(genome_path, "rb") as f:
                    genome = pickle.load(f)
                config_path = CONDITIONS[args.rq][cond]["config"]
                spec = neat_spec(genome, config_path, args.depth)

                results = []
                cell_records = []
                total_wins = total_draws = total_losses = 0
                total_games = 0

                for i, rname in enumerate(PROBE_RUNGS):
                    tasks = pair_opening_tasks(
                        spec, rung_specs[rname], test_openings,
                        base_seed=seed * 1000 + 31 * i,
                        adjudicate=False,
                        meta={"rung": rname, "cond": cond, "seed": seed, "rq": args.rq})
                    records = run_tasks(tasks, executor)
                    strict, _ = score_for_a(records)
                    results.append((rname, strict, len(tasks)))
                    cell_records.extend(records)

                    r_wins = sum((r["winner"] == 1 if r["meta"]["a_is_p1"] else r["winner"] == 2) for r in records)
                    r_draws = sum(r["winner"] == 0 for r in records)
                    r_losses = sum((r["winner"] == 2 if r["meta"]["a_is_p1"] else r["winner"] == 1) for r in records)
                    assert r_wins + r_draws + r_losses == len(records), "Reconciliation failure"
                    total_wins += r_wins
                    total_draws += r_draws
                    total_losses += r_losses
                    total_games += len(records)

                all_eval_records.extend(cell_records)
                elo = performance_rating(results, ladder_elo)
                total_score = total_wins + 0.5 * total_draws
                draw_rate = total_draws / max(total_games, 1)
                score_rate = total_score / max(total_games, 1)

                print(f"  {cell}: Elo {elo:.0f} (W:{total_wins} D:{total_draws} L:{total_losses}, "
                      f"score:{score_rate:.3f}, draw_rate:{draw_rate:.3f}) at depth {args.depth}")
                rows.append((cond, seed, args.depth, len(test_openings) * 2, total_games,
                             total_wins, total_draws, total_losses, f"{total_score:.1f}",
                             f"{draw_rate:.3f}", f"{elo:.0f}"))

    # Transactional file writing
    raw_tmp = raw_out + ".tmp"
    if os.path.exists(raw_tmp):
        os.remove(raw_tmp)
    append_raw_records(all_eval_records, raw_tmp)
    os.replace(raw_tmp, raw_out)

    out_tmp = out + ".tmp"
    with open(out_tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "seed", "eval_depth", "games_per_rung", "total_games",
                    "wins", "draws", "losses", "score", "draw_rate", "elo"])
        w.writerows(rows)
    os.replace(out_tmp, out)
    print(f"\nWrote {out} and {raw_out}")

    by_cond = {}
    for r in rows:
        cond = r[0]
        elo = float(r[10])
        by_cond.setdefault(cond, []).append(elo)

    print(f"\n=== {args.rq} final Elo at depth {args.depth} (mean +/- 95% CI) ===")
    for cond, vals in sorted(by_cond.items()):
        m = sum(vals) / len(vals)
        ci = student_t_ci95(vals)
        print(f"  {cond:16s}: {m:7.1f} +/- {ci:5.1f}   "
              f"(n={len(vals)}, seeds: {[round(v) for v in vals]})")


if __name__ == "__main__":
    main()
