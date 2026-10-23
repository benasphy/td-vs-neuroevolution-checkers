"""Aggregate multi-seed results into paper-grade figures (mean +/- 95% CI).

Reads runs/<rq>/<cond>_s<seed>/training_metrics.csv for every cell, aligns
probe Elo by generation, and writes:

- paper/figures/<rq>_elo.pdf/.png        Elo learning curves, mean +/- 95% CI
- paper/figures/<rq>_complexity.pdf/.png champion/population size and parameters
- paper/figures/<rq>_summary.csv         per-generation stats used in the plots

Usage:
  python experiments/aggregate.py --rq rq1_topo
  python experiments/aggregate.py --rq rq2_amp --smooth 3
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments.analysis_stats import student_t_half_width
from experiments.evaluation import evaluation_identity, json_sha256

from experiments.run_experiment import (CONDITIONS, DEFAULT_RUN_ROOT,
                                         load_protocol_manifest,
                                         validate_cell_manifest,
                                         validate_frozen_source,
                                         validate_run_complete)

def moving_average(xs, w):
    if w <= 1 or len(xs) < w:
        return xs[:]
    out = []
    for i in range(len(xs)):
        lo = max(0, i - w + 1)
        out.append(sum(xs[lo:i + 1]) / (i + 1 - lo))
    return out


def student_t_ci95(vals: list[float]) -> float | None:
    """Compute 95% confidence interval using Student's t-distribution."""
    return student_t_half_width(vals)


def load_cells(run_dir: str, rq: str, protocol_manifest: dict | None = None):
    """-> {condition: {gen: [elo_per_seed]}, ...} plus complexity series."""
    elos = defaultdict(lambda: defaultdict(list))
    nodes = defaultdict(lambda: defaultdict(list))
    conns = defaultdict(lambda: defaultdict(list))
    params = defaultdict(lambda: defaultdict(list))

    expected_cells = {}
    if protocol_manifest:
        expected_cells = {
            c["directory"]: c for c in protocol_manifest.get("cells", [])
        }

    if expected_cells:
        missing = [cell for cell in expected_cells
                   if not os.path.isdir(os.path.join(run_dir, cell))]
        if missing:
            raise ValueError("Missing declared cells: " + ", ".join(sorted(missing)))

    for cond in CONDITIONS[rq]:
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
                    continue
                try:
                    cell_manifest = validate_cell_manifest(
                        cell_dir, expected_cells[cell])
                    validate_run_complete(cell_dir, cell_manifest)
                except ValueError as err:
                    raise ValueError(f"Invalid declared cell {cell}: {err}") from err

            path = os.path.join(cell_dir, "training_metrics.csv")
            if not os.path.exists(path):
                if expected_cells:
                    raise ValueError(f"Missing training metrics: {path}")
                continue
            with open(path, encoding="utf-8") as f:
                seen_generations = set()
                for row in csv.DictReader(f):
                    gen = int(row["gen"])
                    if gen in seen_generations:
                        raise ValueError(f"Duplicate generation {gen} in {path}")
                    seen_generations.add(gen)
                    if row.get("elo"):
                        elos[cond][gen].append(float(row["elo"]))
                    if row.get("nodes"):
                        nodes[cond][gen].append(float(row["nodes"]))
                    if row.get("conns"):
                        conns[cond][gen].append(float(row["conns"]))
                    if row.get("parameters"):
                        params[cond][gen].append(float(row["parameters"]))
                if expected_cells and seen_generations != set(range(
                        expected_cells[cell]["run_manifest"]["parameters"]["target_generations"])):
                    raise ValueError(f"Missing or unexpected generations in {path}")
    return elos, nodes, conns, params


def plot_series(ax, series_by_cond, smooth, ylabel, title):
    if smooth != 1:
        raise ValueError("Scientific confidence plots do not permit smoothing")
    for cond, by_gen in series_by_cond.items():
        gens = sorted(by_gen)
        if not gens:
            continue
        means = [sum(by_gen[g]) / len(by_gen[g]) for g in gens]
        cis = [student_t_ci95(by_gen[g]) for g in gens]
        line, = ax.plot(gens, means, label=f"{cond} (n={max(len(by_gen[g]) for g in gens)})")
        if all(ci is not None for ci in cis):
            ax.fill_between(gens, [m - c for m, c in zip(means, cis)],
                            [m + c for m, c in zip(means, cis)],
                            color=line.get_color(), alpha=0.2)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.4)


def write_summary(rq, elos, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, f"{rq}_summary.csv")
    conds = sorted(elos)
    gens = sorted({g for c in conds for g in elos[c]})
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gen"] + [f"{c}_mean" for c in conds] +
                   [f"{c}_ci95" for c in conds] +
                   [f"{c}_n" for c in conds])
        for g in gens:
            row = [g]
            for c in conds:
                v = elos[c].get(g, [])
                row.append(f"{sum(v) / len(v):.1f}" if v else "")
            for c in conds:
                v = elos[c].get(g, [])
                ci = student_t_ci95(v)
                row.append(f"{ci:.1f}" if ci is not None else "")
            for c in conds:
                row.append(len(elos[c].get(g, [])))
            w.writerow(row)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rq", choices=sorted(CONDITIONS), required=True)
    p.add_argument("--smooth", type=int, default=1,
                   help="must remain 1 for scientific confidence plots")
    p.add_argument("--run-root", default=DEFAULT_RUN_ROOT,
                   help="root directory of experiment runs")
    p.add_argument("--allow-unmanifested", action="store_true",
                   help="aggregate runs without requiring protocol manifest")
    args = p.parse_args(argv)

    run_dir = os.path.join(args.run_root, args.rq)
    run_root = args.run_root
    if args.allow_unmanifested and not os.path.isdir(run_dir) and os.path.isdir(os.path.join("runs", args.rq)):
        run_dir = os.path.join("runs", args.rq)
        run_root = "runs"

    protocol_manifest = None
    manifest_file = os.path.join(run_dir, "protocol_manifest.json")
    if os.path.exists(manifest_file):
        protocol_manifest = load_protocol_manifest(run_root, args.rq)
        validate_frozen_source(protocol_manifest)
    elif not args.allow_unmanifested:
        sys.exit(f"No protocol manifest found at {manifest_file}. "
                 "Use --allow-unmanifested only for historical diagnostics.")

    if args.smooth != 1:
        p.error("--smooth must be 1; smoothing would invalidate displayed confidence bands")
    elos, nodes, conns, params = load_cells(run_dir, args.rq, protocol_manifest)
    if not elos and not nodes and not params:
        sys.exit(f"No data under {run_dir}/ yet.")

    output_dir = os.path.join(run_dir, "analysis")
    if os.path.exists(output_dir):
        sys.exit(f"Immutable analysis bundle already exists: {output_dir}")
    temp_dir = tempfile.mkdtemp(prefix=".analysis-", dir=run_dir)
    titles = {"rq1_topo": "RQ1 TOPO: shared game, depth, and parameter-ceiling budgets",
              "rq2_amp": "RQ2 AMP: search depth during evolution"}
    try:
        if elos:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            plot_series(ax, elos, args.smooth,
                        "Internal performance rating (random = 0)", titles.get(args.rq, args.rq))
            ax.set_xlabel("Generation")
            fig.tight_layout()
            for ext in ("pdf", "png"):
                out = os.path.join(temp_dir, f"{args.rq}_elo.{ext}")
                fig.savefig(out, dpi=200)
            plt.close(fig)

        if nodes or params:
            fig, axes = plt.subplots(3, 1, figsize=(7, 10), sharex=True)
            plot_series(axes[0], nodes, args.smooth, "Champion nodes",
                        "Network complexity (RQ1 bloat check)")
            plot_series(axes[1], conns, args.smooth, "Champion connections", "")
            plot_series(axes[2], params, args.smooth, "Champion parameters", "")
            axes[2].set_xlabel("Generation")
            fig.tight_layout()
            for ext in ("pdf", "png"):
                out = os.path.join(temp_dir, f"{args.rq}_complexity.{ext}")
                fig.savefig(out, dpi=200)
            plt.close(fig)

        write_summary(args.rq, elos, temp_dir)
        inputs = {}
        if protocol_manifest:
            with open(os.path.join(temp_dir, "training_cells.csv"), "w", newline="") as file:
                writer = csv.writer(file)
                totals = ("games", "candidate_games", "fitness_search_nodes",
                          "fitness_network_evaluations", "fitness_parameter_operations", "elapsed_s")
                writer.writerow(["cell", "condition", "seed", "generations", *totals])
                for cell in protocol_manifest["cells"]:
                    path = Path(run_dir) / cell["directory"] / "training_metrics.csv"
                    inputs[cell["directory"]] = hashlib.sha256(path.read_bytes()).hexdigest()
                    with path.open() as metrics:
                        rows = list(csv.DictReader(metrics))
                    writer.writerow([cell["directory"], cell["condition"], cell["seed"], len(rows),
                                     *(sum(float(row[key]) for row in rows) for key in totals)])
        manifest = {"protocol_sha256": json_sha256(protocol_manifest),
                    "evaluation_identity": evaluation_identity(), "metrics_sha256": inputs,
                    "compute_scope": "fitness and candidate games only; elapsed_s includes probes and gates",
                    "artifact_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                        for path in Path(temp_dir).iterdir() if path.is_file()}}
        Path(temp_dir, "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
        os.replace(temp_dir, output_dir)
    except BaseException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    print(f"Wrote immutable analysis bundle: {output_dir}")


if __name__ == "__main__":
    main()
