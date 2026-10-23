"""Summarize Phase 0 runs: late-run probe strength per condition across seeds.

    python experiments/phase0_summary.py runs/phase0_rust/d2_g100

For each run the "late" score is the mean over its last ``--window`` probes
(each probe: 16 games per rung at the probe depth). Conditions aggregate
runs named ``<condition>_s<seed>``; the spread is the SD across seeds.
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

RUNGS = ("random", "material1", "material2")


def run_summary(run_dir: Path, window: int):
    with open(run_dir / "probes.csv") as f:
        probes = list(csv.DictReader(f))
    if not probes:
        return None
    late = probes[-window:]
    rungs = RUNGS + (("expert4",) if late[-1].get("expert4_score") else ())
    out = {r: statistics.mean(float(p[f"{r}_score"]) for p in late) for r in rungs}
    out["wins_material1"] = sum(int(p["material1_w"]) for p in late)
    out["last_gen"] = int(probes[-1]["gen"])
    out["gate_gen"] = next((int(p["gen"]) for p in probes if p["gate"] == "1"), None)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("--window", type=int, default=5)
    p.add_argument("--last-gen", type=int, default=99,
                   help="final generation index; earlier runs are flagged incomplete")
    args = p.parse_args(argv)
    cells = defaultdict(dict)
    for run_dir in sorted(args.root.iterdir()):
        m = re.fullmatch(r"(.+)_s(\d+)", run_dir.name)
        if m and (run_dir / "probes.csv").exists():
            summary = run_summary(run_dir, args.window)
            if summary:
                cells[m.group(1)][int(m.group(2))] = summary
    print(f"late = mean of last {args.window} probes per run; +- = SD across seeds")
    rungs = RUNGS + (("expert4",) if any("expert4" in s for runs in cells.values()
                                         for s in runs.values()) else ())
    print(f"{'condition':16s} seeds  " + " ".join(f"{r:>13s}" for r in rungs)
          + "  mat1 wins  gate gens")
    for cell, runs in sorted(cells.items()):
        cols = []
        for r in rungs:
            vals = [s[r] for s in runs.values() if r in s]
            if not vals:
                cols.append("-")
                continue
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            cols.append(f"{statistics.mean(vals):.2f} +- {sd:.2f}")
        wins = sum(s["wins_material1"] for s in runs.values())
        gates = ",".join("-" if s["gate_gen"] is None else str(s["gate_gen"])
                         for _, s in sorted(runs.items()))
        incomplete = sorted(seed for seed, s in runs.items() if s["last_gen"] < args.last_gen)
        note = f"  (incomplete seeds: {incomplete})" if incomplete else ""
        print(f"{cell:16s} {len(runs):5d}  " + " ".join(f"{c:>13s}" for c in cols)
              + f"  {wins:9d}  {gates}{note}")


if __name__ == "__main__":
    main()
