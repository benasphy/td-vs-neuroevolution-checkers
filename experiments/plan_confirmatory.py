"""Read-only seed-count sensitivity analysis from a development direct-evaluation bundle."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import stdev

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scipy.stats import chi2, t


def precision_seed_count(sd, half_width, max_seeds):
    """Plug-in expected t-interval width, not a guarantee about a future sample."""
    for n in range(5, max_seeds + 1):
        if t.ppf(0.975, n - 1) * sd / math.sqrt(n) <= half_width:
            return n
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, help="completed direct_validation_dN directory")
    parser.add_argument("--half-width", type=float, required=True,
                        help="desired score-rate CI half-width, e.g. 0.10 (10 percentage points)")
    parser.add_argument("--max-seeds", type=int, default=100)
    args = parser.parse_args(argv)
    if not 0 < args.half_width < 0.5 or args.max_seeds < 5:
        parser.error("half-width must be between 0 and 0.5; max-seeds must be at least 5")
    bundle = Path(args.bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest.get("suite") != "validation" or manifest.get("study") != "pilot":
        parser.error("Planning accepts pilot development results only, never held-out results")
    summary_bytes = (bundle / "summary.json").read_bytes()
    if hashlib.sha256(summary_bytes).hexdigest() != manifest.get("artifact_sha256", {}).get("summary.json"):
        parser.error("Summary checksum mismatch")
    per_seed = json.loads(summary_bytes)["per_seed"]
    if len(per_seed) < 2 or len({s["training_seed"] for s in per_seed}) != len(per_seed):
        parser.error("At least two distinct paired training seeds are required")
    rates = [seed["score_rate"] for seed in per_seed]
    if any(not 0 <= rate <= 1 for rate in rates):
        parser.error("Invalid seed score rate")
    sd = stdev(rates)
    df = len(rates) - 1
    upper_sd = sd * math.sqrt(df / chi2.ppf(0.05, df))
    print(f"Pilot pairs={len(rates)}, observed seed SD={sd:.4f}")
    print(f"Target 95% interval half-width={args.half_width:.3f}; minimum 5 seed pairs")
    for label, scenario in (("Observed SD", sd), ("Normal-model 95% upper SD", upper_sd),
                            ("Bounded-score SD=0.5 sensitivity", 0.5)):
        count = precision_seed_count(scenario, args.half_width, args.max_seeds)
        print(f"  {label}: {count if count is not None else 'exceeds ' + str(args.max_seeds)} pairs")
    print("Planning estimates only. Small pilots give uncertain variance; the normal-model bound "
          "is assumption-dependent. Zero observed variance does not establish certainty.")
    print("Freeze a feasible seed list, generation budget, precision rationale, endpoints, and "
          "failure policy in an analysis plan before confirmatory execution. No files were changed.")


if __name__ == "__main__":
    main()
