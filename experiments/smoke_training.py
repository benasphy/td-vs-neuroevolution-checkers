"""Run a tiny engineering-only training smoke test without evaluation data."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai.train_path_a import run_training


CONDITIONS = {
    "neat": ("neat_value_config.txt", 305),
    "fixed_nonlinear": ("neat_fixed_nonlinear_config.txt", 305),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=("all", *CONDITIONS), default="all")
    parser.add_argument("--out-root", default=os.path.join("runs", "engineering_smoke_v1"))
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args(argv)

    selected = CONDITIONS if args.condition == "all" else {
        args.condition: CONDITIONS[args.condition]
    }
    for index, (name, (config, budget)) in enumerate(selected.items()):
        out_dir = os.path.join(args.out_root, f"{name}_s0")
        print(f"\nEngineering smoke: {name} -> {out_dir}")
        run_training(
            config_path=config,
            generations=2,
            depth=1,
            workers=args.workers,
            seed=index,
            peer_rounds=1,
            probe_every=1,
            probe_games=2,
            out_dir=out_dir,
            pop_size=8,
            max_plies=60,
            fitness_mode="shaped",
            fitness_openings=1,
            candidate_top_k=2,
            candidate_openings=1,
            parameter_budget=budget,
            publish_web_genome=False,
            enable_probes=False,
        )


if __name__ == "__main__":
    main()
