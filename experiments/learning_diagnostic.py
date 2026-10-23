"""Dry-run-first initialization/final-candidate diagnostic on development openings."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai.arena import pair_opening_tasks
from ai.ladder import LADDER, neat_spec
from ai.openings import get_validation_openings
from ai.persist import atomic_directory_dump
from ai.train_path_a import _compute_totals
from experiments.direct_eval import _block_bootstrap, _opening_blocks
from experiments.evaluation import evaluation_identity, evaluation_lock, json_sha256, run_resumable
from experiments.run_experiment import (CONDITIONS, DEFAULT_RUN_ROOT, load_protocol_manifest,
                                        validate_cell_manifest, validate_frozen_source,
                                        validate_run_complete)
from experiments.select_champions import _summarize, collect_candidates


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rq", choices=("rq1_topo",), default="rq1_topo")
    parser.add_argument("--run-root", default=DEFAULT_RUN_ROOT)
    parser.add_argument("--openings", type=int, default=8)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--workers", type=int, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.openings <= 32 or args.depth <= 0:
        parser.error("Use 1 to 32 development openings and a positive depth")
    if args.workers is not None and args.workers <= 0:
        parser.error("workers must be positive")
    protocol = load_protocol_manifest(args.run_root, args.rq)
    validate_frozen_source(protocol)
    run_dir = Path(args.run_root) / args.rq
    openings = get_validation_openings(args.openings)
    rungs = ("random", "material-d2")
    tasks = []
    candidates = []
    for cell in protocol["cells"]:
        cell_dir = run_dir / cell["directory"]
        manifest = validate_cell_manifest(str(cell_dir), cell)
        validate_run_complete(str(cell_dir), manifest)
        with gzip.open(cell_dir / "neat-checkpoint-0", "rb") as file:
            initial = pickle.load(file)
        if initial.get("manifest") != manifest or initial.get("generation") != 0:
            raise ValueError(f"Invalid initialization checkpoint: {cell_dir}")
        # Choose by ID before observing any score, not the best initial genome.
        initial_genome = initial["population"][min(initial["population"])]
        final = collect_candidates(str(cell_dir), manifest, {
            "policy": "final", "checkpoint_generations": [
                manifest["parameters"]["target_generations"]]})[0]["genome"]
        config_path = CONDITIONS[args.rq][cell["condition"]]["config"]
        for stage, genome in (("initial", initial_genome), ("final", final)):
            spec = neat_spec(genome, config_path, args.depth)
            candidates.append({"cell": cell["directory"], "stage": stage,
                               "genome_sha256": hashlib.sha256(spec[1]).hexdigest()})
            for index, rung in enumerate(rungs):
                tasks.extend(pair_opening_tasks(
                    spec, dict(LADDER)[rung], openings,
                    base_seed=cell["seed"] * 10007 + index,
                    max_plies=manifest["parameters"]["max_plies"], adjudicate=False,
                    meta={"purpose": "learning_diagnostic", "cell": cell["directory"],
                          "stage": stage, "rung": rung}))
    print(f"Learning diagnostic: {len(tasks)} games, depth={args.depth}, "
          f"{args.openings} openings, workers={args.workers or os.cpu_count()}", flush=True)
    if not args.execute:
        print("Dry run only. Add --execute; no training or held-out games are involved.")
        return
    job = {"version": "initial-final-development-v1",
           "protocol_sha256": json_sha256(protocol), "evaluation_identity": evaluation_identity(),
           "candidates": candidates, "depth": args.depth,
           "opening_ids": [opening.id for opening in openings], "rungs": list(rungs)}
    output = run_dir / "evaluation" / "learning_diagnostic"
    progress = run_dir / "evaluation" / "learning_diagnostic_progress"
    with evaluation_lock(run_dir / "evaluation" / ".learning_lock"):
        if output.exists():
            raise FileExistsError(f"Immutable diagnostic already exists: {output}")
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            records = run_resumable(tasks, executor, progress, job, label="learning diagnostic")
        summaries = []
        for cell in protocol["cells"]:
            for rung in rungs:
                stages = {}
                blocks = {}
                for stage in ("initial", "final"):
                    games = [r for r in records if r["meta"]["cell"] == cell["directory"]
                             and r["meta"]["rung"] == rung and r["meta"]["stage"] == stage]
                    stages[stage] = _summarize(games) | {
                        "termination_reasons": dict(Counter(r["reason"] for r in games)),
                        "compute_totals": dict(zip(("search_nodes", "evaluations",
                                                    "parameter_operations"), _compute_totals(games)))}
                    blocks[stage] = _opening_blocks(games)
                changes = [end - start for start, end in zip(blocks["initial"], blocks["final"])]
                summaries.append({"cell": cell["directory"], "rung": rung, **stages,
                                  "score_change": sum(changes) / len(changes),
                                  "paired_opening_change_ci95": _block_bootstrap(changes, 10000, 1729)})
                print(f"{cell['directory']} {rung}: initial={stages['initial']['score_rate']:.3f}, "
                      f"final={stages['final']['score_rate']:.3f}", flush=True)
        files = {"summary.json": json.dumps(summaries, indent=2, sort_keys=True),
                 "games.jsonl": "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)}
        job["artifact_sha256"] = {name: hashlib.sha256(text.encode()).hexdigest()
                                  for name, text in files.items()}
        files["manifest.json"] = json.dumps(job, indent=2, sort_keys=True)
        atomic_directory_dump(files, str(output))
    print(f"Wrote {output}; exploratory diagnostic, not confirmatory evidence.")


if __name__ == "__main__":
    main()
