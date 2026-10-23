"""Seed-matched direct NEAT-vs-fixed evaluation, the primary RQ1 endpoint."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai.arena import pair_opening_tasks
from ai.ladder import neat_spec
from ai.openings import get_test_openings, get_validation_openings
from ai.persist import atomic_directory_dump, atomic_json_dump
from experiments.evaluation import evaluation_identity, evaluation_lock, run_resumable
from experiments.analysis_stats import student_t_interval
from experiments.run_experiment import (
    CONDITIONS,
    DEFAULT_RUN_ROOT,
    load_protocol_manifest,
    validate_cell_manifest,
    validate_frozen_source,
    validate_run_complete,
)
from experiments.select_champions import (
    _json_sha256,
    validate_champion_bundle,
)


def _score_for_a(record: dict) -> float:
    return (record["p1_strict"] if record["meta"]["a_is_p1"]
            else 1.0 - record["p1_strict"])


def _summarize(records: list[dict]) -> dict:
    for record in records:
        expected = {0: 0.5, 1: 1.0, 2: 0.0}.get(record["winner"])
        if record["p1_strict"] != expected:
            raise RuntimeError("Winner and strict score disagree")
    wins = sum(_score_for_a(record) == 1.0 for record in records)
    draws = sum(_score_for_a(record) == 0.5 for record in records)
    losses = sum(_score_for_a(record) == 0.0 for record in records)
    if wins + draws + losses != len(records):
        raise RuntimeError("Direct-evaluation W/D/L reconciliation failed")
    score = wins + 0.5 * draws
    terminations = Counter(record["reason"] for record in records)
    nodes_a = nodes_b = evaluations_a = evaluations_b = operations_a = operations_b = 0
    for record in records:
        a_suffix, b_suffix = (("p1", "p2") if record["meta"]["a_is_p1"]
                              else ("p2", "p1"))
        nodes_a += record[f"compute_{a_suffix}"]["search_nodes"]
        nodes_b += record[f"compute_{b_suffix}"]["search_nodes"]
        evaluations_a += record[f"compute_{a_suffix}"]["network_evaluations"]
        evaluations_b += record[f"compute_{b_suffix}"]["network_evaluations"]
        operations_a += (record[f"compute_{a_suffix}"]["network_evaluations"] *
                         record.get(f"agent_{a_suffix}", {}).get("active_parameters", 0))
        operations_b += (record[f"compute_{b_suffix}"]["network_evaluations"] *
                         record.get(f"agent_{b_suffix}", {}).get("active_parameters", 0))
    return {"games": len(records), "wins": wins, "draws": draws,
            "losses": losses, "score": score,
            "score_rate": score / max(len(records), 1),
            "draw_rate": draws / max(len(records), 1),
            "termination_reasons": dict(sorted(terminations.items())),
            "compute": {"neat_search_nodes": nodes_a,
                        "fixed_search_nodes": nodes_b,
                        "neat_network_evaluations": evaluations_a,
                        "fixed_network_evaluations": evaluations_b,
                        "neat_parameter_operations": operations_a,
                        "fixed_parameter_operations": operations_b}}


def _opening_blocks(records: list[dict]) -> list[float]:
    grouped = defaultdict(list)
    for record in records:
        grouped[record["meta"]["opening_id"]].append(record)
    if not grouped or any(len(pair) != 2 or
                          {r["meta"]["a_is_p1"] for r in pair} != {True, False}
                          for pair in grouped.values()):
        raise RuntimeError("Each opening must have exactly two color-swapped games")
    return [sum(_score_for_a(r) for r in grouped[key]) / 2.0 for key in sorted(grouped)]


def _percentile_interval(values: list[float]) -> list[float] | None:
    if not values:
        return None
    ordered = sorted(values)
    low = ordered[int(0.025 * (len(ordered) - 1))]
    high = ordered[int(0.975 * (len(ordered) - 1))]
    return [low, high]


def _block_bootstrap(blocks: list[float], samples: int, seed: int) -> list[float] | None:
    if not blocks or samples <= 0:
        return None
    rng = random.Random(seed)
    estimates = [sum(rng.choice(blocks) for _ in blocks) / len(blocks)
                 for _ in range(samples)]
    return _percentile_interval(estimates)


def _student_t_ci95(values: list[float]) -> list[float] | None:
    return student_t_interval(values)


def _crossed_bootstrap(seed_blocks: list[list[float]], samples: int,
                       seed: int) -> list[float] | None:
    """Resample seeds and shared opening indices; preserve cross-seed opening effects."""
    if not seed_blocks or samples <= 0:
        return None
    opening_count = len(seed_blocks[0])
    if not opening_count or any(len(blocks) != opening_count for blocks in seed_blocks):
        raise ValueError("Crossed bootstrap requires aligned, nonempty opening blocks")
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        sampled_seeds = [rng.choice(seed_blocks) for _ in seed_blocks]
        indices = [rng.randrange(opening_count) for _ in range(opening_count)]
        seed_scores = [sum(blocks[index] for index in indices) / opening_count
                       for blocks in sampled_seeds]
        estimates.append(sum(seed_scores) / len(seed_scores))
    return _percentile_interval(estimates)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rq", choices=("rq1_topo",), default="rq1_topo")
    parser.add_argument("--run-root", default=DEFAULT_RUN_ROOT)
    parser.add_argument("--suite", choices=("validation", "test"),
                        default="validation")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--bootstrap-samples", type=int,
                        help="development override; test uses the frozen protocol value")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--unlock-held-out", action="store_true",
                        help="required for the one-time final test evaluation")
    args = parser.parse_args(argv)
    if args.bootstrap_samples is not None and args.bootstrap_samples < 0:
        parser.error("--bootstrap-samples must be non-negative")
    if args.workers is not None and args.workers <= 0:
        parser.error("workers must be positive")
    if args.suite == "test" and not args.unlock_held_out and not args.dry_run:
        parser.error("test evaluation requires --unlock-held-out")
    if args.suite == "validation" and args.unlock_held_out:
        parser.error("--unlock-held-out is valid only with --suite test")

    protocol = load_protocol_manifest(args.run_root, args.rq)
    validate_frozen_source(protocol)
    frozen_samples = protocol["statistics"]["bootstrap_samples"]
    if args.bootstrap_samples is None:
        args.bootstrap_samples = frozen_samples
    if args.suite == "test":
        plan = protocol.get("analysis_plan") or {}
        if (protocol.get("study") != "confirmatory" or not plan.get("text", "").strip()
                or hashlib.sha256(plan["text"].encode()).hexdigest() != plan.get("sha256")):
            parser.error("Held-out evaluation requires a frozen confirmatory analysis plan")
        if args.bootstrap_samples != frozen_samples:
            parser.error("Test bootstrap count must match the frozen protocol")
    direct = protocol["direct_evaluation"]
    if direct["conditions"] != ["neat", "fixed_nonlinear"]:
        raise ValueError("Protocol does not declare the primary RQ1 conditions")
    run_dir = os.path.join(args.run_root, args.rq)
    marker_path = os.path.join(run_dir, "held_out_evaluation.json")

    partition = protocol["openings"][args.suite]
    available = (get_validation_openings() if args.suite == "validation"
                 else get_test_openings())
    opening_index = {opening.id: opening for opening in available}
    try:
        opening_ids = (direct["validation_opening_ids"] if args.suite == "validation"
                       else partition["ids"])
        if not opening_ids or len(set(opening_ids)) != len(opening_ids):
            raise ValueError("Evaluation openings must be nonempty and unique")
        openings = [opening_index[opening_id] for opening_id in opening_ids]
    except KeyError as error:
        raise ValueError("Frozen evaluation opening is unavailable") from error

    expected = {(cell["condition"], cell["seed"]): cell
                for cell in protocol["cells"]}
    neat_seeds = {seed for condition, seed in expected if condition == "neat"}
    fixed_seeds = {seed for condition, seed in expected if condition == "fixed_nonlinear"}
    if neat_seeds != fixed_seeds or not neat_seeds:
        raise ValueError("Direct evaluation requires matched NEAT/fixed seeds")

    bundle_name = f"direct_{args.suite}_d{direct['depth']}"
    bundle_path = os.path.join(run_dir, "evaluation", bundle_name)
    champions = []
    tasks_by_seed = {}
    # Validate every cell before spending compute or claiming the held-out set.
    for seed in sorted(neat_seeds):
        neat_cell = expected[("neat", seed)]
        fixed_cell = expected[("fixed_nonlinear", seed)]
        loaded = []
        for cell in (neat_cell, fixed_cell):
            cell_dir = os.path.join(run_dir, cell["directory"])
            run_manifest = validate_cell_manifest(cell_dir, cell)
            validate_run_complete(cell_dir, run_manifest)
            loaded.append(validate_champion_bundle(cell_dir, cell, protocol))
        (neat_genome, neat_manifest), (fixed_genome, fixed_manifest) = loaded
        champions.append({"seed": seed,
                          "neat": neat_manifest["selected"],
                          "fixed_nonlinear": fixed_manifest["selected"]})
        neat_specification = neat_spec(
            neat_genome, CONDITIONS[args.rq]["neat"]["config"], direct["depth"])
        fixed_specification = neat_spec(
            fixed_genome, CONDITIONS[args.rq]["fixed_nonlinear"]["config"], direct["depth"])
        tasks_by_seed[seed] = pair_opening_tasks(
            neat_specification, fixed_specification, openings,
            base_seed=(seed + 1) * 100_003, max_plies=direct["max_plies"],
            adjudicate=False,
            meta={"purpose": "direct_evaluation", "rq": args.rq,
                  "suite": args.suite, "training_seed": seed,
                  "condition_a": "neat", "condition_b": "fixed_nonlinear"})
    evaluation_manifest = {
        "schema": 2, "version": direct["version"],
        "research_protocol": protocol["research_protocol"],
        "study": protocol["study"],
        "protocol_manifest_sha256": _json_sha256(protocol),
        "evaluation_identity": evaluation_identity(__file__),
        "rq": args.rq, "suite": args.suite,
        "opening_partition": partition, "opening_ids": opening_ids,
        "depth": direct["depth"], "max_plies": direct["max_plies"], "adjudicate": False,
        "conditions": direct["conditions"], "champions": champions,
        "bootstrap_samples": args.bootstrap_samples,
    }
    print(f"Direct {args.suite}: {sum(map(len, tasks_by_seed.values()))} games, "
          f"depth={direct['depth']}, workers={args.workers or os.cpu_count()}", flush=True)
    if args.dry_run:
        return
    progress = Path(run_dir) / "evaluation" / f"{bundle_name}_progress"
    with evaluation_lock(Path(run_dir) / "evaluation" / ".direct_lock"):
        if os.path.exists(bundle_path):
            raise SystemExit(f"Immutable direct-evaluation bundle already exists: {bundle_path}")
        if args.suite == "test":
            claim = {"schema": 2, "status": "running", "manifest": evaluation_manifest}
            if os.path.exists(marker_path):
                if json.loads(Path(marker_path).read_text()) != claim:
                    raise ValueError("Held-out evaluation was consumed or its frozen job changed")
            else:
                # Claim before any game: interruption permits only this exact job to resume.
                atomic_json_dump(claim, marker_path)
        _evaluate(tasks_by_seed, args, evaluation_manifest, progress, bundle_path, marker_path)


def _evaluate(tasks_by_seed, args, evaluation_manifest, progress, bundle_path, marker_path):
    raw_records = []
    seed_summaries = []
    seed_blocks = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for seed, tasks in tasks_by_seed.items():
            records = run_resumable(tasks, executor, progress / f"seed_{seed}",
                                    evaluation_manifest, label=f"direct {args.suite} seed {seed}")
            summary = _summarize(records)
            blocks = _opening_blocks(records)
            summary["training_seed"] = seed
            summary["opening_block_ci95"] = _block_bootstrap(
                blocks, args.bootstrap_samples, seed=seed ^ 0xD1EC7)
            seed_summaries.append(summary)
            seed_blocks.append(blocks)
            raw_records.extend(records)
            print(f"  seed {seed}: NEAT {summary['wins']}-{summary['draws']}-"
                  f"{summary['losses']}, score={summary['score_rate']:.3f}")

    seed_rates = [summary["score_rate"] for summary in seed_summaries]
    mean_rate = sum(seed_rates) / len(seed_rates)
    aggregate = {
        "seeds": len(seed_rates), "games": len(raw_records),
        "mean_seed_score_rate": mean_rate,
        "mean_seed_advantage_over_even": mean_rate - 0.5,
        "seed_level_t_ci95": _student_t_ci95(seed_rates),
        "crossed_seed_opening_bootstrap_ci95": _crossed_bootstrap(
            seed_blocks, args.bootstrap_samples, seed=0xD1EC7),
        "primary_interval_scope": "independent training seeds; conditional on the frozen opening suite",
    }
    csv_output = io.StringIO()
    writer = csv.DictWriter(csv_output, fieldnames=[
        "training_seed", "games", "wins", "draws", "losses", "score",
        "score_rate", "draw_rate", "opening_block_ci95"])
    writer.writeheader()
    for summary in seed_summaries:
        writer.writerow({key: summary[key] for key in writer.fieldnames})
    files = {
        "summary.json": json.dumps({"per_seed": seed_summaries,
                                    "aggregate": aggregate}, indent=2, sort_keys=True),
        "summary.csv": csv_output.getvalue(),
        "games.jsonl": "".join(json.dumps(record, sort_keys=True) + "\n"
                                for record in raw_records),
    }
    evaluation_manifest["artifact_sha256"] = {
        name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()}
    files["manifest.json"] = json.dumps(evaluation_manifest, indent=2, sort_keys=True)
    atomic_directory_dump(files, bundle_path)
    if args.suite == "test":
        atomic_json_dump({
            "schema": 2, "status": "complete",
            "protocol_manifest_sha256": evaluation_manifest["protocol_manifest_sha256"],
            "bundle": str(bundle_path),
            "evaluation_manifest_sha256": hashlib.sha256(
                files["manifest.json"].encode()).hexdigest(),
        }, marker_path)
    print(f"Direct evaluation complete: mean seed score={mean_rate:.3f}")
    print(f"Wrote immutable bundle: {bundle_path}")


if __name__ == "__main__":
    main()
