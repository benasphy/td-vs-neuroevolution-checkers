"""Audit a frozen population across independent training-only game schedules."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pickle
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from statistics import mean, pstdev

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import neat

from ai.ladder import load_neat_config, neat_spec, genome_bytes
from ai.openings import OPENING_SUITE_VERSION
from ai.persist import atomic_directory_dump
from ai.train_path_a import (aggregate_fitness, build_fitness_tasks,
                              build_common_panel_tasks, genome_complexity,
                              pairwise_rank_reliability, build_run_manifest)
from experiments.evaluation import evaluation_identity, evaluation_lock, run_resumable


def _schedule_summary(records: list[dict], genome_ids: list[int], mode: str) -> dict:
    points, played = aggregate_fitness(records, genome_ids, mode)
    scores = {gid: points[gid] / max(played[gid], 1) for gid in genome_ids}
    values = list(scores.values())
    return {
        "scores": scores,
        "mean": mean(values),
        "standard_deviation": pstdev(values),
        "unique_scores": len(set(values)),
        "tie_fraction": 1.0 - len(set(values)) / len(values),
        "games_per_genome": {gid: played[gid] for gid in genome_ids},
    }


def _top_overlap(first: dict, second: dict, count: int) -> float:
    # Fractional inclusion at the cutoff avoids identical ID tie-breaks producing
    # perfect apparent repeatability for a population whose scores are all tied.
    def membership(scores):
        cutoff = sorted(scores.values(), reverse=True)[count - 1]
        above = sum(value > cutoff for value in scores.values())
        tied = sum(value == cutoff for value in scores.values())
        return {gid: (1.0 if value > cutoff else
                      (count - above) / tied if value == cutoff else 0.0)
                for gid, value in scores.items()}
    a, b = membership(first), membership(second)
    return sum(a[gid] * b[gid] for gid in a) / count


def _protocol_summary(schedules: list[list[dict]], genome_ids: list[int],
                      population: int) -> dict:
    result = {}
    for mode in ("strict", "shaped"):
        summaries = [_schedule_summary(records, genome_ids, mode) for records in schedules]
        top_count = max(2, population // 4)
        pairs = []
        for left, right in combinations(range(len(summaries)), 2):
            first, second = summaries[left]["scores"], summaries[right]["scores"]
            compared = sum(first[a] != first[b] and second[a] != second[b]
                           for a, b in combinations(genome_ids, 2))
            pairs.append({"schedules": [left, right], "compared_pairs": compared,
                          "rank_agreement": pairwise_rank_reliability(first, second, genome_ids),
                          "top_overlap": _top_overlap(first, second, top_count)})
        result[mode] = {
            "schedules": summaries, "schedule_pairs": pairs,
            "mean_rank_agreement": mean(pair["rank_agreement"] for pair in pairs),
            "mean_top_overlap": mean(pair["top_overlap"] for pair in pairs),
            "chance_top_overlap": top_count / population,
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="neat_value_config.txt")
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--checkpoint", help="audit a current-version checkpoint without evolving it")
    parser.add_argument("--schedules", type=int, default=3)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--peer-rounds", type=int, default=2)
    parser.add_argument("--openings", type=int, default=1)
    parser.add_argument("--anchors", type=int, default=2)
    parser.add_argument("--anchor-openings", type=int, default=2)
    parser.add_argument("--max-plies", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--min-reliability", type=float,
                        help="optional preregistered go/no-go threshold")
    parser.add_argument("--gate-mode", choices=("strict", "shaped"), default="shaped")
    parser.add_argument("--out", default=os.path.join(
        "runs", "evaluation", "fitness_signal_audit_v4"), help="immutable output bundle")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.population < 4 or args.population % 2:
        parser.error("population must be an even number of at least 4")
    if (args.depth <= 0 or args.peer_rounds <= 0 or args.openings <= 0 or
            args.anchors <= 0 or args.anchor_openings <= 0):
        parser.error("depth, rounds, openings, and anchors must be positive")
    if args.min_reliability is not None and not -1 <= args.min_reliability <= 1:
        parser.error("min-reliability must be in [-1, 1]")
    if args.schedules < 2 or args.max_plies <= 4:
        parser.error("Use at least two schedules and max-plies greater than 4")
    if args.openings > 32 or args.anchor_openings > 32:
        parser.error("Opening counts must not exceed the 32 training openings")
    if args.workers is not None and args.workers <= 0:
        parser.error("workers must be positive")

    config = load_neat_config(args.config, fresh=True)
    config.pop_size = args.population
    random.seed(args.seed)
    checkpoint_hash = None
    generation = 0
    if args.checkpoint:
        checkpoint_hash = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
        with gzip.open(args.checkpoint, "rb") as file:
            saved = pickle.load(file)
        manifest = saved["manifest"]
        if manifest != build_run_manifest(args.config, **manifest["parameters"]):
            raise ValueError("Checkpoint source/config/environment differs; do not reinterpret old runs")
        population = saved["population"]
        generation = saved["generation"]
        eligible = [gid for gid, genome in population.items()
                    if genome_complexity(genome, config)["parameters"] <=
                    (manifest["parameters"]["parameter_budget"] or float("inf"))]
        if len(eligible) < args.population:
            parser.error("Requested population exceeds eligible checkpoint genomes")
        genome_ids = sorted(random.Random(args.seed).sample(sorted(eligible), args.population))
        archive = saved["training_state"]["hall_of_fame"]
        if len(archive) < args.anchors:
            parser.error("Checkpoint has fewer HOF entries than --anchors")
        panel = random.Random(args.seed ^ 0x5A17).sample(archive, args.anchors)
    else:
        population = neat.Population(config).population
        genome_ids = sorted(population)
        random.seed(args.seed ^ 0x5A17)
        panel = []
        for index in range(args.anchors):
            genome = config.genome_type(-(index + 1))
            genome.configure_new(config.genome_config)
            panel.append({"genome": genome,
                          "genome_sha256": hashlib.sha256(genome_bytes(genome)).hexdigest()})
        archive = panel
    specs = {gid: neat_spec(population[gid], args.config, args.depth) for gid in genome_ids}
    schedules = {"training_mix": [], "common_panel": []}
    for index in range(args.schedules):
        rng = random.Random(args.seed + 1009 * index)
        tasks, _ = build_fitness_tasks(genome_ids, specs, archive, rng, args.peer_rounds,
                                       args.openings, args.max_plies, generation)
        schedules["training_mix"].append(tasks)
        schedules["common_panel"].append(build_common_panel_tasks(
            genome_ids, specs, panel, rng, args.anchor_openings, args.max_plies, generation))
    total = sum(len(tasks) for group in schedules.values() for tasks in group)
    print(f"Fitness audit: {args.population} frozen genomes, {args.schedules} schedules, "
          f"{total} games at depth {args.depth}", flush=True)
    if not args.execute:
        print("Dry run only. Add --execute to audit training openings; no evolution is performed.")
        return
    settings = {key: value for key, value in vars(args).items()
                if key not in {"workers", "execute", "dry_run", "out", "checkpoint"}}
    job = {"version": "fitness-signal-audit-v4", "settings": settings,
           "opening_suite": OPENING_SUITE_VERSION, "evaluation_identity": evaluation_identity(),
           "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
           "checkpoint_sha256": checkpoint_hash, "generation": generation,
           "genomes": {str(gid): hashlib.sha256(specs[gid][1]).hexdigest() for gid in genome_ids},
           "complexity": {str(gid): genome_complexity(population[gid], config) for gid in genome_ids}}
    output = Path(args.out)
    with evaluation_lock(str(output) + ".lock"):
        if output.exists():
            raise FileExistsError(f"Immutable audit already exists: {output}")
        games = {name: [] for name in schedules}
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for name, group in schedules.items():
                for index, tasks in enumerate(group):
                    games[name].append(run_resumable(
                        tasks, executor, Path(str(output) + "_progress") / name / str(index), job,
                        label=f"{name} schedule {index + 1}/{args.schedules}"))
        protocols = {name: _protocol_summary(group, genome_ids, args.population)
                     for name, group in games.items()}
        for name, modes in protocols.items():
            for mode, summary in modes.items():
                print(f"{name} {mode}: mean rank agreement={summary['mean_rank_agreement']:+.3f}, "
                      f"top overlap={summary['mean_top_overlap']:.3f}")
        # This gate is descriptive, not a significance test of learning.
        gate_pass = (None if args.min_reliability is None else all(
            pair["compared_pairs"] > 0 and pair["rank_agreement"] >= args.min_reliability
            for pair in protocols["training_mix"][args.gate_mode]["schedule_pairs"]))
        files = {"summary.json": json.dumps({"protocols": protocols, "gate_pass": gate_pass,
                                             "gate": f"training_mix_{args.gate_mode}_all_schedule_pairs"},
                                            indent=2, sort_keys=True),
                 "games.json": json.dumps(games, sort_keys=True)}
        job["artifact_sha256"] = {name: hashlib.sha256(text.encode()).hexdigest()
                                  for name, text in files.items()}
        files["manifest.json"] = json.dumps(job, indent=2, sort_keys=True)
        atomic_directory_dump(files, str(output))
    print(f"Saved {output}")
    if gate_pass is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
