"""Measure generation-zero fitness signal without performing evolution."""

from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, pstdev

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import neat

from ai.arena import run_tasks
from ai.ladder import load_neat_config, neat_spec
from ai.openings import OPENING_SUITE_VERSION
from ai.persist import atomic_json_dump
from ai.train_path_a import (aggregate_fitness, build_fitness_tasks,
                             build_common_panel_tasks, genome_complexity,
                             pairwise_rank_reliability)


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
    top_a = set(sorted(first, key=lambda gid: (-first[gid], gid))[:count])
    top_b = set(sorted(second, key=lambda gid: (-second[gid], gid))[:count])
    return len(top_a & top_b) / count


def _protocol_summary(schedules: list[list[dict]], genome_ids: list[int],
                      population: int) -> dict:
    result = {}
    for mode in ("strict", "shaped"):
        first = _schedule_summary(schedules[0], genome_ids, mode)
        second = _schedule_summary(schedules[1], genome_ids, mode)
        top_count = max(2, population // 4)
        result[mode] = {
            "schedule_a": first,
            "schedule_b": second,
            "pairwise_rank_reliability": pairwise_rank_reliability(
                first["scores"], second["scores"], genome_ids),
            "top_quartile_overlap": _top_overlap(
                first["scores"], second["scores"], top_count),
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="neat_value_config.txt")
    parser.add_argument("--population", type=int, default=24)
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
    parser.add_argument("--out", default=os.path.join(
        "runs", "evaluation", "fitness_signal_audit_v2.json"))
    args = parser.parse_args(argv)

    if args.population < 4 or args.population % 2:
        parser.error("population must be an even number of at least 4")
    if (args.depth <= 0 or args.peer_rounds <= 0 or args.openings <= 0 or
            args.anchors <= 0 or args.anchor_openings <= 0):
        parser.error("depth, rounds, openings, and anchors must be positive")
    if args.min_reliability is not None and not -1 <= args.min_reliability <= 1:
        parser.error("min-reliability must be in [-1, 1]")

    config = load_neat_config(args.config, fresh=True)
    config.pop_size = args.population
    random.seed(args.seed)
    population = neat.Population(config)
    genome_ids = sorted(population.population)
    specs = {gid: neat_spec(population.population[gid], args.config, args.depth)
             for gid in genome_ids}

    evolution_state = random.getstate()
    random.seed(args.seed ^ 0x5A17)
    panel = []
    for index in range(args.anchors):
        genome = neat.DefaultGenome(-(index + 1))
        genome.configure_new(config.genome_config)
        panel.append({
            "genome": genome,
            "genome_sha256": hashlib.sha256(pickle.dumps(genome)).hexdigest(),
            "generation": -1,
            "gate_score": "fixed_training_anchor",
            "fitness_mode": "audit",
        })
    random.setstate(evolution_state)

    peer_schedules = []
    panel_schedules = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for schedule_index in range(2):
            rng = random.Random(args.seed + 1009 * schedule_index)
            tasks, _ = build_fitness_tasks(
                genome_ids, specs, [], rng, args.peer_rounds, args.openings,
                args.max_plies, generation=0)
            records = run_tasks(tasks, executor, chunksize=2)
            if len(records) != len(tasks):
                raise RuntimeError("Fitness audit lost game records")
            peer_schedules.append(records)

            panel_tasks = build_common_panel_tasks(
                genome_ids, specs, panel, rng, args.anchor_openings,
                args.max_plies, generation=0)
            panel_records = run_tasks(panel_tasks, executor, chunksize=2)
            if len(panel_records) != len(panel_tasks):
                raise RuntimeError("Common-panel audit lost game records")
            panel_schedules.append(panel_records)

    protocols = {
        "sparse_peer": _protocol_summary(
            peer_schedules, genome_ids, args.population),
        "common_panel": _protocol_summary(
            panel_schedules, genome_ids, args.population),
    }
    for protocol, summaries in protocols.items():
        for mode in ("strict", "shaped"):
            first = summaries[mode]["schedule_a"]
            reliability = summaries[mode]["pairwise_rank_reliability"]
            draw_rate = (sum(r["winner"] == 0 for r in
                             (peer_schedules if protocol == "sparse_peer"
                              else panel_schedules)[0]) /
                         len((peer_schedules if protocol == "sparse_peer"
                              else panel_schedules)[0]))
            print(f"{protocol:12s} {mode:6s}: reliability={reliability:+.3f}, "
                  f"top-overlap={summaries[mode]['top_quartile_overlap']:.3f}, "
                  f"unique={first['unique_scores']}/{args.population}, "
                  f"draw-rate={draw_rate:.3f}")

    gate_pass = (args.min_reliability is None or
                 protocols["common_panel"]["strict"]
                 ["pairwise_rank_reliability"] >=
                 args.min_reliability)
    payload = {
        "version": "fitness-signal-audit-v2",
        "opening_suite": OPENING_SUITE_VERSION,
        "config": os.path.basename(args.config),
        "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        "seed": args.seed,
        "population": args.population,
        "depth": args.depth,
        "peer_rounds": args.peer_rounds,
        "openings_per_round": args.openings,
        "anchors": args.anchors,
        "anchor_openings": args.anchor_openings,
        "max_plies": args.max_plies,
        "peer_games_per_schedule": len(peer_schedules[0]),
        "panel_games_per_schedule": len(panel_schedules[0]),
        "initial_complexity": {
            gid: genome_complexity(population.population[gid])
            for gid in genome_ids
        },
        "protocols": protocols,
        "gate_threshold": args.min_reliability,
        "gate_pass": gate_pass,
        "games": {"sparse_peer": peer_schedules,
                  "common_panel": panel_schedules},
    }
    atomic_json_dump(payload, args.out)
    print(f"Saved {args.out}")
    if not gate_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
