"""Dry-run-first runner for corrected, provenance-bearing pilot experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai.openings import (OPENING_SUITE_VERSION, get_calibration_openings,
                         get_test_openings, get_training_openings,
                         get_validation_openings)
from ai.persist import atomic_json_dump
from ai.train_path_a import (GATE_GAMES, GATE_THRESHOLD,
                              RESEARCH_PROTOCOL_VERSION, build_run_manifest,
                              genome_complexity, ladder_calibration_manifest)

ROOT = Path(__file__).resolve().parent.parent
VALUE_CONFIG = str(ROOT / "neat_value_config.txt")
FIXED_CONFIG = str(ROOT / "neat_fixed_config.txt")
FIXED_NONLINEAR_CONFIG = str(ROOT / "neat_fixed_nonlinear_config.txt")
DEFAULT_RUN_ROOT = str(ROOT / "runs" / "corrected_pilot_v4")
CHAMPION_SELECTION_RUNGS = ("material-d2", "material-d4")

CONDITIONS = {
    "rq1_topo": {
        "neat": {"config": VALUE_CONFIG, "depth": 4,
                 "parameter_budget": 305, "primary": True},
        "fixed_nonlinear": {"config": FIXED_NONLINEAR_CONFIG, "depth": 4,
                            "parameter_budget": 305, "primary": True},
        "fixed": {"config": FIXED_CONFIG, "depth": 4,
                  "parameter_budget": 37, "primary": False},
    },
    "rq2_amp": {
        "d2": {"config": VALUE_CONFIG, "depth": 2,
               "parameter_budget": 305, "primary": True},
        "d4": {"config": VALUE_CONFIG, "depth": 4,
               "parameter_budget": 305, "primary": True},
        "d6": {"config": VALUE_CONFIG, "depth": 6,
               "parameter_budget": 305, "primary": True},
    },
}


def _sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selected_conditions(rq: str, include_sensitivity: bool = False) -> dict:
    return {
        name: values for name, values in CONDITIONS[rq].items()
        if values["primary"] or include_sensitivity
    }


def protocol_path(run_root: str, rq: str) -> str:
    return os.path.join(run_root, rq, "protocol_manifest.json")


def load_protocol_manifest(run_root: str, rq: str) -> dict:
    path = protocol_path(run_root, rq)
    if not os.path.exists(path):
        raise ValueError(f"Missing corrected protocol manifest: {path}")
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("research_protocol") != RESEARCH_PROTOCOL_VERSION:
        raise ValueError(f"Incompatible protocol manifest: {path}. Preserve older runs; "
                         "use a new run root for corrected search.")
    if manifest.get("schema") != 3:
        raise ValueError(f"Unsupported protocol manifest schema: {path}")
    return manifest


def validate_frozen_source(protocol_manifest: dict) -> None:
    """Refuse research operations after source, config, or environment drift."""
    rq = protocol_manifest["rq"]
    for cell in protocol_manifest["cells"]:
        expected = cell["run_manifest"]
        config_path = CONDITIONS[rq][cell["condition"]]["config"]
        current = build_run_manifest(config_path, **expected["parameters"])
        if current != expected:
            raise ValueError(
                f"Source or environment differs from frozen protocol: {cell['directory']}")


def validate_cell_manifest(cell_dir: str, expected: dict) -> dict:
    path = os.path.join(cell_dir, "run_manifest.json")
    if not os.path.exists(path):
        raise ValueError(f"Missing run manifest: {path}")
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    wanted = expected.get("run_manifest")
    if not isinstance(wanted, dict):
        raise ValueError(f"Protocol cell lacks frozen run manifest: {cell_dir}")
    if manifest != wanted:
        changed = sorted(key for key in set(manifest) | set(wanted)
                         if manifest.get(key) != wanted.get(key))
        raise ValueError(f"Invalid corrected run {cell_dir}: {', '.join(changed)}")
    return manifest


def validate_run_complete(cell_dir: str, manifest: dict) -> dict:
    path = os.path.join(cell_dir, "run_complete.json")
    if not os.path.exists(path):
        raise ValueError(f"Missing completion marker: {path}")
    with open(path, encoding="utf-8") as file:
        completion = json.load(file)
    expected_hash = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    target = manifest.get("parameters", {}).get("target_generations")
    problems = []
    if completion.get("schema") != 2:
        problems.append("schema")
    if completion.get("research_protocol") != RESEARCH_PROTOCOL_VERSION:
        problems.append("research_protocol")
    if completion.get("manifest_sha256") != expected_hash:
        problems.append("manifest_sha256")
    if completion.get("target_generations") != target:
        problems.append("target_generations")
    if completion.get("completed_generations", -1) < (target or 0):
        problems.append("completed_generations")
    winner_name = completion.get("winner_file")
    if winner_name != "best_value_genome.pkl":
        problems.append("winner_file")
    else:
        winner_path = os.path.join(cell_dir, winner_name)
        if not os.path.exists(winner_path):
            problems.append("winner_file")
        elif _sha256(winner_path) != completion.get("winner_sha256"):
            problems.append("winner_sha256")
    if problems:
        raise ValueError(f"Invalid completion marker {cell_dir}: {', '.join(problems)}")
    return completion


def build_protocol_manifest(args, conditions: dict, overrides: dict) -> dict:
    enable_probes = getattr(args, "enable_probes", True)
    selection_policy = getattr(args, "selection", "final")
    selection_every = getattr(args, "selection_every", 5)
    checkpoint_generations = (sorted(set(
        list(range(selection_every, args.generations + 1, selection_every)) +
        [args.generations])) if selection_policy == "playoff" else [args.generations])
    analysis_plan = getattr(args, "analysis_plan", None)
    settings = {
        "generations": args.generations,
        "seeds": args.seeds,
        "peer_rounds": args.peer_rounds,
        "probe_every": args.probe_every,
        "probe_games": args.probe_games,
        "fitness_mode": args.fitness_mode,
        "fitness_openings": args.fitness_openings,
        "candidate_top_k": args.candidate_top_k,
        "candidate_openings": args.candidate_openings,
        "rank_reliability_threshold": args.min_rank_reliability,
        "ladder_min_gap": args.min_ladder_gap,
        "evaluation_depth": args.evaluation_depth,
        "enable_probes": enable_probes,
        "overrides": overrides,
    }
    condition_records = {
        name: {"config": Path(values["config"]).name,
               "config_sha256": _sha256(values["config"]),
               "depth": values["depth"],
               "parameter_budget": values["parameter_budget"]}
        for name, values in conditions.items()
    }
    cells = []
    for name, values in conditions.items():
        from ai.ladder import load_neat_config
        config = load_neat_config(values["config"], fresh=True)
        pop_size = int(overrides.get("pop_size", config.pop_size))
        max_plies = int(overrides.get("max_plies", 150))
        for seed in args.seeds:
            run_manifest = build_run_manifest(
                values["config"], seed=seed, depth=values["depth"],
                pop_size=pop_size, target_generations=args.generations,
                peer_rounds=args.peer_rounds, probe_every=args.probe_every,
                probe_games=args.probe_games, max_plies=max_plies,
                fitness_mode=args.fitness_mode,
                fitness_openings=args.fitness_openings,
                candidate_top_k=args.candidate_top_k,
                candidate_openings=args.candidate_openings,
                parameter_budget=values["parameter_budget"],
                rank_reliability_threshold=args.min_rank_reliability,
                ladder_min_gap=args.min_ladder_gap, gate_games=GATE_GAMES,
                gate_threshold=GATE_THRESHOLD, enable_probes=enable_probes,
                publish_web_genome=False, initial_hof_anchors=1)
            cells.append({
                "condition": name, "seed": seed,
                "directory": f"{name}_s{seed}",
                "config_sha256": condition_records[name]["config_sha256"],
                "source_sha256": run_manifest["source_sha256"],
                "run_manifest": run_manifest,
            })

    partitions = {}
    for name, suite in (("training", get_training_openings()),
                        ("calibration", get_calibration_openings()),
                        ("validation", get_validation_openings()),
                        ("test", get_test_openings())):
        payload = [opening.to_dict() | {
            "position": [opening.position.m1, opening.position.k1,
                         opening.position.m2, opening.position.k2,
                         opening.position.turn, opening.position.hmc]
        } for opening in suite]
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        partitions[name] = {"count": len(suite),
                            "ids": [opening.id for opening in suite],
                            "sha256": hashlib.sha256(encoded).hexdigest()}

    return {"schema": 3, "research_protocol": RESEARCH_PROTOCOL_VERSION,
            "runner_sha256": _sha256(__file__),
            "study": getattr(args, "study", "pilot"),
            "analysis_plan": ({"text": Path(analysis_plan).read_text(encoding="utf-8"),
                               "sha256": hashlib.sha256(Path(analysis_plan).read_text(
                                   encoding="utf-8").encode()).hexdigest()} if analysis_plan else None),
            "statistics": {"bootstrap_samples": 10_000, "confidence": 0.95,
                           "primary": "seed_level_student_t", "null_score": 0.5,
                           "secondary": "crossed_seed_opening_bootstrap"},
            "opening_suite": OPENING_SUITE_VERSION, "rq": args.rq,
            "conditions": condition_records, "settings": settings,
            "openings": partitions,
            "ladder_calibration": ladder_calibration_manifest(),
            "champion_selection": {
                "version": "scheduled-selection-v2",
                "policy": selection_policy,
                "checkpoint_generations": checkpoint_generations,
                "suite": "validation",
                "opening_ids": partitions["validation"]["ids"][
                    :getattr(args, "selection_openings", 8)],
                "opening_sha256": partitions["validation"]["sha256"],
                "rungs": list(CHAMPION_SELECTION_RUNGS),
                "depth": args.evaluation_depth,
                "max_plies": int(overrides.get("max_plies", 150)),
                "outcome": "strict_wdl",
            },
            "direct_evaluation": {
                "version": "seed-matched-direct-v2",
                "conditions": ["neat", "fixed_nonlinear"],
                "depth": args.evaluation_depth,
                "max_plies": int(overrides.get("max_plies", 150)),
                "outcome": "strict_wdl",
                "paired_colors": True,
                "validation_opening_ids": partitions["validation"]["ids"][
                    :getattr(args, "development_openings", 8)],
            },
            "primary_endpoint": "seed-matched direct strict score",
            "independent_unit": "training_seed", "cells": cells}


def estimate_cell_games(pop_size: int, generations: int, peer_rounds: int,
                        fitness_openings: int, candidate_top_k: int,
                        candidate_openings: int, probe_every: int,
                        probe_games: int) -> int:
    peer = (pop_size + pop_size % 2) * peer_rounds * fitness_openings
    later = (pop_size * 2 * fitness_openings +
             candidate_top_k * 2 * candidate_openings + GATE_GAMES)
    probes = sum(1 for generation in range(generations)
                 if generation % probe_every == 0) * 4 * probe_games
    return generations * (peer + later) + probes


def _parse_overrides(values) -> dict:
    overrides = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Override must be key=value: {value}")
        key, raw = value.split("=", 1)
        try:
            overrides[key] = int(raw)
        except ValueError as error:
            raise ValueError(f"Override {key} must be an integer") from error
    allowed = {"pop_size", "max_plies"}
    unknown = overrides.keys() - allowed
    if unknown:
        raise ValueError("Unsupported overrides: " + ", ".join(sorted(unknown)))
    return overrides


def _preflight(args, conditions: dict, overrides: dict) -> list[str]:
    from ai.ladder import load_neat_config
    import neat

    if len(args.seeds) != len(set(args.seeds)):
        raise ValueError("Corrected pilot seed values must be unique")
    study = getattr(args, "study", "pilot")
    if study == "pilot":
        if not 2 <= len(args.seeds) <= 3 or not 1 <= args.generations <= 50:
            raise ValueError("Pilot requires 2 or 3 seeds and 1 to 50 generations")
    else:
        if len(args.seeds) < 5 or args.generations <= 0:
            raise ValueError("Confirmatory runs require at least 5 seeds and positive generations; "
                             "justify the actual sample size in the analysis plan")
        plan = getattr(args, "analysis_plan", None)
        if not plan or not Path(plan).is_file() or not Path(plan).read_text().strip():
            raise ValueError("Confirmatory runs require a nonempty --analysis-plan file")
    if args.rq != "rq1_topo":
        raise ValueError("The corrected research workflow supports RQ1 only; RQ2 is deferred")
    if any(value <= 0 for value in (args.evaluation_depth, args.peer_rounds,
                                    args.probe_every, args.candidate_top_k)):
        raise ValueError("Depth, rounds, intervals, and candidate count must be positive")
    if args.probe_games not in range(2, 33, 2):
        raise ValueError("probe-games must be an even number from 2 to 32")
    if (args.min_rank_reliability is not None and
            not -1.0 <= args.min_rank_reliability <= 1.0):
        raise ValueError("min-rank-reliability must be in [-1, 1]")
    for value in (args.fitness_openings, args.candidate_openings,
                  getattr(args, "selection_openings", 8),
                  getattr(args, "development_openings", 8)):
        if not 1 <= value <= 32:
            raise ValueError("Opening counts must be between 1 and 32")
    if getattr(args, "selection_every", 5) % 5 or getattr(args, "selection_every", 5) <= 0:
        raise ValueError("selection-every must be a positive multiple of the 5-generation checkpoint interval")
    if overrides.get("pop_size", 96) < 4 or overrides.get("max_plies", 150) <= 4:
        raise ValueError("Population must be at least 4 and max-plies must exceed the 4-ply openings")

    suites = [get_training_openings(), get_calibration_openings(),
              get_validation_openings(), get_test_openings()]
    hashes = [{opening.position.hash for opening in suite} for suite in suites]
    if any(hashes[i] & hashes[j] for i in range(len(hashes))
           for j in range(i + 1, len(hashes))):
        raise ValueError("Opening suites are not disjoint")

    lines = []
    for name, condition in conditions.items():
        cfg = load_neat_config(condition["config"], fresh=True)
        pop_size = int(overrides.get("pop_size", cfg.pop_size))
        genome = cfg.genome_type(0)
        genome.configure_new(cfg.genome_config)
        complexity = genome_complexity(genome, cfg)
        if complexity["parameters"] > condition["parameter_budget"]:
            raise ValueError(f"{name} starts above its parameter budget")
        structural_rates = (cfg.genome_config.conn_add_prob,
                            cfg.genome_config.conn_delete_prob,
                            cfg.genome_config.node_add_prob,
                            cfg.genome_config.node_delete_prob)
        if name == "neat" and not any(structural_rates):
            raise ValueError("neat condition has no structural mutation")
        if name.startswith("fixed") and any(structural_rates):
            raise ValueError(f"{name} condition has structural mutation enabled")
        if name.startswith("fixed") and cfg.genome_config.enabled_mutate_rate != 0.0:
            raise ValueError(f"{name} condition can mutate connection enable state")
        if name == "fixed_nonlinear" and complexity["parameters"] != condition["parameter_budget"]:
            raise ValueError("fixed_nonlinear does not exactly fill its parameter budget")
        games = estimate_cell_games(
            pop_size, args.generations, args.peer_rounds,
            args.fitness_openings, args.candidate_top_k,
            args.candidate_openings, args.probe_every, args.probe_games)
        if not getattr(args, "enable_probes", True):
            games -= len(range(0, args.generations, args.probe_every)) * 4 * args.probe_games
        lines.append(f"{name}: pop={pop_size}, depth={condition['depth']}, "
                     f"initial_mutable_params={complexity['parameters']}, "
                     f"cap={condition['parameter_budget']}, games={games}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rq", choices=sorted(CONDITIONS), required=True)
    parser.add_argument("--study", choices=("pilot", "confirmatory"), default="pilot")
    parser.add_argument("--analysis-plan", help="frozen sample-size rationale, endpoints, and failure policy")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--generations", type=int, default=25)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--only", nargs="*", default=None,
                        help="execute only listed <condition>_s<seed> cells")
    parser.add_argument("--run-root", default=None)
    parser.add_argument("--include-sensitivity", action="store_true",
                        help="also run the lower-capacity fixed-direct control")
    parser.add_argument("--peer-rounds", type=int, default=2)
    parser.add_argument("--probe-every", type=int, default=5)
    parser.add_argument("--probe-games", type=int, default=8)
    parser.add_argument("--fitness-mode", choices=("strict", "shaped"),
                        default="shaped")
    parser.add_argument("--fitness-openings", type=int, default=1)
    parser.add_argument("--candidate-top-k", type=int, default=3)
    parser.add_argument("--candidate-openings", type=int, default=2)
    parser.add_argument("--evaluation-depth", type=int, default=4,
                         help="frozen common depth for champion selection and direct evaluation")
    parser.add_argument("--selection", choices=("final", "playoff"), default="final",
                        help="final selects the final generation candidate without additional games")
    parser.add_argument("--selection-every", type=int, default=5)
    parser.add_argument("--selection-openings", type=int, default=8)
    parser.add_argument("--development-openings", type=int, default=8)
    parser.add_argument("--no-probes", action="store_false", dest="enable_probes",
                        help="skip descriptive ladder probes and calibration unless a ladder gap is requested")
    parser.add_argument("--min-ladder-gap", type=float,
                        help="preregistered minimum Elo gap d1<d2<d4")
    parser.add_argument("--min-rank-reliability", type=float,
                        help="preregistered pairwise rank-agreement threshold")
    parser.add_argument("--extra", nargs="*", default=[])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true",
                      help="run games after preflight (default only prints plan)")
    mode.add_argument("--dry-run", action="store_true",
                      help="explicitly print the plan without running games")
    args = parser.parse_args(argv)
    if args.run_root is None:
        args.run_root = (DEFAULT_RUN_ROOT if args.study == "pilot" else
                         str(ROOT / "runs" / "confirmatory_v4"))
    if args.workers is not None and args.workers <= 0:
        parser.error("workers must be positive")

    try:
        overrides = _parse_overrides(args.extra)
        conditions = selected_conditions(args.rq, args.include_sensitivity)
        if args.only:
            known_cells = {f"{name}_s{seed}" for name in conditions
                           for seed in args.seeds}
            unknown = sorted(set(args.only) - known_cells)
            if unknown:
                raise ValueError("Unknown --only cells: " + ", ".join(unknown))
        lines = _preflight(args, conditions, overrides)
    except ValueError as error:
        parser.error(str(error))

    print(f"Corrected {args.study} {args.rq}: {len(conditions)} conditions x "
          f"{len(set(args.seeds))} seeds x {args.generations} generations")
    for line in lines:
        print(f"  {line}")
    print("  estimates assume every evolving genome remains within the cap")
    candidate_count = (len(set(list(range(args.selection_every, args.generations + 1,
                                         args.selection_every)) + [args.generations]))
                       if args.selection == "playoff" else 0)
    selection_games = len(conditions) * len(args.seeds) * candidate_count * args.selection_openings * 4
    print(f"  champion selection: {selection_games} games; depth={args.evaluation_depth}")
    print(f"  development direct evaluation: {len(args.seeds) * args.development_openings * 2} games")
    print(f"  run root: {args.run_root}")

    if not args.execute:
        print("Dry run only. Use --execute to run; probes also require --min-ladder-gap.")
        return
    if args.enable_probes and args.min_ladder_gap is None:
        parser.error("--execute requires a preregistered --min-ladder-gap")
    if (args.min_rank_reliability is not None and
            not -1.0 <= args.min_rank_reliability <= 1.0):
        parser.error("--min-rank-reliability must be in [-1, 1]")

    manifest = build_protocol_manifest(args, conditions, overrides)
    manifest_path = protocol_path(args.run_root, args.rq)
    if os.path.exists(manifest_path):
        if load_protocol_manifest(args.run_root, args.rq) != manifest:
            parser.error("Existing protocol manifest differs; choose a new --run-root")
    else:
        atomic_json_dump(manifest, manifest_path)

    from ai.persist import newest_checkpoint
    from ai.train_path_a import run_training

    for cell in manifest["cells"]:
        name = cell["condition"]
        seed = cell["seed"]
        cell_name = cell["directory"]
        if args.only and cell_name not in args.only:
            continue
        condition = conditions[name]
        expected_manifest = cell["run_manifest"]
        current_manifest = build_run_manifest(
            condition["config"], **expected_manifest["parameters"])
        if current_manifest != expected_manifest:
            parser.error(f"Source or environment changed after protocol freeze: {cell_name}")
        out_dir = os.path.join(args.run_root, args.rq, cell_name)
        if os.path.exists(os.path.join(out_dir, "run_complete.json")):
            validate_cell_manifest(out_dir, cell)
            validate_run_complete(out_dir, expected_manifest)
            print(f"  keep completed cell: {cell_name}", flush=True)
            continue
        resume = newest_checkpoint(out_dir)
        print(f"\n=== {args.rq} / {cell_name} -> {out_dir} ===", flush=True)
        if resume:
            print(f"    auto-resuming from {resume}", flush=True)
        run_training(
            config_path=condition["config"], generations=args.generations,
            depth=condition["depth"], workers=args.workers, seed=seed,
            out_dir=out_dir, resume=resume, peer_rounds=args.peer_rounds,
            probe_every=args.probe_every, probe_games=args.probe_games,
            fitness_mode=args.fitness_mode,
            fitness_openings=args.fitness_openings,
            candidate_top_k=args.candidate_top_k,
            candidate_openings=args.candidate_openings,
            parameter_budget=condition["parameter_budget"],
            enable_probes=args.enable_probes,
            rank_reliability_threshold=args.min_rank_reliability,
            ladder_min_gap=args.min_ladder_gap, **overrides)


if __name__ == "__main__":
    main()
