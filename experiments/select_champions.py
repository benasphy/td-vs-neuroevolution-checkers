"""Select the final-generation candidate or run a preregistered development playoff."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai.arena import pair_opening_tasks
from ai.ladder import LADDER, load_neat_config, neat_spec, genome_bytes
from ai.openings import get_validation_openings
from ai.persist import atomic_directory_dump
from ai.value_net import phenotype_complexity
from experiments.evaluation import evaluation_identity, evaluation_lock, run_resumable
from experiments.run_experiment import (
    CONDITIONS,
    DEFAULT_RUN_ROOT,
    load_protocol_manifest,
    validate_cell_manifest,
    validate_frozen_source,
    validate_run_complete,
)

BUNDLE_NAME = "champion_selection"


def _json_sha256(value) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _genome_bytes(genome) -> bytes:
    return genome_bytes(genome)


def _summarize(records: list[dict]) -> dict:
    wins = draws = losses = 0
    for record in records:
        a_is_p1 = record["meta"]["a_is_p1"]
        winner = record["winner"]
        wins += int((a_is_p1 and winner == 1) or (not a_is_p1 and winner == 2))
        draws += int(winner == 0)
        losses += int((a_is_p1 and winner == 2) or (not a_is_p1 and winner == 1))
    if wins + draws + losses != len(records):
        raise RuntimeError("Champion-playoff W/D/L reconciliation failed")
    return {"games": len(records), "wins": wins, "draws": draws,
            "losses": losses, "score": wins + 0.5 * draws,
            "score_rate": (wins + 0.5 * draws) / max(len(records), 1)}


def collect_candidates(cell_dir: str, run_manifest: dict, selection: dict) -> list[dict]:
    """Only scheduled checkpoints count; interruption snapshots never add candidates."""
    by_hash = {}
    if selection["policy"] == "final" and selection["checkpoint_generations"] != [
            run_manifest["parameters"]["target_generations"]]:
        raise ValueError("Final selection must use only the target-generation checkpoint")
    for next_generation in selection["checkpoint_generations"]:
        path = Path(cell_dir) / f"neat-checkpoint-{next_generation}"
        if not path.exists():
            raise ValueError(f"Missing scheduled checkpoint: {path}")
        with gzip.open(path, "rb") as file:
            payload = pickle.load(file)
        if payload.get("manifest") != run_manifest:
            raise ValueError(f"Checkpoint manifest mismatch: {path}")
        if payload.get("generation") != next_generation:
            raise ValueError(f"Checkpoint generation mismatch: {path}")
        genome = payload.get("training_state", {}).get("state", {}).get("latest_best")
        if genome is None:
            raise ValueError(f"Scheduled checkpoint lacks a candidate: {path}")
        data = _genome_bytes(genome)
        digest = hashlib.sha256(data).hexdigest()
        by_hash.setdefault(digest, {
            "genome": genome, "genome_sha256": digest,
            "generation": next_generation - 1,
            "source": f"checkpoint-{next_generation}:latest_best",
        })

    if not by_hash:
        raise ValueError(f"No selectable genomes in checkpoints: {cell_dir}")
    return sorted(by_hash.values(), key=lambda item: (
        item["generation"] if item["generation"] is not None else 10**9,
        item["genome_sha256"],
    ))


def validate_champion_bundle(cell_dir: str, expected_cell: dict,
                             protocol_manifest: dict) -> tuple[object, dict]:
    bundle = Path(cell_dir) / BUNDLE_NAME
    manifest_path = bundle / "manifest.json"
    genome_path = bundle / "champion.pkl"
    if not manifest_path.exists() or not genome_path.exists():
        raise ValueError(f"Missing champion bundle: {bundle}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    genome_bytes = genome_path.read_bytes()
    problems = []
    if manifest.get("schema") != 1:
        problems.append("schema")
    if manifest.get("protocol_manifest_sha256") != _json_sha256(protocol_manifest):
        problems.append("protocol_manifest_sha256")
    if manifest.get("cell") != expected_cell["directory"]:
        problems.append("cell")
    if manifest.get("run_manifest_sha256") != _json_sha256(expected_cell["run_manifest"]):
        problems.append("run_manifest_sha256")
    if manifest.get("selected", {}).get("genome_sha256") != hashlib.sha256(genome_bytes).hexdigest():
        problems.append("genome_sha256")
    selection = protocol_manifest["champion_selection"]
    if manifest.get("selection_protocol") != selection:
        problems.append("selection_protocol")
    if manifest.get("evaluation_identity") != evaluation_identity(__file__):
        problems.append("evaluation_identity")
    for name, digest in manifest.get("artifact_sha256", {}).items():
        path = bundle / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(name)
    if set(manifest.get("artifact_sha256", {})) != {"games.jsonl", "summary.csv"}:
        problems.append("artifact_sha256")
    if problems:
        raise ValueError(f"Invalid champion bundle {bundle}: {', '.join(problems)}")
    return pickle.loads(genome_bytes), manifest


def _select_cell(cell_dir: str, expected_cell: dict, protocol_manifest: dict,
                 executor) -> None:
    bundle_path = os.path.join(cell_dir, BUNDLE_NAME)
    if os.path.exists(bundle_path):
        validate_champion_bundle(cell_dir, expected_cell, protocol_manifest)
        print(f"  keep existing validated champion: {expected_cell['directory']}")
        return

    run_manifest = validate_cell_manifest(cell_dir, expected_cell)
    validate_run_complete(cell_dir, run_manifest)
    selection = protocol_manifest["champion_selection"]
    candidates = collect_candidates(cell_dir, run_manifest, selection)
    opening_index = {opening.id: opening for opening in get_validation_openings()}
    try:
        openings = [opening_index[opening_id]
                    for opening_id in selection["opening_ids"]]
    except KeyError as error:
        raise ValueError("Frozen validation opening is unavailable") from error

    condition = expected_cell["condition"]
    config_path = CONDITIONS[protocol_manifest["rq"]][condition]["config"]
    config = load_neat_config(config_path)
    rung_specs = dict(LADDER)
    all_records = []
    rows = []
    identity = evaluation_identity(__file__)
    job_manifest = {"protocol_sha256": _json_sha256(protocol_manifest),
                    "evaluation_identity": identity, "cell": expected_cell["directory"]}
    for candidate_index, candidate in enumerate(candidates):
        spec = neat_spec(candidate["genome"], config_path, selection["depth"])
        rung_summaries = {}
        candidate_records = []
        rungs = selection["rungs"] if selection["policy"] == "playoff" else []
        for rung_index, rung in enumerate(rungs):
            tasks = pair_opening_tasks(
                spec, rung_specs[rung], openings,
                base_seed=expected_cell["seed"] * 10_007 + rung_index,
                max_plies=selection["max_plies"], adjudicate=False,
                meta={"purpose": "champion_selection", "cell": expected_cell["directory"],
                      "candidate_sha256": candidate["genome_sha256"],
                      "candidate_index": candidate_index, "rung": rung})
            records = run_resumable(
                tasks, executor, Path(cell_dir) / "selection_progress" /
                candidate["genome_sha256"] / rung, job_manifest,
                label=f"{expected_cell['directory']} candidate {candidate_index + 1}/"
                      f"{len(candidates)} {rung}")
            rung_summaries[rung] = _summarize(records)
            candidate_records.extend(records)
        summary = _summarize(candidate_records)
        if not candidate_records:
            summary["score_rate"] = None
        complexity = phenotype_complexity(candidate["genome"], config)
        candidate.update({"summary": summary, "rungs": rung_summaries,
                          "complexity": complexity})
        rows.append([candidate["genome_sha256"], candidate["generation"],
                     candidate["source"], summary["games"], summary["wins"],
                     summary["draws"], summary["losses"], summary["score_rate"],
                     complexity["nodes"], complexity["connections"],
                     complexity["parameters"]])
        all_records.extend(candidate_records)

    last_rung = selection["rungs"][-1]
    selected = candidates[0] if selection["policy"] == "final" else max(candidates, key=lambda item: (
        item["summary"]["score_rate"], item["rungs"][last_rung]["score_rate"],
        -(item["generation"] if item["generation"] is not None else 10**9),
        item["genome_sha256"],
    ))
    selected_bytes = _genome_bytes(selected["genome"])
    selected_public = {key: value for key, value in selected.items() if key != "genome"}
    candidates_public = [{key: value for key, value in item.items() if key != "genome"}
                         for item in candidates]
    manifest = {
        "schema": 1,
        "research_protocol": protocol_manifest["research_protocol"],
        "protocol_manifest_sha256": _json_sha256(protocol_manifest),
        "run_manifest_sha256": _json_sha256(run_manifest),
        "cell": expected_cell["directory"], "condition": condition,
        "seed": expected_cell["seed"],
        "selection_protocol": selection,
        "evaluation_identity": identity,
        "candidates": candidates_public,
        "selected": selected_public,
    }
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["genome_sha256", "generation", "source", "games", "wins",
                     "draws", "losses", "score_rate", "active_nodes",
                     "active_connections", "active_parameters"])
    writer.writerows(rows)
    games_text = "".join(json.dumps(record, sort_keys=True) + "\n" for record in all_records)
    manifest["artifact_sha256"] = {
        "games.jsonl": hashlib.sha256(games_text.encode()).hexdigest(),
        "summary.csv": hashlib.sha256(output.getvalue().encode()).hexdigest(),
    }
    atomic_directory_dump({
        "manifest.json": json.dumps(manifest, indent=2, sort_keys=True),
        "summary.csv": output.getvalue(),
        "games.jsonl": games_text,
        "champion.pkl": selected_bytes,
    }, bundle_path)
    print(f"  selected {expected_cell['directory']}: "
          f"policy={selection['policy']}, score={selected['summary']['score_rate']}, "
          f"generation={selected['generation']}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rq", choices=sorted(CONDITIONS), default="rq1_topo")
    parser.add_argument("--run-root", default=DEFAULT_RUN_ROOT)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="validate and print the exact game budget without writing")
    args = parser.parse_args(argv)
    if args.workers is not None and args.workers <= 0:
        parser.error("workers must be positive")

    protocol = load_protocol_manifest(args.run_root, args.rq)
    validate_frozen_source(protocol)
    run_dir = os.path.join(args.run_root, args.rq)
    total = 0
    selection = protocol["champion_selection"]
    for expected in protocol["cells"]:
        cell_dir = os.path.join(run_dir, expected["directory"])
        manifest = validate_cell_manifest(cell_dir, expected)
        validate_run_complete(cell_dir, manifest)
        candidates = collect_candidates(cell_dir, manifest, selection)
        games = (len(candidates) * len(selection["opening_ids"]) * 2 * len(selection["rungs"])
                 if selection["policy"] == "playoff" else 0)
        if os.path.exists(os.path.join(cell_dir, BUNDLE_NAME)):
            validate_champion_bundle(cell_dir, expected, protocol)
            games = 0
        total += games
        print(f"{expected['directory']}: {len(candidates)} candidates, up to {games} games")
    print(f"Selection: up to {total} games at depth {selection['depth']}; policy={selection['policy']}")
    if args.dry_run:
        return
    with evaluation_lock(Path(run_dir) / "selection_progress"), \
            ProcessPoolExecutor(max_workers=args.workers) as executor:
        for expected in protocol["cells"]:
            cell_dir = os.path.join(run_dir, expected["directory"])
            _select_cell(cell_dir, expected, protocol, executor)


if __name__ == "__main__":
    main()
