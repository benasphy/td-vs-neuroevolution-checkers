"""Cheap recovery, provenance, and research-boundary regression tests."""

import copy
import gzip
import hashlib
import json
import math
import pickle
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from ai.arena import pair_tasks
from experiments import evaluation


def test_per_game_resume_and_task_order(tmp_path, monkeypatch):
    tasks = pair_tasks(("random",), ("random",), 4, 13, max_plies=4)
    real_dump = evaluation.atomic_json_dump

    def interrupt_after_save(value, path):
        real_dump(value, path)
        if "record" in value:
            raise InterruptedError("power interruption after durable game write")

    monkeypatch.setattr(evaluation, "atomic_json_dump", interrupt_after_save)
    with ThreadPoolExecutor(max_workers=1) as executor:
        with pytest.raises(InterruptedError):
            evaluation.run_resumable(tasks, executor, tmp_path, {"version": 1})
    saved = [p for p in tmp_path.glob("*.json") if p.name != "manifest.json"]
    assert len(saved) == 1
    saved_bytes = saved[0].read_bytes()
    saved_id = saved[0].stem
    played = []
    real_play = evaluation.play_task

    def track(task):
        task_id = hashlib.sha256(pickle.dumps(task, protocol=4)).hexdigest()
        assert task_id != saved_id
        played.append(task_id)
        return real_play(task)

    monkeypatch.setattr(evaluation, "atomic_json_dump", real_dump)
    monkeypatch.setattr(evaluation, "play_task", track)
    with ThreadPoolExecutor(max_workers=2) as executor:
        records = evaluation.run_resumable(tasks, executor, tmp_path, {"version": 1})
    assert len(played) == 3
    assert saved[0].read_bytes() == saved_bytes
    assert records == [real_play(task) for task in tasks]
    with ThreadPoolExecutor(max_workers=1) as executor:
        assert evaluation.run_resumable(tasks, executor, tmp_path, {"version": 1}) == records
    assert len(played) == 3
    with ThreadPoolExecutor(max_workers=1) as executor:
        with pytest.raises(ValueError, match="manifest changed"):
            evaluation.run_resumable(tasks[::-1], executor, tmp_path, {"version": 1})
        with pytest.raises(ValueError, match="manifest changed"):
            evaluation.run_resumable(tasks, executor, tmp_path, {"version": 2})
    corrupt = json.loads(saved_bytes)
    corrupt["record"]["winner"] = 9
    saved[0].write_text(json.dumps(corrupt))
    with ThreadPoolExecutor(max_workers=1) as executor:
        with pytest.raises(ValueError, match="Corrupt evaluation game"):
            evaluation.run_resumable(tasks, executor, tmp_path, {"version": 1})


def test_evaluation_lock_and_duplicate_tasks(tmp_path):
    with evaluation.evaluation_lock(tmp_path):
        with pytest.raises(RuntimeError, match="already running"):
            with evaluation.evaluation_lock(tmp_path):
                pass
    task = pair_tasks(("random",), ("random",), 2, 1)[0]
    with pytest.raises(ValueError, match="Duplicate"):
        evaluation.run_resumable([task, task], None, tmp_path / "duplicate", {})
    assert not (tmp_path / "duplicate").exists()


def test_scheduled_candidates_ignore_interruptions(tmp_path):
    from experiments.select_champions import collect_candidates

    manifest = {"parameters": {"target_generations": 10}}
    for generation in (5, 7, 10):
        with gzip.open(tmp_path / f"neat-checkpoint-{generation}", "wb") as file:
            pickle.dump({"manifest": manifest, "generation": generation,
                         "training_state": {"state": {"latest_best": SimpleNamespace(
                             nodes={}, generation_tag=generation)}}}, file)
    candidates = collect_candidates(str(tmp_path), manifest, {
        "policy": "playoff", "checkpoint_generations": [5, 10]})
    assert [c["generation"] for c in candidates] == [4, 9]
    final = collect_candidates(str(tmp_path), manifest, {
        "policy": "final", "checkpoint_generations": [10]})
    assert final[0]["genome"].generation_tag == 10
    with pytest.raises(ValueError, match="Final selection"):
        collect_candidates(str(tmp_path), manifest, {
            "policy": "final", "checkpoint_generations": [5, 10]})


@pytest.mark.parametrize("n,critical", [(3, 4.3026527297), (11, 2.2281388520),
                                        (21, 2.0859634473), (101, 1.9839715184)])
def test_exact_student_t_for_all_sample_sizes(n, critical):
    from statistics import stdev
    from experiments.analysis_stats import student_t_half_width, student_t_interval
    from experiments.aggregate import student_t_ci95
    from experiments.final_eval import student_t_ci95 as ladder_ci

    values = list(range(n))
    half = critical * stdev(values) / math.sqrt(n)
    assert student_t_half_width(values) == pytest.approx(half)
    assert student_t_ci95(values) == pytest.approx(half)
    assert ladder_ci(values) == pytest.approx(half)
    assert student_t_interval(values) == pytest.approx([(n - 1) / 2 - half, (n - 1) / 2 + half])


def test_pair_blocks_require_both_colors():
    from experiments.direct_eval import _opening_blocks, _summarize
    record = {"p1_strict": 1.0, "winner": 1,
              "meta": {"a_is_p1": True, "opening_id": "a"}}
    with pytest.raises(RuntimeError, match="color-swapped"):
        _opening_blocks([record, record])
    with pytest.raises(RuntimeError, match="disagree"):
        _summarize([record | {"winner": 2}])


@pytest.fixture
def tiny_study(tmp_path):
    from ai.persist import atomic_json_dump
    from ai.train_path_a import run_training
    from experiments.run_experiment import build_protocol_manifest, selected_conditions

    conditions = copy.deepcopy(selected_conditions("rq1_topo"))
    for condition in conditions.values():
        condition["depth"] = 1
    args = SimpleNamespace(
        generations=1, seeds=[0], peer_rounds=1, probe_every=1, probe_games=2,
        fitness_mode="shaped", fitness_openings=1, candidate_top_k=1,
        candidate_openings=1, min_rank_reliability=None, min_ladder_gap=None,
        evaluation_depth=1, enable_probes=False, rq="rq1_topo", development_openings=1)
    protocol = build_protocol_manifest(args, conditions, {"pop_size": 4, "max_plies": 6})
    run_dir = tmp_path / "rq1_topo"
    run_dir.mkdir()
    atomic_json_dump(protocol, str(run_dir / "protocol_manifest.json"))
    for cell in protocol["cells"]:
        run_training(config_path=conditions[cell["condition"]]["config"], generations=1,
                     depth=1, workers=1, seed=0, out_dir=str(run_dir / cell["directory"]),
                     pop_size=4, max_plies=6, peer_rounds=1, probe_every=1, probe_games=2,
                     fitness_mode="shaped", candidate_top_k=1, candidate_openings=1,
                     parameter_budget=305, enable_probes=False)
    return tmp_path, protocol


def test_no_game_selection_diagnostic_and_direct_smoke(tiny_study, monkeypatch):
    from experiments import direct_eval, learning_diagnostic, select_champions
    root, protocol = tiny_study
    args = ["--run-root", str(root), "--workers", "1"]
    run_dir = root / "rq1_topo"
    select_champions.main(args + ["--dry-run"])
    assert not (run_dir / "selection_progress").exists()
    with monkeypatch.context() as context:
        context.setattr(select_champions, "run_resumable", lambda *a, **k: pytest.fail("final selection played games"))
        select_champions.main(args)
        select_champions.main(args)
    for cell in protocol["cells"]:
        _, selected = select_champions.validate_champion_bundle(
            str(run_dir / cell["directory"]), cell, protocol)
        assert selected["selected"]["summary"]["games"] == 0
    direct_eval.main(args + ["--dry-run"])
    learning_diagnostic.main(args + ["--depth", "1", "--openings", "1"])
    assert not (run_dir / "evaluation").exists()
    direct_eval.main(args + ["--bootstrap-samples", "20"])
    summary = json.loads((run_dir / "evaluation/direct_validation_d1/summary.json").read_text())
    assert summary["aggregate"]["games"] == 2
    assert summary["aggregate"]["seed_level_t_ci95"] is None
    learning_diagnostic.main(args + ["--depth", "1", "--openings", "1", "--execute"])
    assert (run_dir / "evaluation/learning_diagnostic/summary.json").exists()
    with pytest.raises(SystemExit):
        direct_eval.main(args + ["--suite", "test", "--unlock-held-out"])
    assert not (run_dir / "held_out_evaluation.json").exists()
    from experiments.aggregate import main as aggregate
    aggregate(["--rq", "rq1_topo", "--run-root", str(root)])
    assert (run_dir / "analysis/training_cells.csv").exists()
    assert not (run_dir / "analysis/rq1_topo_elo.png").exists()


def test_held_out_claim_precedes_play_and_identical_job_can_resume(tiny_study, monkeypatch):
    from experiments import direct_eval, select_champions
    from ai.openings import get_validation_openings
    root, protocol = tiny_study
    plan = "Synthetic test only; no actual held-out openings."
    protocol["study"] = "confirmatory"
    protocol["analysis_plan"] = {"text": plan, "sha256": hashlib.sha256(plan.encode()).hexdigest()}
    protocol["statistics"]["bootstrap_samples"] = 20
    protocol["openings"]["test"]["ids"] = [get_validation_openings(1)[0].id]
    (root / "rq1_topo/protocol_manifest.json").write_text(json.dumps(protocol))
    monkeypatch.setattr(direct_eval, "get_test_openings", lambda: get_validation_openings(1))
    args = ["--run-root", str(root), "--workers", "1"]
    select_champions.main(args)
    marker = root / "rq1_topo/held_out_evaluation.json"
    real_evaluate = direct_eval._evaluate

    def interrupted(*args):
        assert json.loads(marker.read_text())["status"] == "running"
        raise InterruptedError

    monkeypatch.setattr(direct_eval, "_evaluate", interrupted)
    with pytest.raises(InterruptedError):
        direct_eval.main(args + ["--suite", "test", "--unlock-held-out"])
    with pytest.raises(SystemExit):
        direct_eval.main(args + ["--suite", "test", "--unlock-held-out", "--bootstrap-samples", "21"])
    monkeypatch.setattr(direct_eval, "_evaluate", real_evaluate)
    direct_eval.main(args + ["--suite", "test", "--unlock-held-out"])
    assert json.loads(marker.read_text())["status"] == "complete"
    with pytest.raises(SystemExit):
        direct_eval.main(args + ["--suite", "test", "--unlock-held-out"])


def test_audit_ties_do_not_fake_perfect_repeatability():
    from experiments.audit_fitness import _top_overlap
    tied = {gid: 0.5 for gid in range(8)}
    assert _top_overlap(tied, tied, 2) == pytest.approx(0.25)
    ranked = {gid: gid for gid in range(8)}
    assert _top_overlap(ranked, ranked, 2) == 1.0


def test_fitness_audit_dry_run_and_small_execute(tmp_path):
    from experiments.audit_fitness import main
    output = tmp_path / "audit"
    args = ["--population", "4", "--schedules", "2", "--anchors", "1",
            "--depth", "1", "--max-plies", "6", "--peer-rounds", "1",
            "--anchor-openings", "1", "--workers", "1", "--out", str(output)]
    main(args)
    assert not output.exists()
    main(args + ["--execute"])
    result = json.loads((output / "summary.json").read_text())
    assert set(result["protocols"]) == {"training_mix", "common_panel"}
    for modes in result["protocols"].values():
        assert len(modes["strict"]["schedules"]) == 2
    with pytest.raises(FileExistsError):
        main(args + ["--execute"])


def test_confirmatory_cli_requires_sample_size_and_plan(tmp_path, capsys):
    from experiments.run_experiment import main
    root = tmp_path / "study"
    args = ["--rq", "rq1_topo", "--study", "confirmatory", "--run-root", str(root),
            "--generations", "25", "--dry-run"]
    with pytest.raises(SystemExit):
        main(args)
    seeds = ["--seeds", "10", "11", "12", "13", "14"]
    with pytest.raises(SystemExit):
        main(args + seeds)
    plan = tmp_path / "plan.md"
    plan.write_text("Freeze seed-level strict score; target precision and budget justified by pilot.")
    main(args + seeds + ["--analysis-plan", str(plan)])
    assert "Corrected confirmatory" in capsys.readouterr().out
    assert not root.exists()
    with pytest.raises(SystemExit):
        main(args + seeds + ["--analysis-plan", str(plan), "--min-rank-reliability", "nan"])


def test_crossed_bootstrap_preserves_shared_opening_variation():
    from experiments.direct_eval import _crossed_bootstrap
    # Replicating identical seed rows must not wash out shared opening difficulty.
    first = _crossed_bootstrap([[0.0, 1.0]], 1000, 7)
    repeated = _crossed_bootstrap([[0.0, 1.0]] * 20, 1000, 7)
    assert first == repeated == [0.0, 1.0]
    with pytest.raises(ValueError, match="aligned"):
        _crossed_bootstrap([[0.0], [0.0, 1.0]], 10, 7)


def test_precision_planner_uses_only_pilot_validation(tmp_path, capsys):
    from experiments.plan_confirmatory import main, precision_seed_count
    assert precision_seed_count(0.1, 0.1, 100) == 7
    assert precision_seed_count(0.5, 0.01, 10) is None
    assert precision_seed_count(0.0, 0.1, 100) == 5
    summary = json.dumps({"per_seed": [{"training_seed": i, "score_rate": rate}
                                     for i, rate in enumerate([0.4, 0.5, 0.6])]})
    manifest = {"suite": "validation", "study": "pilot", "artifact_sha256": {
        "summary.json": hashlib.sha256(summary.encode()).hexdigest()}}
    (tmp_path / "summary.json").write_text(summary)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    main(["--bundle", str(tmp_path), "--half-width", "0.1"])
    assert "Observed SD: 7 pairs" in capsys.readouterr().out
    manifest["suite"] = "test"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit):
        main(["--bundle", str(tmp_path), "--half-width", "0.1"])


def test_final_checkpoint_recovers_missing_completion(tiny_study):
    from ai.train_path_a import run_training
    from experiments.run_experiment import validate_run_complete, CONDITIONS
    root, protocol = tiny_study
    cell = protocol["cells"][0]
    directory = root / "rq1_topo" / cell["directory"]
    complete = json.loads((directory / "run_complete.json").read_text())
    winner = (directory / "best_value_genome.pkl").read_bytes()
    (directory / "run_complete.json").unlink()
    (directory / "best_value_genome.pkl").write_bytes(b"interrupted stale file")
    run_training(config_path=CONDITIONS["rq1_topo"][cell["condition"]]["config"], generations=1,
                 depth=1, workers=1, seed=0, out_dir=str(directory),
                 resume=str(directory / "neat-checkpoint-1"), pop_size=4, max_plies=6,
                 peer_rounds=1, probe_every=1, probe_games=2, fitness_mode="shaped",
                 candidate_top_k=1, candidate_openings=1, parameter_budget=305, enable_probes=False)
    assert (directory / "best_value_genome.pkl").read_bytes() == winner
    assert validate_run_complete(str(directory), cell["run_manifest"]) == complete


def test_checkpoint_schedule_survives_training_pause(tmp_path):
    from ai.train_path_a import run_training
    from experiments.select_champions import collect_candidates

    common = dict(config_path="neat_value_config.txt", generations=6, depth=1, workers=1,
                  seed=83, pop_size=4, max_plies=6, peer_rounds=1, probe_every=1,
                  probe_games=2, fitness_mode="shaped", candidate_top_k=1,
                  candidate_openings=1, parameter_budget=305, enable_probes=False)
    whole, split = tmp_path / "whole", tmp_path / "split"
    run_training(out_dir=str(whole), **common)
    run_training(out_dir=str(split), invocation_generation_limit=2, **common)
    run_training(out_dir=str(split), resume=str(split / "neat-checkpoint-2"), **common)
    selection = {"policy": "playoff", "checkpoint_generations": [5, 6]}
    manifests = [json.loads((directory / "run_manifest.json").read_text())
                 for directory in (whole, split)]
    candidates = [collect_candidates(str(directory), manifest, selection)
                  for directory, manifest in zip((whole, split), manifests)]
    assert [(c["generation"], c["genome_sha256"]) for c in candidates[0]] == [
        (c["generation"], c["genome_sha256"]) for c in candidates[1]]
    assert (split / "neat-checkpoint-5").exists()
    assert not (split / "neat-checkpoint-7").exists()


def test_audit_reads_frozen_checkpoint_without_modifying_it(tiny_study):
    from experiments.audit_fitness import main
    from experiments.run_experiment import CONDITIONS
    root, protocol = tiny_study
    cell = protocol["cells"][0]
    directory = root / "rq1_topo" / cell["directory"]
    checkpoint = directory / "neat-checkpoint-1"
    before = checkpoint.read_bytes()
    main(["--checkpoint", str(checkpoint), "--config", CONDITIONS["rq1_topo"][cell["condition"]]["config"],
          "--population", "4", "--anchors", "1", "--schedules", "2", "--depth", "1",
          "--max-plies", "6", "--peer-rounds", "1", "--anchor-openings", "1",
          "--out", str(root / "checkpoint_audit"), "--workers", "1", "--execute"])
    assert checkpoint.read_bytes() == before
    job = json.loads((root / "checkpoint_audit/manifest.json").read_text())
    assert job["checkpoint_sha256"] == hashlib.sha256(before).hexdigest()
    assert job["generation"] == 1
