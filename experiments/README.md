# Corrected RQ1 Experiment Workflow

The active protocol is `corrected-rq1-v4`; see `RESEARCH_PROTOCOL.md`.
The completed v3 pilot is preserved, but used the faulty root tie-breaking
searcher. Do not rerun its selector or edit its provenance to match v4.

## Verified Preflight

```bash
python -B -m pytest -q -p no:cacheprovider -o addopts=''
python experiments/run_experiment.py --rq rq1_topo --dry-run
python experiments/audit_fitness.py --dry-run
```

The pilot has two primary conditions, three matched seeds, and 25 generations:

- `neat`: topology and parameters evolve from a minimal network, ceiling 305.
- `fixed_nonlinear`: fixed `36 -> 8 -> 1`, parameters evolve, exactly 305.

This is a shared game/opening/population/search-depth schedule with a common
parameter ceiling. It is not exact equal compute or equal initial capacity.
The default dry run estimates 62,160 training/probe/gate games across six cells,
zero champion-selection games, and 48 development direct-evaluation games.
The estimates assume the nominal population size and no over-budget genomes.

Before spending on training, inspect the fitness-audit budget for both configs:

```bash
python experiments/audit_fitness.py --config neat_value_config.txt --dry-run
python experiments/audit_fitness.py --config neat_fixed_nonlinear_config.txt --dry-run
```

Add `--execute --workers 4` only after accepting the printed budget. Give the
two audits different `--out` directories. Results are immutable and include
raw games and provenance. `--checkpoint PATH --population 24 --anchors 1`
audits a random eligible sample of a saved v4 population with its training HOF.
Use `--depth 4` when auditing the actual training search budget; depth 2 is a
cheaper preliminary check, not proof of depth-4 reliability.

## Execute And Resume

```bash
python experiments/run_experiment.py \
  --rq rq1_topo \
  --seeds 0 1 2 \
  --generations 25 \
  --no-probes \
  --execute
```

This command avoids optional descriptive ladder probes and their calibration.
For a probe-enabled run, replace `--no-probes` with `--min-ladder-gap 0` before
starting. Its new calibration cache is `ladder_calibration_paired_strict_v5.json`.
The old v4 calibration cache must not be reused with corrected search.

The runner is dry-run-first. Repeating the exact execute command resumes from
the newest transactional checkpoint. To run one declared cell at a time, add
for example `--only neat_s0`; keep every other argument identical. Completed
cells are validated and skipped. Use a new `--run-root` for a changed budget.
Do not edit engine/config/dependency files while a study is running.

## Development Analysis

Run only after every protocol cell has a valid completion marker:

```bash
python experiments/select_champions.py --rq rq1_topo
python experiments/aggregate.py --rq rq1_topo
python experiments/direct_eval.py --rq rq1_topo --suite validation --dry-run
python experiments/direct_eval.py --rq rq1_topo --suite validation
python experiments/learning_diagnostic.py --rq rq1_topo --dry-run
```

Outputs are immutable bundles under `runs/corrected_pilot_v4/rq1_topo/`.
Historical files under `paper/figures/` are not overwritten.

Default selection copies the final evaluated candidate without a playoff.
The optional playoff must be declared with `--selection playoff` when the
study is created. Its checkpoint schedule no longer depends on interruptions.

The learning diagnostic uses 384 games for six cells. Add `--execute` to run
it after inspecting its budget. Selection playoffs, direct evaluation, audits,
and learning diagnostics save completed games individually and resume using
the same command. Progress files contain worker timings; the displayed ETA
is based on observed throughput, not a promise. Ctrl-C may wait for already
running games to finish, but saved games do not need to be repeated.

The pilot estimates variance; three seeds are not the confirmatory sample.
Freeze the final seed count and analysis after inspecting pilot uncertainty.

```bash
python experiments/plan_confirmatory.py \
  --bundle runs/corrected_pilot_v4/rq1_topo/evaluation/direct_validation_d4 \
  --half-width 0.10
```

This prints seed-count sensitivity estimates only. It does not authorize a
new run or automatically choose your budget. Write a concrete analysis plan
covering sample-size rationale, seed list, generation/search budgets, primary
endpoint, uncertainty method, and failure/exclusion policy. The following
five-seed list is an example, not a justified sample-size recommendation:

```bash
python experiments/run_experiment.py --rq rq1_topo --study confirmatory \
  --seeds 10 11 12 13 14 --generations 25 --no-probes \
  --analysis-plan paper/confirmatory_plan.md --dry-run
```

`paper/confirmatory_plan.md` must be a real, completed plan. Confirmatory mode
freezes its text/hash and uses `runs/confirmatory_v4/` by default. After accepting
the plan and budget, use `--execute` instead of `--dry-run`. After training, run
the selector with `--run-root runs/confirmatory_v4`.

## Held-Out Evaluation

Only after confirmatory training and analysis choices are frozen:

```bash
python experiments/direct_eval.py \
  --rq rq1_topo \
  --run-root runs/confirmatory_v4 \
  --suite test \
  --unlock-held-out
```

The command rejects pilot studies, claims the held-out job before playing,
and refuses a second completed run. An interruption can resume only the same
frozen job. Do not delete the marker or reuse the test suite for tuning.
Use `--dry-run` to inspect the final budget without claiming held-out access.
The test bootstrap count comes from the frozen protocol, not a post-hoc flag.

`experiments/final_eval.py` is now only a secondary development-ladder
legacy utility; it cannot access test openings and is not needed in this
workflow. Prefer `learning_diagnostic.py` and `direct_eval.py`, which are
resumable and provenance-bearing.
