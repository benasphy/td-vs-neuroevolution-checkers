# Corrected RQ1 Research Protocol

> **Superseded** by `PREREGISTRATION.md` (main-v1, 2026-10-22). Kept for history only.

Protocol version: `corrected-rq1-v4`

The completed v3 pilot used a searcher that could mistake an alpha-beta bound
for an exact root tie. It remains unchanged under `runs/corrected_pilot_v3/`
as diagnostic data, not evidence for the corrected search. Do not rewrite its
manifests or resume it with v4 code. New pilot runs use `runs/corrected_pilot_v4/`;
confirmatory runs default to `runs/confirmatory_v4/`.

## Research Question

Under the same population, game schedule, opening schedule, search depth, and
maximum mutable-parameter ceiling, does topology-evolving NEAT produce stronger
held-out checkers agents than evolution of a fixed nonlinear topology?

This is not an exact equal-compute or equal-starting-capacity claim. Search
nodes, network evaluations, active-parameter operation proxies, and wall time
are reported separately. The parameter ceiling includes inactive genes.

## Conditions

- `neat`: minimal `36 -> 1` initial network; structural and parametric mutation;
  maximum 305 mutable parameters.
- `fixed_nonlinear`: fixed `36 -> 8 -> 1` topology; parametric mutation only;
  305 mutable parameters.
- `fixed`: optional lower-capacity sensitivity control, not the primary control.

The phenotype is the explicitly versioned `reachable-feed-forward-v1`
compiler. It removes genes outside an input-to-output path and preserves the
configured activation, aggregation, bias, response, and weight semantics on
the retained DAG.

## Data Partitions

`american-checkers-split-v4-fresh` contains four disjoint sets of 32 four-ply
openings: training, ladder calibration, development/validation, and held-out
test. Every v3 position and every historical two-ply position is excluded.

- Training openings: fitness and HOF games only.
- Calibration openings: fixed reference-ladder calibration only.
- Validation openings: progress diagnostics and frozen champion selection.
- Test openings: one final direct evaluation after all choices are frozen.

## Training

- Default pilot: three matched seeds, 25 generations, population 96, depth 4.
  Short development pilots may use 1-50 generations and 2-3 seeds; budget
  changes must be frozen in a separate run root before execution.
- Training uses bounded material shaping for draws; wins remain above every
  draw and every draw remains above a loss.
- Reproduction uses the configured strict or shaped fitness. The short
  within-generation reranking uses that same fitness scale and only chooses
  the candidate; it does not repair noisy population fitness for reproduction.
- HOF gates, optional development playoffs, and all reported evaluations use
  strict W/D/L. Capped evaluation games are draws, never material-adjudicated wins.
- HOF retention is treatment-neutral: preserve the fixed generation-zero
  anchor and evict the oldest admitted member first.
- The training seed is the independent experimental unit.

## Champion Selection

Default `--selection final`: select the final evaluated generation's candidate
from the checkpoint's `latest_best`, with **no additional games**. Do not use
`best_value_genome.pkl` as a substitute; that file stores the historical
training-fitness maximum. A target of 25 evaluated generations means candidate
generation 24 in checkpoint 25.

Optional `--selection playoff`: only checkpoints at the declared five-generation
multiples and the final checkpoint enter. Interruption snapshots do not add
candidates. Identical serialized genomes are deduplicated. Every candidate
faces `material-d2` and `material-d4` on the same predeclared validation subset,
both colors. Tie-breakers are total strict score, score against the last rung,
earlier generation, then genome hash. The default subset has eight openings.
Selection policy, depth, openings, and schedule cannot change after freezing.
The champion, raw games, candidate table, evaluator identity, and checksums
are saved in an immutable bundle.

## Primary Endpoint

The primary endpoint is seed-matched direct `neat` versus `fixed_nonlinear`
strict score at the frozen common depth (default 4). Every held-out opening is played with both
colors and without material adjudication. Raw W/D/L, termination reasons,
compute, per-seed paired-opening intervals, seed-level intervals, and a
crossed seed/opening bootstrap are preserved. Development direct evaluation
defaults to eight openings (48 games for three paired seeds); the final test
always uses all 32 held-out openings.

The primary interval is the exact two-sided 95% Student's-t interval over
independent training-seed score rates, conditional on the frozen opening
suite. It is unavailable for fewer than two seeds and is not clipped to [0, 1].
Normality remains an assumption, especially uncertain for small samples.
The secondary bootstrap resamples seeds and shared opening indices, keeping
both colors together and preserving common opening difficulty across seeds.
It is descriptive at small seed counts, not a replacement for replication.
The bootstrap count (10,000), endpoint, and null score (0.5) are frozen.

`plan_confirmatory.py` provides precision sensitivity estimates from pilot
development bundles only. It reports observed-SD, normal-model upper-SD, and
bounded-score SD scenarios. These are planning estimates, not guarantees.
Do not choose the final sample size solely because one small-pilot scenario
looks affordable. Confirmatory mode requires at least five seeds and a
nonempty frozen analysis-plan file; this minimum is not a power calculation.

Reference-ladder Elo is secondary and descriptive.

## Development Diagnostics

- `learning_diagnostic.py`: the lowest-ID untrained genome from checkpoint 0
  and the final-generation candidate face random and positional depth-2
  opponents on eight validation openings, both colors, at depth 4. For six
  cells this costs 384 games. Initial/final comparisons use common game seeds.
  This compares an unselected initialization with a selected trained candidate;
  it is a learning sanity check, not a causal estimate of evolution's benefit
  over an equally selected random population.
- `audit_fitness.py`: audit a seeded initial population or an unbiased sample
  of eligible genomes from a current-version checkpoint. Repeat the training
  mix and a common HOF panel across independent training-opening schedules.
  Report strict/shaped rank agreement, compared-pair counts, score ties, and
  tie-aware top-quartile overlap with its chance baseline. Shortlists alone
  do not validate reproduction fitness. Match depth and coverage to the
  intended training protocol before interpreting reliability.
- Both tools are dry-run-first, resumable, and cannot evaluate test openings.
  A reliability threshold, if provided, is a descriptive gate on all schedule
  pairs for the declared fitness mode, not a significance test.

## Execution Gates

No pilot begins until default tests, depth-8 perft, fixed-population invariance,
manifest rejection, direct-evaluator reconciliation, and interrupted/resumed
smoke checks pass. No held-out game begins until the confirmatory source,
champions, analysis, and sample size are frozen. A held-out bundle is immutable
and a second completed evaluation is refused. Pilot test access is rejected.
Held-out access is claimed before the first game; interruptions may resume
only the identical frozen job, not change champions, analysis, or settings.
The guard is per study directory. Do not bypass it by deleting markers or
creating a new directory to retest the same held-out set.

Evaluation saves each completed game atomically, validates task/record hashes,
reports progress and throughput-based ETA, and prevents concurrent writers
with an OS file lock. Running games at interruption may need replay; saved
games do not. Worker timing is stored in progress files. ETA is approximate,
particularly when architectures or opponents have different costs. File locks
currently require a POSIX platform (macOS/Linux).

Training-engine/config/environment identity remains separate from evaluation
tool identity. Evaluation tools may change without invalidating completed
training, but an existing evaluation job or champion bundle cannot silently
adopt a different evaluator. Editing engine files or dependency locks still
invalidates frozen training compatibility. The runner source is also recorded.

The analysis bundle includes per-cell training totals. Its node/evaluation/
operation columns cover fitness and candidate games, not gates and probes;
training elapsed time includes those activities. Direct-match compute is
recorded separately. Do not label partial counters as total study compute.

Historical runs and files under `paper/figures/` predate this protocol and are
not evidence for RQ1.
