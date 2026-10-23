# Preregistration: Evolution vs TD-Leaf for checkers evaluation functions

Protocol version: `main-v1` · Drafted 2026-10-22 · **Frozen 2026-10-23** (git tag `prereg-main-v1`)

Supersedes `RESEARCH_PROTOCOL.md` (v4, before the 2026-10-17 plan reset),
which is kept for history only. Freezing = this file, the code it names and
`configs/main/` committed and tagged `prereg-main-v1` (and uploaded to OSF)
**before** `experiments/main_runs.sh` is started. Any later change goes in
"Deviations" at the bottom, dated, with its reason.

## 1. Background (pilot evidence, not confirmatory)

Pilots (seeds 0-2, depth 4, 402,624 games per run; `STATUS.md` results log)
motivated every choice below and are **excluded** from the confirmatory
analysis:

- TD-Leaf beat evolution at equal game budget (late probe vs material-d2:
  TD linear 0.72, TD skip 0.78; evolution linear 0.61, skip 0.57, NEAT 0.49).
- The hidden layer helped TD-Leaf (skip > linear) but not evolution.
- Equal-depth vs the expert hand-crafted eval (dev ballots, 156 games):
  TD-Leaf 0.41-0.52, evolution linear ~0.2.
- Evolution was still improving at generation 300 (skip, NEAT); TD-Leaf
  plateaued within ~50 equivalent generations at a constant learning rate.

## 2. Research questions and hypotheses

Learned evaluators are scored by playing the **expert hand-crafted
evaluation** (`engine/src/expert.rs`, weights fixed a priori and never tuned
against learned evaluators) at equal search depth.

- **H1 (learning method).** At equal game budget and equal network, TD-Leaf
  produces stronger evaluators than evolution.
  H1a: TD-linear > EVO-linear. H1b: TD-skip > EVO-skip. One-sided.
- **H2 (topology evolution).** EVO-NEAT differs from fixed-topology
  EVO-skip (Blondie-style hidden layer). Two-sided.
- **H3 (capacity x method).** The gain from the hidden layer is larger under
  TD-Leaf than under evolution:
  (TD-skip - TD-linear) - (EVO-skip - EVO-linear) > 0. One-sided.

Secondary (estimation, no confirmatory test): strength vs search depth
(transfer from depth-4 training to deeper play), round-robin ratings,
endgame move accuracy against perfect play, learning curves and compute.

## 3. Conditions

| Condition | Learner | Network (config, sha256 prefix) | Mutable params |
|---|---|---|---|
| `evo_linear` | evolution (neat-python, structure fixed) | `configs/main/linear.txt` (2de92a78e2c2e14c): 36 -> 1 | 37 |
| `evo_skip` | evolution, structure fixed | `configs/main/skip.txt` (6c7ee3dcb6bb9535): 36 -> 8 tanh -> 1 plus direct input -> output | 341 |
| `evo_neat` | NEAT (add node 0.15, add connection 0.35, no deletion) | `configs/main/neat.txt` (ad109acaa4fa7a5f): starts 36 -> 1 | grows, uncapped |
| `td_linear` | TD-Leaf(lambda) self-play | `configs/main/linear.txt` | 37 |
| `td_skip` | TD-Leaf(lambda) self-play | `configs/main/skip.txt` | 341 |

Reference opponents (deterministic, no seeds): `expert` (main yardstick) and
the basic `benchmark_eval` ("material-dN").

Shared by all conditions: features (36 inputs: 32 squares from the mover's
view, kings 1.3, plus 4 piece counts / 12), output tanh(2.5z) clamped to
[-1, 1] x 600, alpha-beta at **training depth 4** with capture and
single-reply extensions, 40-move and threefold-repetition draws, training
games capped at 150 plies (draw).

**Budget: 1,344,000 training games per run** (= 1000 evolution generations
x 96 genomes x 14 games), identical for all conditions.

- Evolution (`experiments/phase0_learn.py`): population 96; per genome and
  generation 4 peer pairings, 2 hall-of-fame champions (max 30), anchors
  `random:1,material1:2` (opening pairs, both colours, from the 32 training
  openings); shaped fitness (win > any draw > loss, draws ranked by material);
  speciation, elitism 2, survival 0.2 as in the configs.
- TD-Leaf (`experiments/tdleaf.py`): learning rate 1e-3 (constant),
  lambda 0.7, mini-batch 28 games, 2 random opening plies from the training
  openings, PV-leaf values, init weights N(0, 0.1).

Hyperparameters of both learners come from the pilots and are frozen. TD-Leaf
received one short learning-rate check (seed 0); evolution's settings came
from Phase 0. Neither was tuned against the test set or the expert eval.

**Seeds:** 100-109 for every condition (10 runs per condition, 50 runs).
Seed = independent unit. Runs execute seed by seed (`main_runs.sh`) so an
early stop leaves balanced cells.

**Champion (no selection):** the network at the end of training.
`latest_champion.pkl.gz` = evolution's best-fitness genome of generation 999;
TD-Leaf's final weights. Training probes are monitoring only and never
choose the champion.

## 4. Data partitions

- Training openings: 32 frozen four-ply positions (`ai/openings.py`,
  `american-checkers-split-v4-fresh`), training games only.
- **Dev ballots**: 78 of the 156 ACF 3-move ballots (`ai/ballots.py`,
  `acf-3move-156-v1`, frozen SHA-256 split stratified by first move).
  Training probes only.
- **Test ballots**: the other 78. Used **once**, by the final evaluation,
  after all 50 runs finish and the evaluation/analysis code is committed.
- Endgame test set: 2000 critical 6-piece positions, seed 2026,
  set sha256 `0a70eb0a6d994074...` (`experiments/db_accuracy.py`).

## 5. Training-time monitoring (not an endpoint)

Every 5 (equivalent) generations at depth 4 on all 78 dev ballots, both
colours: random, material-d1, material-d2 and expert-d4. Probes do not
influence training or champion choice.

## 6. Primary endpoint

For each run: the final champion's **strict score vs expert at depth 4** on
the 78 test ballots x 2 colours = 156 games (win 1, draw 0.5, loss 0; games
capped at 200 plies count as draws, never adjudicated). Seeds for root
tie-breaking are fixed by the evaluation script. One number per run.

## 7. Analysis

Unit: run (n = 10 per condition). Pilot runs excluded.

- Each hypothesis: Welch t-test on per-run primary scores; H3 uses the
  contrast C = (TDs - TDl) - (EVs - EVl) with its standard error from the
  four cell variances and Welch-Satterthwaite degrees of freedom.
- Family {H1a, H1b, H2, H3}: Holm correction, alpha = 0.05.
- Report for each: mean difference, 95% CI, Hedges' g, raw and Holm p.
- Robustness (reported, not decisive): permutation tests with 100,000
  resamples (sign of the decision should agree; disagreement is reported).
- No outlier removal. A run that fails to learn is kept.

Power: pilot seed SDs of late probe scores were 0.01-0.11. With n = 10 per
cell and a two-sided 0.05 test, a difference of 0.10 has power 0.94 at
SD 0.06, 0.75 at SD 0.08 and 0.56 at SD 0.10; the pilot differences for H1
(0.11-0.21) are larger. The number of seeds was set by compute, not by results.

## 8. Secondary analyses (estimation, 95% CIs, no Holm)

1. **Depth transfer:** champion vs expert at equal depth 2, 4, 6, 8 (test
   ballots). Per-run slope of score over depth; condition means and CIs.
2. **Round robin:** all 50 champions + basic d4 + expert d4 at depth 4, test
   ballots both colours. Bradley-Terry (Elo scale, draw = half win, expert =
   0); CIs by bootstrap over openings.
3. **Endgame accuracy:** error rate on the 6-piece test set at depth 4, with
   win-kept / draw-kept breakdown; values follow pure rules (no 40-move or
   repetition draws), a stated limitation.
4. **Learning curves:** dev-ballot probe scores vs games played.
5. **Compute and size:** wall time, nodes per move, NEAT network growth.
6. NEAT vs linear (NEAT's starting topology): difference with CI.

## 9. Exploratory (clearly labelled, never confirmatory)

- Showcase agent for human play: the strongest evaluator (or the expert
  eval) + deep timed search + 6-piece endgame database; games with human
  volunteers reported descriptively.
- TD-Leaf variants that might beat the expert (learning-rate decay, deeper
  training search, larger networks), run only after the confirmatory runs.

## 10. Execution and integrity

- `zsh experiments/main_runs.sh` (pause/resume safe; Ctrl-C once stops the
  campaign; rerun resumes; finished runs are skipped).
- Engine: Rust `checkers_rs` at the frozen commit; the pruned search is
  tested to return exact minimax values (`cargo test --lib`), network values
  match Python to 1e-12. Pilots used the pre-speedup engine (same values,
  different tie-breaks) and are not mixed with main runs.
- Estimated compute: about 90 hours of laptop time
  (evolution ~1.3 h/run, TD-linear ~1.5 h, TD-skip ~3.5 h).
- A run corrupted beyond resume is restarted from scratch with the same
  seed; this is reported.
- The final evaluation and analysis scripts are written and committed while
  the main runs train, before the test ballots are touched.

## Deviations

1. **2026-10-23, accidental test-ballot games with throwaway networks.**
   While developing `experiments/main_eval.py`, a guard meant to block the
   test split checked only for modified *tracked* files; the new script was
   still untracked, so a smoke-test command played 3,360 games on the test
   ballots between six throwaway 2-generation networks from a smoke run
   (not main-run champions) and the expert/basic references. The process was
   stopped and the output deleted **unread**; no main-run champion existed
   yet and no result was looked at, so no analysis choice was informed by it.
   The guard now requires the evaluation code to be committed and unmodified
   and exactly the 50 registered runs (seeds 100-109) to be present.
