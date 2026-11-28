# Handoff: where the paper revision stands (updated 2026-11-27)

Read this first in a new Claude session ("read HANDOFF.md and continue").
Full plan: `paper/REVISION_PLAN.md`. New results: `paper/ROBUSTNESS_REPORT.md`.
Earlier history: `STATUS.md`, `PLAN.md`.

## Rules the user set
- Work on branch `best`. Commit there; **never push or publish without the user's OK**.
- **Ask before starting any heavy run** (laptop RAM problems). The user says when to start/stop.
- Paper: author "Biniam Daniel Nure, Department of Computer Science, Addis Ababa University", **no email**.
- Title keeps "Preregistered" for now. **Remind the user before submission** that the prereg tag was
  never public before the results, so "Pre-specified" is the safer word.
- Final PDF goes to the user **only after 10 people have played** the human study (deadline 2026-12-20).
- New public repo name: `td-vs-neuroevolution-checkers` (user creates it; push full history + tags).

## Done
- **A** Text fixes from reviewers (`comments.md`): commit e35cd24. Paper builds: `cd paper/arxiv && ./build.sh`.
- **B** Robustness checks (exploratory): `experiments/robustness_eval.py`, `robustness_analysis.py`.
  Champion beats population median in 29/30 runs; new 100-opening set gives the same results
  (all four hypotheses hold); ply-cap explains dev/test gap; two-way bootstrap keeps all results.
- **D** Cake 1.22 external engine (24,336 games): ranking same as main results; TD-skip is the only
  player that does better than the expert against Cake. Cake depth 2 == depth 3 (odd-step deepening).
  Build kept in `runs/cake_build/` (wrapper source also in `experiments/cake/cakewrap.c`). Its
  `DBINI` path points to the old session scratchpad: **rebuild before reusing** (commands in
  REVISION_PLAN.md section D, use `runs/cake_build` for db.ini/db4).
- **C3** dropped by the user (placeholder logs in `runs/exploratory/evo_skip_long_*`).

## In progress: C runs (resumed 2026-11-27 with user OK; C1 all 5 seeds done 2026-11-28, C2 running)
- Paper: new subsection `sec:robust` (B1, B3, B4, Cake) written, commits 6228c97/d55e6cb.
  C1/C2 paragraph is a red placeholder marked `TODO(C1/C2)` in main.tex: fill it after the eval.

- C1 evo-skip without anchors: seeds 100-103 finished; **s104 paused at generation 286/1000**.
  Test scores so far (vs expert): 0.288, 0.256, 0.311 (+ s103 not yet evaluated) vs main
  evo-skip same seeds 0.240, 0.196, 0.240. Small gain for evolution, still far below TD-skip 0.537.
- C2 evo-skip with 2 random opening plies: not started.
- **Resume (only when the user says so):**
  `cd ~/Checkers_Using_NEAT && WORKERS=12 zsh experiments/exploratory_runs.sh C1 C2 C3`
  (finished runs skipped, s104 resumes, C3 skipped). Run in background.
  Pause: `pkill -INT -f exploratory_runs.sh; pkill -INT -f phase0_learn.py`.
- After runs finish: `python3 experiments/robustness_eval.py --blocks exploratory` then
  `python3 experiments/robustness_analysis.py` (section C of the report).

## Next steps
1. Write B, D, C1, C2 results into the paper (new "Robustness checks (exploratory)" subsection),
   plus a limitation that longer evolution (C3) was not tested. Rebuild PDF, but do not send the
   final PDF until 10 players.
2. F: user creates GitHub repo; push with OK; README; Zenodo DOI.
3. G: human study section once 10 people have played (`experiments/human_summary.py`).
4. Remind about "Preregistered" wording before submission.
