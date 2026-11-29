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
- Public repo: `td-vs-neuroevolution-checkers` (live; push with user's OK).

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

## Done 2026-11-29: C runs
- C1 no anchors: test 0.278 vs main evo-skip same seeds 0.212 (+0.066, CI 0.052-0.081, 5/5 seeds).
- C2 random opening plies: 0.233 (+0.022, CI -0.059 to +0.103). TD-skip 0.537.
- Written into paper `sec:robust`, Limitations and Discussion. Report: paper/ROBUSTNESS_REPORT.md (C).

## Next steps
1. DONE: Write B, D, C1, C2 results into the paper (new "Robustness checks (exploratory)" subsection),
   plus a limitation that longer evolution (C3) was not tested. Rebuild PDF, but do not send the
   final PDF until 10 players.
2. F: DONE 2026-11-29: pushed to github.com/benasphy/td-vs-neuroevolution-checkers (remote `public`,
   local `best` tracks public/main). History rewritten to drop personal notes; old history kept
   locally as branch `best-pre-rewrite` and tags `*-pre-rewrite`; mapping in HISTORY_REWRITE.md.
   Prereg commit is now 7576bf6. LEFT: Zenodo (user links repo on zenodo.org, then a GitHub release
   makes the DOI; data tarballs from experiments/make_release.sh uploaded by hand), then set
   \zenododoi in paper/arxiv/main.tex.
3. G: human study section once 10 people have played (`experiments/human_summary.py`).
4. Remind about "Preregistered" wording before submission.
