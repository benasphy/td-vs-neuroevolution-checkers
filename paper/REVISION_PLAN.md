# Revision plan for the reviewer comments (`comments.md`), 2026-11-25

Each comment was checked against the code and data before planning.
Verdict: **Agree** (do it), **Partly** (do a smaller version / correct the
reviewer), **No** (explain why in the paper or skip).

## What the checks found (facts for the paper)

| Item | Finding |
|---|---|
| Games per genome | **18**, not 14 (8 peer + 4 hall of fame + 2 random + 4 material). 1,344 per generation because peer games count for two genomes. Reviewer 1 is right. |
| Anchor share | 576 of 1,344 games per generation (**43 %**) are against the random mover or material-d1. Hall of fame 29 %, peers 29 %. |
| 230,256 games | Depth-4 round robin 206,856 (191,100 champion pairs + 15,600 champion vs reference + 156 expert vs basic; the 7,800 primary games are part of it) + depth transfer 23,400 (50 x 3 depths x 156). Reviewer 1 is right; GPT's "missing 15,600" double-counts the primary games. |
| Dev vs test gap | Explained by the **ply cap**: training probes stop at 150 plies (draw), the final evaluation at 200. About 40 % of evolution's test games go past 150 plies and evolution loses many of them. Re-scoring those as draws gives 0.245 / 0.230 / 0.124 (evo linear / skip / NEAT) vs dev 0.256 / 0.244 / 0.122; TD 0.467 / 0.546 vs 0.447 / 0.542. Not champion noise. |
| Depth transfer | Evolution's gain with depth is **almost all extra draws**: evo-linear wins 57 -> 59, draws 280 -> 771, losses 1223 -> 730 (depth 2 -> 8). Wording in Results and Discussion must change. |
| H3 on logit scale | Same direction, weaker: logit estimate +0.51 (about +88 Elo), Welch t = 1.66, df 23.1, one-sided p = 0.055 (not significant). H1a/H1b stay p < 0.0001 on logits. Round-robin Elo interaction +103. Reported as a robustness check. |
| Endgame CIs | Expert 0.047 [0.039, 0.057], basic 0.063 [0.053, 0.075]. Basic's interval overlaps TD-skip (0.071 [0.068, 0.075]), so "every learned evaluator is worse than **both** hand-crafted ones" is too strong. Fix. |
| Endgame definitions | "Critical" = some legal move loses value under perfect play. "Error" = the move lowers the game-theoretic value (win -> draw/loss, draw -> loss); distance to win is not used. Positions drawn uniformly from legal 6-piece placements, random side to move. |
| 150-ply cap in training | Scored as a draw (evolution: shaped draw by material; TD: final value 0). |
| Determinism | Search is deterministic **except seeded random tie-breaking of root moves**, so within-run variation comes from openings and tie-break seeds. Reviewer's statement needs this correction. |
| Expert timeline | Written 2026-10-22, **after** the pilot networks existed (pilot TD-skip was measured against it the same day), but before the main runs, and its weights were not changed after that. The paper must say this plainly. |
| Pilot tuning effort | Evolution got several pilot variants (anchored vs pure coevolution, 100/300/500 generations, depth 2/4, NEAT deletion on/off). TD-Leaf got **one** setting (alpha 1e-3, lambda 0.7, batch 28), not tuned. Favourable to evolution; report it in a table. Pilot also showed anchored vs pure coevolution "barely matters" (100 gens, depth 2). |
| Preregistration tag | `prereg-main-v1` = commit `1c2475748c39...` (2026-10-23 09:46 +0300). It was **never pushed anywhere public** before the results, so no third party can confirm its date. |
| Gemini typography | Missing lambda, "Hla", missing operators, "9" for g: **artifacts of their PDF text extraction**; the PDF text layer is correct (checked). I will still re-read the PDF for real typos. |
| Evolution parameters | All in `configs/main/*.txt` (weight mutate rate 0.8, power 0.1, replace 0.05; bias 0.6 / 0.1 / 0.05; compatibility threshold 3.0, disjoint 1.0, weight 0.6; stagnation 20; species elitism 2; min species size 2; tanh; crossover always, as in neat-python). Goes in a table. |

## Your own decisions (from comments.md)

1. **Affiliation:** Addis Ababa University with your AAU email. Send me the exact
   department name and email. (Only if you are a student/staff member there.
   If the human games appear in the paper under an AAU affiliation, check whether
   AAU expects ethics clearance for human-participant data.)
2. **Final version only after 10 people have played.** Plan below holds the final
   PDF until then.
3. **New repository:** a new, well-named public repo (suggestion:
   `td-vs-neuroevolution-checkers`), pushed with **full history** so the
   preregistration commit SHA stays valid. The old repo gets a pointer.
4. **Cut the informal human paragraph** (Sec. 5 and the Conclusion line). If the
   protocolled study is complete when the final version is built, it goes in as
   its own section; otherwise it waits for v2.

## Actions

### A. Text and analysis fixes (no new games) — **DONE 2026-11-25**

1. 18 games per genome / 1,344 per population (Methods + Discussion).
2. Anchor share 43 %; why anchors exist (keep early fitness informative); pilot
   finding anchored ~ coevolution; Limitation: part of evolution's budget is
   spent on easy opponents.
3. "Equal games is not equal compute": table with wall time, CPU-hours, search
   nodes, network evaluations per condition (from logs).
4. TD-Leaf(lambda) subsection with the exact update used in `tdleaf.py`
   (offline, accumulating traces over the game, leaf values from player 1's
   view, mate leaves +-1, final value = result, one shared network, batch mean
   of 28 games, alpha 1e-3).
5. Hyperparameter table for both learners + pilot-tuning table.
6. Expert evaluation appendix: all terms and weights from `engine/src/expert.rs`;
   honest timeline (written after pilot networks, before main runs, never
   re-tuned).
7. Related work: Darwen 2001 (in Capacity paragraph), Schaeffer, Hlynka &
   Jussila 2001, Kotnik & Kalita 2003, Szubert/Jaśkowski/Krawiec later Othello
   work, AlphaZero, Salimans et al. 2017. Every reference verified before use.
   Soften to "no equal-budget, multi-seed comparison".
8. H3 on logit/Elo scale; depth W/D/L table + rewritten depth paragraphs;
   endgame definitions + reference CIs + corrected claim; dev/test gap
   sentence; 230,256 breakdown; tie-breaking note; why Elo +1 but score 0.537
   (Bradley-Terry pools all 52 players); why H1/H3 one-sided and H2 two-sided;
   why H2 uses evo-skip (closest parameter count).
9. Test-set wording: "reserved for final evaluation, with one documented
   smoke-test exception" + commit SHAs and dates.
10. Preregistration honesty: give the SHA, say the tag was not deposited with
    a third party before the results. Title kept as "Preregistered" (user decision 11-25); remind before submission.
11. Narrow claims (GPT 4): "our TD-Leaf configuration vs our evolution
    configurations at this budget".
12. Merge contributions 1 and 2; cut informal human paragraph; Figure 4 label;
    architecture diagram (new Figure); affiliation.

### B. Cheap new evaluations — **DONE 2026-11-25** (65k games, ~1 h on 6 cores; `experiments/robustness_eval.py`, `robustness_analysis.py`; results in `paper/ROBUSTNESS_REPORT.md`, not yet in the paper text)

1. **Champion-selection sensitivity (reviewer 1 point 3):** 10 random genomes
   from each evolution run's final population (in `checkpoint.pkl.gz`) vs the
   expert, dev ballots, depth 4. About 47,000 games.
2. **Ply-cap check:** evolution champions on dev ballots with cap 200 vs 150,
   to confirm the dev/test explanation directly.
3. **Second evaluation set (GPT 3):** new openings generated by fixed seed
   *before* looking at results (random 4–6-ply openings + sampled midgame
   positions), all 50 champions vs expert. About 16,000 games. Labelled
   exploratory robustness.
4. **Opening-level robustness (GPT 6):** two-way bootstrap over runs and
   openings + paired-by-opening differences. Analysis only.

### C. New training runs (heavy, overnight only, needs your OK) — Sat 11-28 to Thu 12-03

Ready: `zsh experiments/exploratory_runs.sh C1` (or C2, C3); Ctrl-C to pause, same command to resume. Smoke-tested 2026-11-25. Evaluate with `python3 experiments/robustness_eval.py --blocks exploratory`.

| Run set | What it answers | Cost |
|---|---|---|
| C1 evo-skip **without anchors** (anchor games replaced by peer games, same 1,344/gen), 5 seeds | Is evolution's budget "wasted" on anchors? (reviewer 1 point 2) | ~13 h |
| C2 evo-skip **with TD's 2 random opening plies**, 5 seeds | Is the gap due to training-position diversity? (GPT 4) | ~13 h |
| ~~C3 (optional) continue evo-skip s100–s104 to 2,200 gens~~ **dropped 2026-11-26** (user; ~25 h, flat curves + compute table cover GPT 12) | — | — |

All three labelled exploratory (not preregistered), evaluated on the test
ballots against the expert exactly like the main runs. About 3 nights; I run
them only at night / when you are not using the laptop.

### D. External engine (reviewer 1 point 9, GPT 5) — Mon 11-30, me, max 1 day

Found: Cake 1.22 (Martin Fierz, GPL fork in github.com/hungerburg/capers, commit 90cf176),
depth-based search, 4-piece database. Built as a shared library with the book stubbed out:
`clang -O2 -fPIC -shared -w -DSYS_UNIX -DVERSION=1.22 -DDBINI=\"<dir>/db.ini\" -I cake -o libcake.dylib cakewrap.c cake/cakepp.c cake/db.c cake/movegen.c`
(wrapper `cakewrap.c` defines `cw_move` and empty `booklookup`/`initbook`). Driver:
`experiments/external_cake.py`. **DONE 2026-11-25** (user OK): 24,336 games, all 50 champions + expert + basic vs Cake depths 1-3 on dev ballots; results in `paper/ROBUSTNESS_REPORT.md` (D). Cake depth 2 == depth 3 (odd-step deepening).

Look for an open-source English-checkers engine that builds on macOS with a
fixed-depth mode. If found: a few hundred games of TD-skip s102 and the expert
against it at fixed depth. If not: say so explicitly in Limitations.

### E. Not doing (with reason, stated in the paper where relevant)

- Ethics review board for the 18 informal games: they are cut from the paper.
- Restructuring the repository into new folders (GPT 15): moving files would
  break the paths in the frozen protocol; the README gets a map instead.
- Endgame evaluation with 40-move/repetition rules: the database does not
  support it; stated as a limitation, with win-kept / draw-kept split reported.

### F. Repository and archive — Fri 12-04 to Sat 12-05 (needs you)

1. You create the new GitHub repo; I push full history + tags, write the
   README (paper title, how to play, how to reproduce, versions of Rust,
   Python, OS, hardware).
2. You upload the release archive to Zenodo; I add the DOI.

### G. Final version — when the 10th person has played (target by 12-20)

1. Human study section (only protocolled, consented games; table from
   `experiments/human_summary.py`).
2. Rebuild, full proofread, page check, new tarball.
3. Final PDF to you; you submit to arXiv with your endorser.

## Timeline

| Dates | Me | You |
|---|---|---|
| Wed 11-25 – Fri 11-27 | A (all text/analysis fixes) | Send AAU department + email; OK for C runs; start human games |
| Thu 11-26 – Sat 11-28 | B (cheap evaluations) | Human games |
| Sat 11-28 – Thu 12-03 | C runs overnight, results into paper | Human games |
| Mon 11-30 | D (external engine, 1 day cap) | — |
| Fri 12-04 – Sat 12-05 | F (repo, README) | Create repo, Zenodo upload |
| Sun 12-06 | Paper ready except human section | — |
| When 10 players done (≤ 12-20) | G: human section, final PDF | Submit to arXiv |
