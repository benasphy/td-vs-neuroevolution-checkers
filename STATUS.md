# Project Status (single source of truth)

Last updated: 2026-10-23. AI assistants: read this file, not `archive/`.

## Goal

A strong evolved checkers agent (Blondie24 class; hard for humans to beat)
and a robust paper. Timeline 2-3 months (target ~mid-January 2027).
Laptop-only compute (8-core i9, 16 GB RAM, ~25 GB free disk). Every long job
must be pause/resume safe (frequent power outages).

## Why the plan was reset (2026-10-17)

The v3/v4 pipeline was well engineered, but the agents never learned:
- v3 pilot champions (25 generations, depth-4 search) lost outright to a
  uniformly random mover in ~40% of games; ladder Elo stayed near random.
- A hand-set 4-weight material network beats the random mover 8/8.
- Causes: tanh saturation at init (63-80% of positions |v|>0.95 with
  weight stdev 0.5), ~6 noisy coevolution games per genome (rank agreement
  0.27-0.44 across repeated schedules), and too few generations because pure
  Python costs 2-4 s per depth-4 game.

The v4 protocol (`RESEARCH_PROTOCOL.md`, `experiments/run_experiment.py` and
friends) is now historical. Its held-out guard, direct evaluation and fitness
audit ideas will be reused later.

## Paper framing

"Revisiting Blondie24": rigorous evaluation of evolved checkers evaluators.
- RQ1 evolved evaluation vs hand-crafted at equal fixed search depth.
- RQ2 NEAT (topology evolution) vs fixed Blondie-style network.
- RQ3 strength vs search depth; transfer from shallow training to deep play.
- RQ4 absolute strength: move accuracy against endgame databases, standard
  3-move ballot openings, games against human volunteers.
Baselines: hand-crafted evals (basic `benchmark_eval` = "material-dN" rungs,
and the stronger `expert` eval in `engine/src/expert.rs`, weights fixed a
priori, never tuned against learned evals), Blondie-style fixed net, TD-Leaf.
Research agent = fixed depth, no book, no DB. Showcase agent = same network
plus deep search, time control and endgame DB (for human play).

## Plan

| Phase | Weeks | Content | Status |
|---|---|---|---|
| 0 | 1 | Prove learning in Python (saturation fix, anchored fitness, depth 2) | **gate passed**; comparison runs finishing |
| 1 | 2-4 | Rust + PyO3 engine (movegen, search, network inference), differential tests vs Python | **core done** (2026-10-17); TD-Leaf baseline **done** (2026-10-21); search speedups **done** (2026-10-22) |
| 2 | 4-5 | Endgame DB (<=6 pieces), DB move-accuracy tool, 3-move ballot suite | ballot suite **done** (2026-10-20); endgame DB + accuracy tool **done** (2026-10-21) |
| 3 | 5-6 | Pilot at scale, fitness audit, preregister (OSF) | |
| 4 | 7-9 | Main runs: NEAT / fixed / TD-Leaf x ~10 seeds x 1000+ generations | |
| 5 | 9-10 | Evaluation: fixed-depth matches, depth sweep, DB accuracy, human games | |
| 6 | 10-12 | Write paper, release artifacts (Zenodo DOI) | |

## Phase 0 (current)

Gate: within 100 generations a champion scores >= 0.9 vs random and >= 0.3
vs material-d1, probed at depth 4 on validation openings.

```bash
zsh experiments/phase0_runs.sh     # run or resume all four runs
tail -f runs/phase0/*.log          # progress; results in runs/phase0/*/probes.csv
```

Runs: {neat, fixed_nonlinear} x {anchored = peer + champions + random +
material-d1 games, coevo = peer + champions only}, seed 0, 100 generations,
pop 96, training depth 2, configs in `configs/phase0_*.txt` (init stdev 0.1).
Stop with Ctrl-C or lose power at any time; rerun the same command to resume.

## Rust engine (`engine/`, module `checkers_rs`)

Build/reinstall and verify: `zsh engine/build.sh` (runs `tests/test_rust_engine.py`).
Use from Python via `ai/rust_backend.py` (`play_task_rust` is a drop-in for
`ai.arena.play_task`); trainer flag `--engine rust`.
Verified against Python: perft 1-10, move lists/hashes/apply/features on
>3000 random positions, network values equal to 1e-12 (Rust uses a 4-lane
dot product, Python a compensated sum), search values at depth 1-3 equal to
1e-9, Rust games replay legally under Python rules. Rust unit tests
(`cargo test --lib`, see below) check the pruned search returns exactly the
plain-minimax value at depth 1-5 and that best_move is a minimax maximizer.

Search (2026-10-22 speedups): fixed-size TT array with full-key check and
O(1) per-move invalidation, id-hashed repetition map, reused move buffers,
killer + history ordering of quiet moves, PVS. Network eval 1.3 us -> 0.36 us.
Network agent: depth 4 0.5 ms/move, depth 6 5 ms, depth 8 55 ms, depth 10
0.65 s (`experiments/search_bench.py`). Training throughput ~4x the pilot
(evolution ~2 s/gen, TD-Leaf ~7 s/equiv gen at depth 4). **Pilot runs used
the pre-speedup engine**: same values, but tie-breaks between equal moves
and last-bit network rounding differ, so they do not replay bit-identically.

```bash
cd engine && RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup" \
  CARGO_TARGET_DIR=target/bench cargo test --release --lib   # Rust unit tests
```

## Endgame database (`engine/src/egdb.rs`, data in `egdb/`, not in git)

Perfect-play win/loss/draw for every position with <= 6 pieces, pure rules
(no 40-move / repetition draws). Build or resume:
`caffeinate -i python3 experiments/build_egdb.py --max-pieces 6` (Ctrl-C safe;
finished compositions are skipped). 5 pieces: 30 s; 6 pieces: see log below.
Verified: every <=3-piece position equals an independent Python solver;
retrograde == forward-iteration solver byte-for-byte (<=4 pieces); stored
counts + one-sided positions equal Chinook's published counts (2-5 pieces);
random child-consistency checks. Tests: `tests/test_egdb.py`.
Probe from Python: `checkers_rs.Egdb("egdb", 6).value(pos_tuple)` -> +1/0/-1.
Move accuracy: `python3 experiments/db_accuracy.py --agent random --agent material:4
--agent run:<run dir> --pieces 6` (critical positions only, fixed seed, Wilson CI).

## TD-Leaf baseline (`experiments/tdleaf.py`)

TD-Leaf(lambda) self-play (alpha 1e-3, lambda 0.7, batch 28, untuned) on the
same fixed linear / skip networks, written into real genomes so all
evaluation tools apply. Budget = one evolution run (402,624 games); progress
in evolution-equivalent generations, probes identical to `phase0_learn.py`.
Rust: `Searcher::best_move_leaf` (PV leaf, no TT) + `Agent.tdleaf_game`.
Tests: `tests/test_tdleaf.py` (numpy net == Rust net, gradient check, leaf
value == search value, exact resume). Runs: `zsh experiments/tdleaf_runs.sh`;
summary `python3 experiments/phase0_summary.py runs/tdleaf/d4 --window 10`.

## Results log

- 2026-10-17: Phase 0 launched. Timing: ~20 s/generation at depth 2 with 14
  workers. Resume after `kill -9` verified on the real run.
- 2026-10-17: `neat_anchored` (100 gens) learned partially but missed the gate:
  depth-4 probe ~0.6 vs random, ~0.15 vs material-d1. Cause: neat-python's
  deletion mutations (conn_delete_prob 0.10) disconnected 17 of 32 square
  inputs; surviving square weights were all positive (mean 0.96), and value
  correlated 0.56 with material. Fix: `configs/phase0b_neat.txt`, add-only like
  original NEAT. Requeued as `neat_addonly_*`; `fixed_anchored` paused at gen 9.
  Saturation also drifts back to ~0.7 as weights grow; watch it.
- 2026-10-17: **Phase 0 gate PASSED** by `neat_addonly_anchored` (first at gen 35;
  12 of the 14 probes from gen 35 on). Depth-4 probe (16 games each): random up to 16-0-0;
  material-d1 up to 5-7-4 (score 0.53), typically ~0.45 from gen 55 on;
  material-d2 still mostly lost (~0.2). Learning plateaus after ~gen 55 at
  depth-2 Python training, so Phase 1 (fast engine) is next. Saturation
  rose to 0.85 by gen 99 (candidate fix later: input/output scaling).
  Remaining phase-0 runs (fixed_anchored, *_coevo) continue for comparison.
- 2026-10-17: Python `fixed_anchored` paused at gen 69: NOT learning
  (probe vs random 0.19-0.44). Python queue paused; comparison moved to Rust:
  `zsh experiments/phase0_rust_runs.sh` (2x2 x 3 seeds, ~1 s/generation),
  summary via `python experiments/phase0_summary.py runs/phase0_rust/d2_g100`.
- 2026-10-17: **Rust 3-seed pilot** (`runs/phase0_rust/d2_g100`, 100 gens, depth-2
  training, probe = depth 4, late = mean of last 5 probes):

  | condition | vs random | vs mat-d1 | vs mat-d2 | gate seeds |
  |---|---|---|---|---|
  | fixed-linear 36->1 (37 params) | 0.97 | 0.52 | 0.35 | 3/3 |
  | fixed-skip 36->8->1 + direct (341) | 0.95 | 0.45 | 0.28 | 3/3 |
  | NEAT add-only (anchored) | 0.87 | 0.35 | 0.18 | 3/3 |
  | NEAT add-only (coevo) | 0.85 | 0.32 | 0.18 | 3/3 |
  | fixed 36->8->1, no direct path | 0.44-0.48 | 0.07-0.09 | 0.04 | 0/6 |

  Fitness source (anchored vs coevo) barely matters. NEAT's apparent win over
  the fixed MLP was entirely the missing input->output path; at this short
  horizon the linear evaluator is best and topology growth hurts. RQ2 now
  needs long horizons (does nonlinearity / NEAT overtake linear?) and the
  linear + skip controls must stay in the paper. Next: 500-gen pilot,
  `CONDS="neat_anchored linear_anchored skip_anchored" GENS=500 zsh experiments/phase0_rust_runs.sh`.
- 2026-10-17: **500-gen pilot** (`runs/phase0_rust/d2_g500`, last-10-probe means):
  linear 1.00 / 0.73 / 0.57 (random / mat-d1 / mat-d2); skip 0.99 / 0.72 / 0.48;
  NEAT 0.95 / 0.44 / 0.28. All plateau by gen ~200; NEAT stalls after ~100
  and bloats to 166-291 params. Agents now beat material-d2.
- 2026-10-18: Saturation is NOT the ceiling: replaying the 9 champions with a
  scaled-identity output (monotone, removes exact tanh ties) left scores
  unchanged (linear 0.74 -> 0.71 vs d1; NEAT 0.49 -> 0.50).
- 2026-10-18: Running depth-4 TRAINING pilot (linear, skip, NEAT x 3 seeds x
  300 gens), ~7-15 s/generation, ~9 h total. Resume with
  `CONDS="linear_anchored skip_anchored neat_anchored" GENS=300 DEPTH=4 zsh experiments/phase0_rust_runs.sh`;
  summary: `python experiments/phase0_summary.py runs/phase0_rust/d4_g300 --window 10`.
- 2026-10-20: Depth-4 pilot resumed (NEAT s1 from gen 209; then seed 2, ~6 h).
- 2026-10-20: **ACF 3-move ballot suite** in `ai/ballots.py` (156 ballots from
  Pask, *Logical Checkers Book 5*, Appendix 6). All legal and distinct under our
  rules; our engine reproduces Pask's count of 302 three-ply sequences
  (`tests/test_ballots.py`). Frozen split by first move + SHA-256:
  `get_ballot_openings("dev")` (78, probes/selection) and `("test")` (78,
  held out). Records carry `opening_suite = acf-3move-156-v1`. Not yet used
  by the trainer; switch probes to `dev` ballots for the main runs.
- 2026-10-20: **Depth-4 training pilot done** (`runs/phase0_rust/d4_g300`, 3 seeds,
  300 gens, last-10-probe means +- SD across seeds; random / mat-d1 / mat-d2):
  linear 1.00 / 0.79+-0.00 / 0.61+-0.06; skip 1.00 / 0.77+-0.01 / 0.57+-0.01;
  NEAT 0.99 / 0.66+-0.11 / 0.49+-0.10. vs depth-2 x 500 gens: linear +0.06/+0.04,
  skip +0.05/+0.09, NEAT +0.22/+0.21 (largest gain, most seed variance).
  Decision: main runs train at depth 4. Linear still best; NEAT gap narrowed.
- 2026-10-21: **Endgame DB built** (<= 6 pieces) and move-accuracy tool added.
  First look (500 critical 5-piece positions, depth 4): error rate random 0.37,
  material-d1 0.064, material-d4 0.024, linear champion s0 0.060, NEAT
  champion s0 0.066. Evolved evaluators are clearly weaker than hand-crafted
  in endgames at equal depth (one seed each; not yet a result).
- 2026-10-21: 6-piece DB built in 11 min (648 MB; count == Chinook 2,503,611,964;
  200k random consistency checks clean). **DB accuracy of depth-4 pilot
  champions** (2000 critical 6-piece positions, set sha256 0a70eb0a..., all at
  depth 4; `runs/db_accuracy/d4_g300_6p.json`): error rate random 0.41,
  material-d1 0.11, material-d2 0.08, material-d4 0.06; linear 0.09/0.10/0.12,
  skip 0.18/0.11/0.11, NEAT 0.11/0.16/0.14 (seeds 0/1/2). Evolved evaluators
  beat material-d2 in full games yet play endgames only about as well as
  material-d1: their strength is middlegame, endgame knowledge is weak.
- 2026-10-21: **TD-Leaf works and learns fast.** Tuning run (linear, seed 0,
  13,440 games = 10 equivalent gens, `runs/tdleaf/tune/`): probe at gen 5 went
  random 16-0-0, material-d1 16-0-0, material-d2 12-4-0 (evolution: 0.79 / 0.61
  after 300 gens). 6-piece DB error 0.054 (material-d4 0.063, evolved linear
  0.093). Full pilot launched: TD-Leaf {linear, skip} x 3 seeds x 402,624 games
  (~2 h per run, ~12 h total) into `runs/tdleaf/d4`.
- 2026-10-22: **TD-Leaf pilot done** (`runs/tdleaf/d4`, 3 seeds each, equal
  budget 402,624 games). Late-10 probe means (random / mat-d1 / mat-d2):
  TD-Leaf linear 1.00 / 0.86+-0.01 / 0.72+-0.01; TD-Leaf skip
  1.00 / 0.93+-0.01 / 0.78+-0.01; vs evolution linear 0.79 / 0.61, skip
  0.77 / 0.57, NEAT 0.66 / 0.49. Gate passed by gen <= 5 in all 6 runs.
  6-piece DB error (same 2000-position set, sha 0a70eb0a6d994074,
  `runs/db_accuracy/tdleaf_d4_6p.json`): TD-Leaf linear 0.073/0.078/0.079,
  skip 0.074/0.072/0.071 vs evolution 0.09-0.18, material-d4 0.063.
  Findings: TD-Leaf > evolution at equal budget; hidden layer helps TD-Leaf
  but not evolution; TD-Leaf seeds far more consistent. Wall time varied a lot
  (skip 4.4-12.7 h) because the laptop slept/throttled.
- 2026-10-22: **Search speedups** (see Rust engine section): ~2.5x faster
  network search at depth 6-8, ~4x training throughput; main-run compute
  estimate drops from ~350 h to ~80 h. Added `--probe-suite ballots-dev`
  (phase0_learn + tdleaf): probes on all 78 dev ballots x 2 colours = 156
  games per rung, ~2 s per probe. Default stays `validation` (pilot).
- 2026-10-22: **Expert hand-crafted baseline** (`engine/src/expert.rs`; agent
  spec `("expert", d)`, `Agent.expert(d)`, `db_accuracy --agent expert:d`):
  material (king 135), trade-down when ahead, advancement, back rank + bridge,
  centre, king centralisation/edge, mobility, runaway men, endgame hunt /
  double-corner terms. Colour-symmetric (tested). Dev ballots, equal depth,
  156 games: expert vs basic eval 0.795 / 0.788 / 0.769 at d4/d6/d8;
  TD-Leaf skip s0-s2 vs expert d4 0.52/0.42/0.45, d6 0.41/0.45/0.41;
  TD-Leaf linear s0 0.41/0.42; evolution linear s0 0.19/0.23. 6-piece DB
  error at d4: expert 0.047 (best so far; basic 0.063).
- 2026-10-22: **Preregistration drafted** (`PREREGISTRATION.md`, main-v1, not
  yet frozen): 5 conditions (evo linear/skip/NEAT, TD linear/skip) x seeds
  100-109 x 1,344,000 games, depth 4; primary endpoint = final champion vs
  expert d4 on the 78 test ballots; H1 TD > evo, H2 NEAT vs skip, H3
  capacity x method; Holm over 4. Frozen configs in `configs/main/`; launcher
  `experiments/main_runs.sh` (smoke-tested: all 5 conditions, skip-done,
  single Ctrl-C stops, resume). Training probes gained `--probe-expert`.
- 2026-10-23: Fixed a flaky TD-Leaf replay test: training was deterministic,
  but the logged weight_norm used Accelerate's BLAS nrm2, whose last bit
  depends on array alignment; now an exactly rounded fsum. **Preregistration
  frozen** (tag `prereg-main-v1`). Next: `zsh experiments/main_runs.sh`.
- 2026-10-23: Final evaluation + analysis code written while main runs train:
  `experiments/main_eval.py` (resumable; blocks primary / depth / roundrobin /
  endgame; ~1,476 matches x 156 games, est. 2-3 h) and
  `experiments/main_analysis.py` (Welch + Holm, H3 contrast, permutation,
  depth slopes, Bradley-Terry with opening bootstrap, endgame) with
  `tests/test_main_analysis.py`. Deviation 1 logged in PREREGISTRATION.md
  (smoke run touched test ballots with throwaway nets; deleted unread; guard fixed).
- 2026-10-23: **Showcase agent + play app** (in person on this laptop):
  `python3 play.py` opens http://127.0.0.1:5050 (levels easy / medium / hard
  1 s / master 5 s; `--network <run dir>` swaps in a trained champion).
  Engine: `Agent.with_egdb(db)` probes the 6-piece DB inside search; when the
  root itself is in the DB only result-changing moves are cut and the rest
  are searched on (progress heuristic + half-move clock), so wins are
  converted under the 40-move/repetition rules. Checks: 6-piece error 0.000
  with DB (0.060 without); 40/40 random DB-won 4-6 piece positions converted
  vs expert-d6 (9/40 before the fix). Research agents unchanged: identical
  moves and node counts before/after (material, expert, TD-Leaf net).
  Games saved to `runs/human_games/` (not in git).
- 2026-11-04: Campaign resumed at 33/50 (`td_linear_s106` from gen 167), same
  detached command. Stop with the pkill line above.
- 2026-11-04: Paused again at **34/50** (user request); `td_skip_s106` checkpoint at gen ~819.
- 2026-11-08: Resumed at 34/50 (`td_skip_s106` from gen 820).
- 2026-11-12: `td_skip_s109` crashed at gen ~785 with ENOSPC (disk full from
  Downloads/caches, not run data: runs/ = 614 MB). Checkpoint intact; cleared
  pip/poetry/cpptools/VSCode-updater caches (~9 GB) and resumed. 49/50 done.
- 2026-11-14: **All 50 main runs finished.** Training-probe summary (dev
  ballots, last 10 probes, mean +- SD over seeds) vs expert d4: TD-skip
  0.53+-.07, TD-linear 0.45+-.01, EVO-linear 0.25+-.05, EVO-skip 0.22+-.04,
  NEAT 0.11+-.04 (not confirmatory). Final evaluation started:
  `python3 experiments/main_eval.py --split test` -> runs/main_eval/.
- 2026-11-14: **Final evaluation done** (230,256 test-split games, commit
  9a17be3) and preregistered analysis run -> `paper/main_results.md`.
  Primary (vs expert d4): TD-skip 0.537, TD-linear 0.438, EVO-linear 0.195,
  EVO-skip 0.183, NEAT 0.075. All four hypotheses reject H0 after Holm:
  H1a +0.243, H1b +0.354, H2 -0.107 (NEAT worse), H3 +0.111. TD-skip Elo +1
  vs expert. Depth: evolution gains with depth, TD flat/slightly down.
- 2026-11-15: **Showcase network = `td_skip_s102`** (step 1 of post-eval plan).
  Picked on dev ballots only (`experiments/showcase_select.py`): top-3 TD-skip
  by dev probe vs expert, both + 6-piece DB, depth 8, 156 games: s102 0.644
  (W63 D75 L18), s103 0.628, s107 0.619. Timed, 1 s/move both + DB: s102
  0.519 (W40 D82 L34) - even, since the net evaluates ~20-40% fewer nodes/s
  (both reach depth ~10-11 in 1 s). `play.py` now defaults to s102 for
  Hard/Master; `--network expert` restores the hand-crafted eval.
  Next: human games, then figures (step 2).
- 2026-11-17: Human games so far (play.py, s102): 8 finished Hard games, all
  won by the program (9 more abandoned; undo allowed). 1 Master game (Nati,
  134 plies, 8 undos) abandoned with the program winning throughout (found
  forced wins twice); not evidence Master < Hard. Strong-player feedback:
  "Hard is too good". Suggest a no-undo mode for any reported human results.
- 2026-11-17: **Paper figures (step 2)**: `python3 paper/make_figures.py` ->
  `paper/figures/fig_{primary,learning,depth,elo}.{pdf,png}`, captions in
  `paper/figures/CAPTIONS.md`. Next: step 3, write Results/Discussion.
- 2026-11-17: **Manuscript draft 1** (`paper/manuscript.md`, ~4,200 words),
  reframed as TD-Leaf vs evolution (old NEAT-vs-fixed title dropped). Open:
  verify references, OSF link, Zenodo DOI, pre-specified no-undo human games.
- 2026-11-19: play.py **study games**: tick "Study game" -> undo disabled,
  consent required, self-reported strength saved (`study`, `consent`,
  `strength` in the record). New Resign button for every game
  (`end_reason: resigned`). Only study games with consent go in the paper.
- 2026-11-19: **Release package** `zsh experiments/make_release.sh release-v1`
  -> `runs/release/release-v1/` (code, 50 runs, final eval, showcase; ~97 MB,
  SHA256SUMS). Verified: unpacked archive reproduces results.json and figures
  byte-identically. Tag `release-v1` is local only; not uploaded yet (Zenodo).
- 2026-11-19: Branch `best` created (all new work goes there). Author: Biniam
  Daniel Nure (manuscript, CITATION.cff, LICENSE). References verified against
  publisher/index records; related work corrected (Go: TD faster and usually
  better; Othello: TD faster, tuned coevolution better). Results reordered so
  figures appear 1-4 in order. Open: affiliation, target venue/format, study
  games, Zenodo upload (by the author).

## 2026-11-23 arXiv version

`paper/arxiv/` (LaTeX, natbib, 12 pages, 4 figures): `zsh paper/arxiv/build.sh` builds main.pdf and arxiv_upload.tar.gz (tarball checked to compile standalone). Checklist: `paper/arxiv/SUBMISSION.md`. Human games deferred to v2; Zenodo DOI via `\zenododoi`.

## 2026-11-25 Revision A (reviewer comments, text/analysis only)

`paper/arxiv/main.tex` is now the paper source of truth (`paper/manuscript.md` is the older draft 1). Done per `paper/REVISION_PLAN.md` section A: 18 games/genome, anchor share 43 %, TD-Leaf equations, hyperparameter + pilot tables, architecture figure, expert appendix, timeline appendix with SHAs, depth W/D/L table, endgame definitions + reference CIs (claim vs basic softened), dev/test gap = 150-vs-200 ply cap, 230,256 breakdown, compute table, 6 new verified references, informal human paragraph cut, affiliation AAU CS (no email). New facts: evolution played 1,343,424 games (gens 0-1 smaller hall of fame), total run time 191.4 h (not 155 h), H3 on logit scale t=1.66 df 23.1 one-sided p=0.055 (not significant; reported). Title keeps "Preregistered" (user decision; remind before submission). Next: B (cheap evaluations) and C (overnight runs) only with the user's go-ahead.
