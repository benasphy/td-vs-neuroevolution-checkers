# Checkers AI: NEAT-Evolved Value Network + Alpha-Beta Search

A reproducible checkers (American/English draughts) research system in the
spirit of Blondie24: a **NEAT-evolved value network** evaluates positions and
**iterative-deepening alpha-beta search** supplies tactics. The active study is
a controlled comparison of topology evolution against a fixed nonlinear
network, not a claim of human or tournament Elo.

## Why this architecture?

Checkers is a highly tactical, forced-capture game. Every strong checkers
program in history (Chinook, Blondie24) couples an evaluation function with
deep search; a raw network choosing moves without search cannot compete.
Here NEAT supplies the *learned* component (the evaluation, with evolved
topology), and search supplies the tactical strength. Checkers is weakly
solved, so the scientific target is a defensible paired comparison under a
frozen protocol rather than an "always wins" agent.

## Components

| Path | What it is |
|---|---|
| `checkers/bitboard.py` | 32-square bitboard engine: full American rules (forced captures, multi-jump sequences as single moves, crowning ends the move, no-move = loss), Zobrist hashing, perft validation |
| `checkers/game.py` | Game wrapper: threefold repetition, 40-move rule, legacy UI API |
| `ai/features.py` | Canonical side-to-move encoding (36 inputs, color-symmetric) |
| `ai/value_net.py` | NEAT genome -> cached evaluation function |
| `ai/search.py` | Negamax alpha-beta: TT, forced-capture quiescence, repetition-aware, seeded tie-breaking |
| `ai/ladder.py` | Reference opponents: random + fixed positional alpha-beta at fixed depths |
| `ai/arena.py` | Seeded, color-balanced match runner (parallelized) |
| `ai/elo.py` | Elo fitting for ladder calibration and progress measurement |
| `ai/train_path_a.py` | Evolution loop: bounded draw shaping, strict HOF gates, transactional checkpoints, probes |
| `experiments/select_champions.py` | No-game final-candidate selection or preregistered development playoff |
| `experiments/direct_eval.py` | Seed-matched direct comparison and one-time held-out endpoint |
| `experiments/learning_diagnostic.py` | Resumable initialization/final-candidate strength check |
| `experiments/audit_fitness.py` | Repeated-schedule audit of a frozen population |
| `experiments/plan_confirmatory.py` | Pilot-based precision and seed-count sensitivity estimates |

## Quickstart

```bash
pip install -r requirements.txt

# 1. Validate the implementation
python -m pytest -q              # fast suite; depth-8 perft is deselected
python -m pytest -q -o addopts='' # complete suite, including depth-8 perft
python main.py perft --depth 7   # 7 49 302 1469 7361 36768 179740

# 2. Inspect the frozen RQ1 pilot before spending compute
python experiments/run_experiment.py --rq rq1_topo --dry-run

# 3. Execute only after accepting the printed game budget
python experiments/run_experiment.py --rq rq1_topo \
  --no-probes --execute

# 4. After every declared cell completes
python experiments/select_champions.py --rq rq1_topo  # zero games with default final policy
python experiments/aggregate.py --rq rq1_topo
python experiments/direct_eval.py --rq rq1_topo --suite validation --dry-run
python experiments/direct_eval.py --rq rq1_topo --suite validation

# 5. Final held-out evaluation only after confirmatory choices are frozen
python experiments/direct_eval.py --rq rq1_topo --run-root runs/confirmatory_v4 \
  --suite test --unlock-held-out
```

See `RESEARCH_PROTOCOL.md` and `experiments/README.md` before running research
experiments. The active version is `corrected-rq1-v4`. The completed v3 pilot
predates the root-bound search correction and remains diagnostic data only.
`main.py train/ladder/play` remain useful for informal use but do
not implement the paper protocol.

## Training design (what makes this sound)

- **Outcome-dominant training fitness.** Wins and losses remain strict; draws
  carry a bounded material tie-break in `(0.4, 0.6)` to reduce early ties.
- **Strict hall-of-fame gate.** The generation candidate enters the HOF only by
  scoring >= 55% in a strict gate match vs sampled HOF members. This does not
  guarantee protection against cycling or noisy admission.
- **Measurement is separate from training.** Strength is probed against a
  fixed ladder (random, material-d1/d2/d4) that is never used for fitness,
  and reported as performance Elo with the ladder calibrated once.
- **Reproducibility.** Source, dependency, config, protocol, opening, and
  genome hashes are frozen. A generation-zero checkpoint is written before
  play and populations checkpoint every five generations.
- **Primary endpoint.** Matched NEAT and fixed-nonlinear champions play every
  unseen opening with both colors. The training seed, not each game, is the
  independent unit.

Useful flags: `--pop` (population size), `--depth` (search depth during
training; play deeper than you train), `--workers`, `--probe-every`,
`--peer-rounds`, `--out` (run directory).

## Rules implemented

American checkers: men capture forward only, captures mandatory, multi-jumps
must be completed with the same piece, crowning ends the move, kings move one
diagonal step, side with no legal move loses, draws by threefold repetition
or 80 plies without a capture/man move. The move generator is validated by
perft against published node counts and by differential testing against an
independent naive implementation (`tests/test_engine.py`).

## Research roadmap

1. Audit fitness reliability and runtime before a corrected v4 pilot.
2. Use paired pilot variance and precision sensitivity to freeze a feasible confirmatory plan.
3. Run the confirmatory study and unlock the fresh held-out suite once.
4. Keep RQ2 and MCTS deferred until RQ1 is complete.

Key related work: Chellapilla & Fogel (Blondie24), Schaeffer et al. (Chinook,
"Checkers Is Solved"), Stanley & Miikkulainen (NEAT), Gauci & Stanley
(HyperNEAT checkers), Silver et al. (AlphaZero).

## License

MIT (see LICENSE).
