# TD learning versus neuroevolution for checkers evaluation functions

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24677404.svg)](https://doi.org/10.5281/zenodo.24677404)

Code, frozen protocol and paper sources for

> Biniam Daniel Nure. *Temporal-Difference Learning versus Neuroevolution for
> Checkers Evaluation Functions: A Pre-specified Comparison at Equal Game Budget.*
> Department of Computer Science, Addis Ababa University, 2026.

The study compares two ways of learning a checkers (American/English draughts)
evaluation function under a protocol frozen before the main runs: evolution and
TD-Leaf(λ) self-play. Both use one engine, one search depth (4 plies) and the
same budget of about 1.34 million training games per run.

## Result in one table

Primary endpoint: the final network's score against a fixed hand-crafted
evaluation ("expert") at equal depth, on 78 held-out three-move ballot openings
(both colours). Mean of 10 seeds per condition.

| Condition | Network | Score vs expert |
|---|---|---|
| TD-Leaf(λ) self-play | skip (341 parameters) | **0.537** |
| TD-Leaf(λ) self-play | linear (37 parameters) | 0.44 |
| Evolution | linear | 0.20 |
| Evolution | skip | 0.18 |
| NEAT topology evolution | starts linear | 0.08 |

TD-Leaf beat evolution with both networks. NEAT scored lower than
fixed-topology evolution, and the hidden layer helped TD but not evolution. All
four pre-specified tests survived Holm correction. Exploratory checks requested
by reviewers give the same picture: a new opening set, a two-way bootstrap,
other genomes from the final populations, games against the Cake 1.22 engine,
and evolution without anchor games or with randomised openings. See the paper
and `paper/ROBUSTNESS_REPORT.md`.

The best network with a 6-piece endgame database also won all 31 counted games
against 11 human players (exploratory; `paper/human_games.jsonl`).

The comparison is between complete training configurations at one budget, not
between learning algorithms in general.

## Pre-specified protocol

- Protocol: `PREREGISTRATION.md`, frozen at tag **`prereg-main-v1`**
  (commit `f31ed8c`, 2026-10-23 09:46:35 +03:00), 11 seconds before the first
  main run started.
- Release used for the paper: tag **`release-v2`** (revised version, with the robustness
  checks). `release-v1` is the first submitted version.
- One documented deviation; see the paper's appendix "Timeline and deviations".
- Commit hashes changed once, before publication, when personal notes files were
  removed from the history. Code, configurations and protocol files were not
  changed. The mapping to the original hashes (which the run outputs record) is
  in `HISTORY_REWRITE.md`.

## Layout

| Path | Contents |
|---|---|
| `engine/` | Rust engine (`checkers_rs`): move generation, alpha-beta search, network evaluation, 6-piece endgame database probing |
| `ai/`, `checkers/` | Python side: features, networks, reference players, game wrapper |
| `configs/main/` | Frozen configurations: `linear.txt`, `skip.txt`, `neat.txt` |
| `experiments/` | Training (`main_runs.sh`, `phase0_learn.py`, `tdleaf.py`), evaluation (`main_eval.py`), analysis (`main_analysis.py`), robustness checks (`robustness_eval.py`, `robustness_analysis.py`, `external_cake.py`), human study (`human_summary.py`) |
| `paper/arxiv/` | LaTeX sources; `./build.sh` builds the PDF and the arXiv tarball |
| `paper/` | Results reports, figures script, human-study protocol |
| `play.py` | Local web app to play the showcase agent |
| `tests/` | Engine and rules tests |

## Reproduce

Built with Rust 1.99.1, Python 3.13, neat-python 0.92 and NumPy 2.3 on macOS 15.

```bash
pip install -r requirements.txt
pip install maturin
zsh engine/build.sh                                  # build + test the Rust engine
python3 experiments/build_egdb.py --max-pieces 6     # 6-piece endgame database (~650 MB)

zsh experiments/main_runs.sh                         # 50 training runs (about 190 laptop hours)
python3 experiments/main_eval.py --split test        # final evaluation (230,256 games)
python3 experiments/main_analysis.py runs/main_eval  # pre-specified analysis
python3 paper/make_figures.py                        # figures
```

Seeds are 100–109. Every game's seed comes from the run seed and is recorded,
and search is deterministic. Training runs resume from their checkpoints if
interrupted.

## Data

The 50 trained networks, training logs, all evaluation games and the
robustness-check data are archived on Zenodo with the code:
[doi:10.5281/zenodo.24677404](https://doi.org/10.5281/zenodo.24677404)
(all versions). Each file's contents and the reproduction steps are in the
archive's README.

## Play the agent

```bash
python3 play.py        # opens http://127.0.0.1:5050
```

Levels range from Easy (basic evaluation, depth 2) to Master (5 s per move with
the endgame database).

## Licence

MIT (see `LICENSE`). The Cake engine used for the external comparison is GPL
and is not included. `experiments/cake/cakewrap.c` is a small wrapper that is
compiled together with Cake's sources, so any library built from it falls under
the GPL. Build steps are in `paper/REVISION_PLAN.md` (section D).

## Cite

See `CITATION.cff`.
