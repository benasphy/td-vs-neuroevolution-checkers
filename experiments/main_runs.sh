#!/bin/zsh
# Main (confirmatory) runs, frozen in PREREGISTRATION.md. Resumable: rerun the
# same command after Ctrl-C or a power cut; finished runs are skipped. Runs go
# seed by seed (all five conditions for seed 100, then 101, ...) so a partial
# campaign stays balanced across conditions.
#
#   zsh experiments/main_runs.sh
#   python3 experiments/phase0_summary.py runs/main --window 10 --last-gen 999
#
# Env (only for smoke tests; the registered values are the defaults):
#   SEEDS ("100 ... 109"), CONDS (all five), ROOT (runs/main), GENS (1000), WORKERS (14).
set -e
setopt pipefail  # a paused run (exit 130) stops the campaign instead of moving on
cd "${0:A:h}/.."
WORKERS=${WORKERS:-14}
GENS=${GENS:-1000}
ROOT=${ROOT:-runs/main}
SEEDS=(${=SEEDS:-100 101 102 103 104 105 106 107 108 109})
CONDS=(${=CONDS:-evo_linear evo_skip evo_neat td_linear td_skip})
GAMES_PER_GEN=1344  # evolution: 96 genomes x 14 games each
typeset -A CONFIG
CONFIG=(
  evo_linear configs/main/linear.txt  evo_skip configs/main/skip.txt
  evo_neat   configs/main/neat.txt    td_linear configs/main/linear.txt
  td_skip    configs/main/skip.txt
)
COMMON=(--depth 4 --workers $WORKERS --max-plies 150 --probe-every 5 --probe-depth 4
        --probe-suite ballots-dev --probe-expert)
mkdir -p $ROOT

for seed in $SEEDS; do
  for cond in $CONDS; do
    run=$ROOT/${cond}_s$seed
    if grep -q "^Done" "$run.log" 2>/dev/null; then continue; fi
    if [[ $cond == evo_* ]]; then
      cmd=(experiments/phase0_learn.py --engine rust --config ${CONFIG[$cond]} --out $run
           --seed $seed --generations $GENS --pop 96 --anchors "random:1,material1:2"
           --score shaped $COMMON)
    else
      cmd=(experiments/tdleaf.py --config ${CONFIG[$cond]} --out $run --seed $seed
           --games $((GENS * GAMES_PER_GEN)) --games-per-gen $GAMES_PER_GEN
           --alpha 1e-3 --lam 0.7 --batch 28 --random-plies 2 $COMMON)
    fi
    caffeinate -ims python3 -u $cmd 2>&1 | tee -a "$run.log"
  done
done
echo "All main runs finished."
