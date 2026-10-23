#!/bin/zsh
# Phase 0 / pilot runs on the Rust engine. Resumable: rerun the same command
# to continue after a stop or power cut; finished runs are skipped quickly.
#
#   zsh experiments/phase0_rust_runs.sh                       # 2x2 + controls, 3 seeds
#   CONDS="neat_anchored linear_anchored skip_anchored" GENS=500 \
#     zsh experiments/phase0_rust_runs.sh                     # long-horizon pilot
#
# Env: GENS (100), DEPTH (2), WORKERS (14), SEEDS ("0 1 2"), CONDS (all below).
set -e
cd "${0:A:h}/.."
GENS=${GENS:-100}
WORKERS=${WORKERS:-14}
DEPTH=${DEPTH:-2}
SEEDS=(${=SEEDS:-0 1 2})
ANCHORS="random:1,material1:2"
typeset -A CONFIG FITNESS
CONFIG=(
  neat_anchored   configs/phase0b_neat.txt
  fixed_anchored  configs/phase0_fixed_nonlinear.txt
  neat_coevo      configs/phase0b_neat.txt
  fixed_coevo     configs/phase0_fixed_nonlinear.txt
  linear_anchored configs/phase0_fixed_linear.txt
  skip_anchored   configs/phase0_fixed_skip.txt
)
FITNESS=(
  neat_anchored $ANCHORS  fixed_anchored $ANCHORS  neat_coevo none  fixed_coevo none
  linear_anchored $ANCHORS  skip_anchored $ANCHORS
)
CONDS=(${=CONDS:-neat_anchored fixed_anchored neat_coevo fixed_coevo linear_anchored skip_anchored})
ROOT=runs/phase0_rust/d${DEPTH}_g${GENS}
mkdir -p $ROOT

for seed in $SEEDS; do
  for cond in $CONDS; do
    anchors=${FITNESS[$cond]}
    [[ $anchors == none ]] && anchors=""
    caffeinate -i python3 -u experiments/phase0_learn.py --engine rust \
      --config "${CONFIG[$cond]}" --out "$ROOT/${cond}_s$seed" --anchors "$anchors" \
      --seed "$seed" --depth "$DEPTH" --generations "$GENS" --workers "$WORKERS" \
      2>&1 | tee -a "$ROOT/${cond}_s$seed.log"
  done
done
