#!/bin/zsh
# TD-Leaf baseline runs on the evolution budget. Resumable: rerun the same
# command to continue after a stop or power cut; finished runs are skipped.
#
#   zsh experiments/tdleaf_runs.sh                    # linear + skip, seeds 0 1 2
#   python3 experiments/phase0_summary.py runs/tdleaf/d4 --window 10
#
# Env: SEEDS ("0 1 2"), CONDS ("tdleaf_linear tdleaf_skip"), WORKERS (14), DEPTH (4).
set -e
cd "${0:A:h}/.."
WORKERS=${WORKERS:-14}
DEPTH=${DEPTH:-4}
SEEDS=(${=SEEDS:-0 1 2})
typeset -A CONFIG
CONFIG=(
  tdleaf_linear configs/phase0_fixed_linear.txt
  tdleaf_skip   configs/phase0_fixed_skip.txt
)
CONDS=(${=CONDS:-tdleaf_linear tdleaf_skip})
ROOT=runs/tdleaf/d${DEPTH}
mkdir -p $ROOT

for seed in $SEEDS; do
  for cond in $CONDS; do
    if grep -q "^Done" "$ROOT/${cond}_s$seed.log" 2>/dev/null; then continue; fi
    caffeinate -i python3 -u experiments/tdleaf.py --config "${CONFIG[$cond]}" \
      --out "$ROOT/${cond}_s$seed" --seed "$seed" --depth "$DEPTH" --workers "$WORKERS" \
      2>&1 | tee -a "$ROOT/${cond}_s$seed.log"
  done
done
