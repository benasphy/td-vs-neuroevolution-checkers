#!/bin/zsh
# Phase 0: can evolution learn here at all? Four single-seed runs, sequential.
# Safe to stop (Ctrl-C) or lose power at any time: rerun this script and every
# run resumes from its last completed generation; finished runs are skipped.
#
#   zsh experiments/phase0_runs.sh            # run / resume all
#   tail -f runs/phase0/*.log                 # watch progress
set -e
cd "${0:A:h}/.."
mkdir -p runs/phase0
GENS=${GENS:-100}
WORKERS=${WORKERS:-14}

run() {  # name config anchors
  caffeinate -i python3 -u experiments/phase0_learn.py \
    --config "$2" --out "runs/phase0/$1" --anchors "$3" \
    --generations "$GENS" --workers "$WORKERS" 2>&1 | tee -a "runs/phase0/$1.log"
}

# Phase 0a (done): neat_anchored used configs/phase0_neat.txt, whose deletion
# mutations disconnected input squares; it plateaued (gate not passed).
run neat_addonly_anchored configs/phase0b_neat.txt            "random:1,material1:2"
run fixed_anchored        configs/phase0_fixed_nonlinear.txt  "random:1,material1:2"
run neat_addonly_coevo    configs/phase0b_neat.txt            ""
run fixed_coevo           configs/phase0_fixed_nonlinear.txt  ""
