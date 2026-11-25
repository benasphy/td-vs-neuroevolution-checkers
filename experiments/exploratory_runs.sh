#!/bin/zsh
# Exploratory evolution runs requested by reviewers (paper/REVISION_PLAN.md, C).
# NOT preregistered. Same settings as the main evo_skip runs except:
#   C1 noanchor  no anchor games; their 576 games/generation go to peer games
#                (--peer 10: 960 peer + 384 hall-of-fame = 1,344 games/gen)
#   C2 rplies    2 random plies after each training opening, as in TD-Leaf
#   C3 long      main evo_skip s100-s104 copied and continued to 2,200 gens
#                (about TD-skip's wall time); runs/main is never written to
#
# Stop any time with Ctrl-C; rerun the same command to resume (finished runs
# are skipped, an unfinished run continues from its last generation).
#
#   zsh experiments/exploratory_runs.sh C1          # one set
#   zsh experiments/exploratory_runs.sh C1 C2 C3    # several, in order
#   WORKERS=8 zsh experiments/exploratory_runs.sh C1
set -e
setopt pipefail  # a paused run (exit 130) stops the campaign
cd "${0:A:h}/.."
WORKERS=${WORKERS:-12}
ROOT=${ROOT:-runs/exploratory}
SEEDS=(${=SEEDS:-100 101 102 103 104})
COMMON=(--engine rust --config configs/main/skip.txt --pop 96 --depth 4 --score shaped
        --max-plies 150 --probe-every 5 --probe-depth 4 --probe-suite ballots-dev
        --probe-expert --workers $WORKERS)
mkdir -p $ROOT
(( $# )) || { echo "usage: $0 C1|C2|C3 ..."; exit 2; }

for set in "$@"; do
  for seed in $SEEDS; do
    case $set in
      C1) run=$ROOT/evo_skip_noanchor_s$seed
          cmd=(--out $run --seed $seed --generations 1000 --peer 10 --anchors "" $COMMON) ;;
      C2) run=$ROOT/evo_skip_rplies_s$seed
          cmd=(--out $run --seed $seed --generations 1000 --anchors "random:1,material1:2"
               --random-plies 2 $COMMON) ;;
      C3) run=$ROOT/evo_skip_long_s$seed
          if [[ ! -d $run ]]; then
            grep -q "^Done" runs/main/evo_skip_s$seed.log || { echo "main run unfinished"; exit 1; }
            cp -R runs/main/evo_skip_s$seed $run
          fi
          cmd=(--out $run --seed $seed --generations 2200 --anchors "random:1,material1:2"
               $COMMON) ;;
      *) echo "unknown set $set"; exit 2 ;;
    esac
    if grep -q "^Done" "$run.log" 2>/dev/null; then continue; fi
    echo "== $set $run ($(date '+%F %T'))" | tee -a $ROOT/campaign.out
    caffeinate -ims nice -n 5 python3 -u experiments/phase0_learn.py "${cmd[@]}" 2>&1 | tee -a "$run.log"
  done
done
echo "Requested sets finished." | tee -a $ROOT/campaign.out
