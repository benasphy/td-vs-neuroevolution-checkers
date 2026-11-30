#!/bin/zsh
# Build the data/code release for the paper (upload to Zenodo by hand).
#
#   zsh experiments/make_release.sh [tag]      # default tag: release-v2
#
# Writes runs/release/<tag>/ with:
#   code-<tag>.tar.gz        git archive of the tagged commit (code, configs, prereg, paper)
#   main_runs.tar.gz         runs/main: 50 runs (champion, checkpoint, history, probes, log)
#   main_eval.tar.gz         runs/main_eval: test-split games, endgame records, results
#   showcase.tar.gz          showcase selection outputs (dev ballots, exploratory)
#   README.md                what is where, how to reproduce
#   SHA256SUMS               checksums of the files above
# Not included: the 6-piece endgame DB (648 MB; rebuild with
# experiments/build_egdb.py --max-pieces 6) and human games (consented study
# games only, released separately once collected).
set -e
setopt pipefail
cd "${0:A:h}/.."
TAG=${1:-release-v2}
git rev-parse -q --verify "refs/tags/$TAG" >/dev/null || { echo "no tag $TAG"; exit 1; }
[[ -z $(git status --porcelain --untracked-files=no) ]] || { echo "commit changes first"; exit 1; }
OUT=runs/release/$TAG
rm -rf $OUT && mkdir -p $OUT
COMMIT=$(git rev-list -n1 $TAG)

git archive --format=tar.gz --prefix=checkers-$TAG/ -o $OUT/code-$TAG.tar.gz $TAG
tar -czf $OUT/main_runs.tar.gz -C runs main
tar -czf $OUT/main_eval.tar.gz -C runs main_eval
tar -czf $OUT/showcase.tar.gz -C runs showcase_select_d8.out showcase_select_1s.out
tar -czf $OUT/revision.tar.gz -C runs robustness external_cake \
    $(cd runs && ls -d exploratory/evo_skip_noanchor_s* exploratory/evo_skip_rplies_s*)

cat > $OUT/README.md <<EOF
# Release $TAG: TD-Leaf vs evolution for checkers evaluation functions

Code commit: \`$COMMIT\` (tag \`$TAG\`).
Run outputs made before 2026-11-29 record commit hashes from before the history
rewrite; \`HISTORY_REWRITE.md\` in the code archive maps them. Preregistration: tag \`prereg-main-v1\`,
\`PREREGISTRATION.md\` inside the code archive. License: MIT (see code archive).

| File | Contents |
|---|---|
| \`code-$TAG.tar.gz\` | Engine (Rust, \`engine/\`), Python package, experiments, frozen configs (\`configs/main/\`), paper sources and figures |
| \`main_runs.tar.gz\` | \`main/<condition>_s<seed>/\` for 5 conditions x seeds 100-109: \`latest_champion.pkl.gz\` (the evaluated network), \`checkpoint.pkl.gz\` (resumable state), \`history.csv\`, \`probes.csv\` (dev-ballot training probes), plus \`<run>.log\` and \`campaign.out\` |
| \`main_eval.tar.gz\` | \`main_eval/\`: \`manifest.json\` (champion SHA-256s, git state), \`games.jsonl\` (230,256 test-split games), \`endgame.jsonl\`, \`results.json\`, \`report.md\` |
| \`showcase.tar.gz\` | Exploratory showcase selection (dev ballots): depth-8 and 1 s/move matches |
| \`revision.tar.gz\` | Exploratory robustness checks (not preregistered): \`robustness/\` (dev cap, new opening set, population sample, ablation games, report), \`external_cake/\` (24,336 games vs Cake 1.22), \`exploratory/\` (10 ablation runs: no anchors, random opening plies) |

## Reproduce

\`\`\`
tar xzf code-$TAG.tar.gz && cd checkers-$TAG
pip install -r requirements.txt maturin && zsh engine/build.sh   # needs Rust (rustup)
python3 -m pytest -q tests
mkdir -p runs && tar xzf ../main_runs.tar.gz -C runs && tar xzf ../main_eval.tar.gz -C runs
python3 experiments/main_analysis.py runs/main_eval   # tables (paper/main_results.md)
python3 paper/make_figures.py                          # figures
\`\`\`
Retraining: \`zsh experiments/main_runs.sh\` (~191 h on an 8-core laptop).
Re-evaluation: \`python3 experiments/main_eval.py --split test\` (needs the
endgame DB: \`python3 experiments/build_egdb.py --max-pieces 6\`).
EOF

(cd $OUT && shasum -a 256 *.tar.gz README.md > SHA256SUMS)
ls -lh $OUT
