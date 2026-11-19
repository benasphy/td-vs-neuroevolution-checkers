# Figure captions (main runs, prereg main-v1)

Regenerate: `python3 paper/make_figures.py` (needs `runs/main_eval/results.json`
from `experiments/main_analysis.py runs/main_eval`, and `runs/main/*/probes.csv`).
Colour = learning method (TD-Leaf blue, evolution orange); marker and line
style = network (circle/solid linear, square/dashed skip, triangle/dotted NEAT).

**Figure 1, fig_primary** - Primary endpoint. Score of each final champion against the
hand-crafted expert at depth 4 on the 78 held-out test openings, both colours
(156 games per champion). Small marks: the 10 runs (seeds 100-109) per
condition; large mark and bar: condition mean and 95% t-interval; number at
right: mean. Dashed line: even with the expert (0.5).

**Figure 2, fig_learning** - Learning curves. Training probe score against the expert at
depth 4 on the 78 development openings (156 games per probe, every 5
generations = 6,720 games), against training games. Line: mean over 10 seeds
(5-probe moving average); band: +-1 SD over seeds. Equal game budget for all
methods (1.344 M games).

**Figure 4, fig_depth** - Depth transfer. Score against the expert when both players
search to the same depth (2, 4, 6, 8 plies), test openings. Points: condition
means; bars: 95% t-intervals over the 10 runs (offset horizontally for
legibility).

**Figure 3, fig_elo** - Round-robin ratings. Bradley-Terry ratings (Elo scale, expert =
0) from the depth-4 round robin among all 50 champions and the two
hand-crafted players on the test openings; per-condition values are the mean
of the 10 runs. Bracketed: 95% interval from a bootstrap over openings
(intervals are narrower than the markers).
