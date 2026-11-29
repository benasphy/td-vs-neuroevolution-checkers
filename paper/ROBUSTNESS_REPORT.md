# Robustness checks (exploratory, NOT preregistered)

Requested by reviewers; specified in paper/REVISION_PLAN.md (B1-B4) on 2026-11-25, after the main results.

## B2 Dev ballots: 150-ply cap (training probes) vs 200-ply cap (test)

| Condition | dev, cap 150 | dev, cap 200 | games > 150 plies |
|---|---|---|---|
| evo_linear | 0.247 | 0.195 | 44% |
| evo_skip | 0.239 | 0.189 | 41% |
| evo_neat | 0.120 | 0.079 | 22% |
| td_linear | 0.446 | 0.409 | 70% |
| td_skip | 0.538 | 0.517 | 67% |

## B3 New opening set (100 openings, 10200 games, vs expert, depth 4, cap 200)

| Condition | n | Mean | 95% CI |
|---|---|---|---|
| evo_linear | 10 | 0.197 | [0.152, 0.243] |
| evo_skip | 10 | 0.185 | [0.140, 0.230] |
| evo_neat | 10 | 0.081 | [0.039, 0.122] |
| td_linear | 10 | 0.405 | [0.391, 0.419] |
| td_skip | 10 | 0.491 | [0.432, 0.549] |
| basic evaluation | 1 | 0.207 | |

By opening length (mean over runs):

| Condition | 6 random plies | 12 random plies |
|---|---|---|
| evo_linear | 0.195 | 0.201 |
| evo_skip | 0.195 | 0.171 |
| evo_neat | 0.088 | 0.069 |
| td_linear | 0.415 | 0.390 |
| td_skip | 0.504 | 0.471 |

Same tests as the confirmatory analysis (exploratory here):

| | Estimate | 95% CI | t (df) | p |
|---|---|---|---|---|
| H1a | +0.207 | [0.161, 0.254] | 9.89 (10.6) | 0.0000 |
| H1b | +0.306 | [0.237, 0.374] | 9.39 (16.9) | 0.0000 |
| H2 | -0.104 | [-0.161, -0.048] | -3.88 (17.9) | 0.0011 |
| H3 | +0.098 | [0.019, 0.178] | 2.54 (26.6) | 0.0086 |

## B1 Champion choice: 10 random final-population genomes per evolution run

Dev ballots, vs expert, depth 4, cap 200. Champion = the preregistered best-fitness genome.

| Condition | champion (mean) | population mean | population best | runs where champion > pop. median | best pop. genome, max over runs |
|---|---|---|---|---|---|
| evo_linear | 0.195 | 0.079 | 0.180 | 9/10 | 0.234 |
| evo_skip | 0.189 | 0.057 | 0.139 | 10/10 | 0.224 |
| evo_neat | 0.079 | 0.025 | 0.076 | 10/10 | 0.196 |

TD on the same dev games: td_linear 0.409, td_skip 0.517.
Champion itself among the sampled genomes in 1 of 30 runs.

## B4 Two-way bootstrap on the test games (runs and openings resampled)

10,000 resamples; openings resampled jointly across conditions (paired), runs within condition.

| | Estimate | 95% CI, two-way | share <= 0 | 95% CI, openings only |
|---|---|---|---|---|
| H1a | +0.243 | [0.189, 0.298] | 0.0000 | [0.219, 0.266] |
| H1b | +0.354 | [0.284, 0.424] | 0.0000 | [0.334, 0.375] |
| H2 | -0.107 | [-0.163, -0.048] | 0.0001 | [-0.124, -0.090] |
| H3 | +0.111 | [0.021, 0.198] | 0.0093 | [0.082, 0.141] |

(For H2 the 'share' column is the share >= 0.)

Paired by opening (mean over the 10 runs per condition, both colours):

| Comparison | openings where first is better | equal | worse |
|---|---|---|---|
| td_linear vs evo_linear | 76 | 1 | 1 |
| td_skip vs evo_skip | 78 | 0 | 0 |
| td_skip vs evo_linear | 78 | 0 | 0 |
| td_linear vs evo_skip | 78 | 0 | 0 |

## C Exploratory evolution runs (test ballots, vs expert, depth 4)

| Set | runs | mean | main evo_skip, same seeds | difference (paired) |
|---|---|---|---|---|
| evo_skip_noanchor | 5 | 0.278 | 0.212 | +0.066 |
| evo_skip_rplies | 5 | 0.233 | 0.212 | +0.022 |

For scale: td_skip mean 0.537 (10 runs).

Per seed (100-104), test score vs expert:
- evo_skip_noanchor: 0.288 0.256 0.311 0.263 0.269; paired diff +0.066, 95% t-CI [+0.052, +0.081], p<0.001 (paired t, df 4); better on 5/5 seeds.
- evo_skip_rplies:   0.269 0.250 0.151 0.269 0.228; paired diff +0.022, 95% t-CI [-0.059, +0.103], p=0.50.
- main evo_skip:     0.240 0.196 0.240 0.189 0.192 (10-run mean 0.18).

## D External engine: Cake 1.22, book off (dev ballots, our depth 4)

Cake searches odd nominal depths only (plus its own extensions); requested depth 2 equals depth 3, so only 1 and 3 are shown.

| Player | n | vs Cake d1 | 95% CI | W-D-L | vs Cake d3 | 95% CI | W-D-L |
|---|---|---|---|---|---|---|---|
| expert | 1 | 0.830 |  | 109-41-6 | 0.346 |  | 19-70-67 |
| basic | 1 | 0.657 |  | 72-61-23 | 0.189 |  | 5-49-102 |
| evo_linear | 10 | 0.651 | [0.579, 0.723] | 717-596-247 | 0.149 | [0.114, 0.183] | 59-346-1155 |
| evo_skip | 10 | 0.626 | [0.556, 0.696] | 660-634-266 | 0.157 | [0.121, 0.193] | 80-330-1150 |
| evo_neat | 10 | 0.396 | [0.324, 0.469] | 302-633-625 | 0.062 | [0.025, 0.098] | 22-148-1390 |
| td_linear | 10 | 0.786 | [0.762, 0.810] | 969-515-76 | 0.334 | [0.301, 0.368] | 178-687-695 |
| td_skip | 10 | 0.883 | [0.852, 0.915] | 1226-304-30 | 0.459 | [0.388, 0.531] | 304-825-431 |

