# Main evaluation report (test split)

Evaluation main-eval-v1, commit `9a17be358b`, 230256 games.

## Primary endpoint: score vs expert, depth 4

| Condition | n | Mean | 95% CI |
|---|---|---|---|
| evo_linear | 10 | 0.195 | [0.143, 0.247] |
| evo_skip | 10 | 0.183 | [0.133, 0.233] |
| evo_neat | 10 | 0.075 | [0.034, 0.117] |
| td_linear | 10 | 0.438 | [0.418, 0.458] |
| td_skip | 10 | 0.537 | [0.476, 0.598] |

## Confirmatory tests (Holm over H1a, H1b, H2, H3)

| | Estimate | 95% CI | g | t (df) | p | p Holm | Reject H0 | p perm (Holm) |
|---|---|---|---|---|---|---|---|---|
| H1a | +0.243 | [0.189, 0.297] | 4.22 | 9.86 (11.6) | 0.0000 | 0.0000 | yes | 0.0000 (0.0001) |
| H1b | +0.354 | [0.281, 0.428] | 4.34 | 10.14 (17.3) | 0.0000 | 0.0000 | yes | 0.0000 (0.0000) |
| H2 | -0.107 | [-0.168, -0.047] | -1.60 | -3.74 (17.4) | 0.0016 | 0.0031 | yes | 0.0027 (0.0053) |
| H3 | +0.111 | [0.024, 0.199] | 1.65 | 2.60 (28.3) | 0.0073 | 0.0073 | yes | 0.0057 (0.0057) |

## Depth transfer: score vs expert at equal depth

| Condition | d2 | d4 | d6 | d8 | Slope / ply |
|---|---|---|---|---|---|
| evo_linear | 0.126 | 0.195 | 0.237 | 0.285 | +0.0259 [0.017, 0.034] |
| evo_skip | 0.105 | 0.183 | 0.232 | 0.292 | +0.0306 [0.024, 0.037] |
| evo_neat | 0.031 | 0.075 | 0.134 | 0.182 | +0.0256 [0.018, 0.033] |
| td_linear | 0.454 | 0.438 | 0.371 | 0.378 | -0.0148 [-0.021, -0.009] |
| td_skip | 0.526 | 0.537 | 0.505 | 0.503 | -0.0050 [-0.013, 0.003] |

## Round-robin ratings (Elo scale, expert = 0, depth 4)

| | Elo | 95% CI (bootstrap over openings) |
|---|---|---|
| evo_linear (mean of runs) | -221 | [-228, -215] |
| evo_skip (mean of runs) | -235 | [-241, -229] |
| evo_neat (mean of runs) | -377 | [-383, -372] |
| td_linear (mean of runs) | -88 | [-95, -81] |
| td_skip (mean of runs) | +1 | [-6, +8] |
| expert | +0 | [+0, +0] |
| basic | -140 | [-148, -132] |

## Endgame: 6-piece move error rate at depth 4 (lower is better)

| | Error | 95% CI |
|---|---|---|
| evo_linear | 0.090 | [0.081, 0.098] |
| evo_skip | 0.104 | [0.087, 0.122] |
| evo_neat | 0.133 | [0.100, 0.167] |
| td_linear | 0.074 | [0.072, 0.077] |
| td_skip | 0.071 | [0.068, 0.075] |
| expert | 0.047 | |
| basic | 0.063 | |

NEAT - linear (evolution): -0.120 [-0.182, -0.058], p = 0.0008 (two-sided, secondary).

