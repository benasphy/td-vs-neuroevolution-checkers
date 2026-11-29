# Temporal-Difference Learning versus Neuroevolution for Checkers Evaluation Functions: A Preregistered Comparison at Equal Game Budget

Biniam Daniel Nure, Department of Computer Science, Addis Ababa University

## Draft Status

Draft 1, 2026-11-17. All numbers come from `runs/main_eval/results.json`
(report: `paper/main_results.md`), figures from `paper/make_figures.py`.
Open items are marked **[TODO]**. Reference details were checked against
publisher or index records on 2026-11-19.

## Abstract

Blondie24 showed that coevolution can learn a checkers evaluation function
without expert knowledge; temporal-difference (TD) self-play is the main
alternative. In Go and Othello, controlled comparisons gave mixed results,
and for checkers there is none: the known programs differ in search depth,
game budget and network all at once. We compared them under a preregistered protocol with
one engine and one search depth. Every condition got the same budget of
1,344,000 training games. We tested five conditions with 10 independent
seeds each: evolution with a linear network, evolution with a fixed
hidden-layer ("skip") network, NEAT topology evolution, and TD-Leaf(λ) with
the linear and skip networks. The primary endpoint was the final network's
score against a fixed hand-crafted expert evaluation at equal search depth
(depth 4) on 78 held-out three-move ballot openings (156 games per network).
TD-Leaf beat evolution with both networks: +0.24 with the linear network
(95% CI 0.19–0.30) and +0.35 with the skip network (0.28–0.43), Hedges' g
above 4. NEAT scored lower than fixed-topology evolution (−0.11, CI −0.17
to −0.05). The hidden layer helped TD-Leaf but not evolution (interaction
+0.11, CI 0.02–0.20). All four confirmatory hypotheses survived Holm
correction, and permutation tests agreed. The best condition, TD-Leaf with
the skip network, played even with the expert evaluation (0.54; +1 Elo in a
round robin). Secondary analyses show that evolved evaluators gain against
the expert as search deepens, while TD-Leaf evaluators do not. All learned
evaluators make more 6-piece endgame errors than the expert. As an
exploratory showcase, the strongest network was combined with timed search
and a 6-piece endgame database for play against human volunteers.

## 1. Introduction

Learning a game's evaluation function from play alone is one of the oldest
problems in machine learning. Samuel's checkers player [Samuel 1959] already
tuned a linear evaluation by comparing it with deeper search. Forty years
later, Chellapilla and Fogel's Blondie24 used coevolution to evolve the
weights of a neural network that reached expert-level human ratings on an
internet checkers server [Chellapilla & Fogel 1999, 2001; Fogel 2002]. In
parallel, temporal-difference learning [Sutton 1988] produced TD-Gammon
[Tesauro 1995], and its extension to search, TD-Leaf(λ) [Baxter et al.
2000], learned chess evaluations during play.

The two families learn from very different signals. Evolution gets one
number per game, the result, and spreads it over a population. TD-Leaf
gets a training signal at every position, from the difference between
successive search values. Where the two have been compared directly, in
small-board Go and Othello [Runarsson & Lucas 2005; Lucas & Runarsson 2006],
neither won everywhere. The answer depended on the game, the network and
the setup. For checkers, the game where neuroevolution is best known, we
know of no controlled comparison. Blondie24 and TD-based checkers programs
differ in search depth, game budget, network, opening handling and
evaluation opponents all at once.

This paper isolates the learning method. All conditions share:
- the same engine, features and search depth (alpha-beta at depth 4);
- the same game budget (1,344,000 training games per run);
- the same two networks: a 37-parameter linear network and a 341-parameter
  network with one hidden layer and direct input-to-output connections;
- the same evaluation, with no champion selection: the network at the end of
  training is evaluated once, on held-out openings, against a fixed
  hand-crafted evaluation.

We also test NEAT [Stanley & Miikkulainen 2002], which evolves the network
structure, against fixed-topology evolution. The design, hypotheses,
analysis and code were frozen and tagged before the main runs started
(`prereg-main-v1`).

Contributions:
1. A preregistered, equal-budget comparison of TD-Leaf(λ) self-play,
   fixed-topology evolution and NEAT for checkers evaluation functions,
   with 10 seeds per condition (50 runs) and held-out test openings.
2. Large and robust effects. TD-Leaf beats evolution by 0.24–0.35 in score
   against the expert. NEAT is worse than fixed topologies. Network capacity
   pays off only under TD-Leaf.
3. Secondary evidence on depth transfer, endgame accuracy and round-robin
   ratings, which shows how the learned evaluators differ beyond the
   primary score.
4. An open engine (Rust, with a Python interface), a 6-piece endgame
   database, the evaluation suite and all 50 trained networks. **[TODO:
   Zenodo DOI]**

## 2. Related Work

**Evolving checkers players.** Chellapilla and Fogel evolved the weights of
a fixed feed-forward network by coevolution, using only the raw board and
the piece difference as inputs [Chellapilla & Fogel 1999]. The later
network, Blondie24, added a spatial preprocessing layer of 91 nodes, one per
overlapping square sub-board, and had about 5,000 weights. The piece
difference was fed directly to the output. After a little more than 800
generations, played with a shallow minimax search during evolution, it
reached expert level against human opponents on an internet server
[Chellapilla & Fogel 2001; Fogel 2002]. Its strength was measured against
humans, and its game budget was not compared with other learning
methods. NEAT [Stanley & Miikkulainen 2002] evolves both topology and
weights, starting from minimal networks. It has been applied to board games,
but we know of no equal-budget test against fixed topologies in checkers.

**Temporal-difference learning in games.** TD(λ) [Sutton 1988] learns by
moving each position's value towards later values. TD-Gammon [Tesauro 1995]
learned backgammon by self-play with a shallow search. TD-Leaf(λ) [Baxter et
al. 2000] applies the update to the leaf of the principal variation found by
minimax search, so the learned values match the values the search uses.
Later methods such as TreeStrap [Veness et al. 2009] train on many nodes of
the search tree.

**TD versus evolution.** Pollack and Blair [1998] learned a competitive
backgammon evaluation with simple coevolutionary hill climbing. They argued
that much of TD-Gammon's success came from the game's dynamics rather than
from TD itself. Two direct comparisons came to different conclusions:
- **Small-board Go** [Runarsson & Lucas 2005]: TD self-play learned faster
  and in most cases reached a higher level than coevolution, given a
  well-chosen step size.
- **Othello** [Lucas & Runarsson 2006]: TD learned much faster, but
  properly tuned coevolution learned better strategies.

Hybrids that add TD learning inside coevolution beat either method alone
in Othello [Szubert et al. 2009]. Which method wins thus depends on the
game and the setup, which is why a controlled comparison for checkers is
worth making. We add a checkers comparison under
a frozen protocol, with equal budgets, held-out openings, multiple seeds
and a fixed external yardstick.

**Solved checkers.** Checkers is weakly solved: perfect play is a draw
[Schaeffer et al. 2007], building on Chinook, the first program to win a
human world championship title [Schaeffer et al. 1996]. Our aim is not to compete with such engines. It is to measure
what learning methods extract from a fixed budget of games. We use an
endgame database for 6-piece positions to measure endgame accuracy and,
separately, in the showcase agent.

## 3. Methods

The full protocol is in `PREREGISTRATION.md` (main-v1, frozen 2026-10-23).
We summarise it here.

### 3.1 Game, engine and search

American checkers (8×8, forced captures, men capture forward only, kings
move and capture in all directions). A game is a draw after 40 moves
without a capture or a man move, or after threefold repetition. Training
games are capped at 150 plies, and evaluation games at 200 plies (draw,
never adjudicated). The engine is written in Rust and called from Python.
Its pruned search is tested to return the exact minimax value, and its
network outputs match a Python reference to 1e-12. All players use
alpha-beta search at depth 4 in training, with capture and single-reply
extensions.

### 3.2 Evaluation networks

Inputs (36): the 32 playable squares from the side to move's point of view
(men ±1, kings ±1.3), plus the four piece counts divided by 12. The output
is tanh(2.5z), scaled to ±600 search units.
- **Linear:** 36 → 1, 37 parameters.
- **Skip:** 36 → 8 tanh hidden units → 1, plus direct input-to-output
  connections, 341 parameters. Like the Blondie24 network, it has a
  direct path from the inputs to the output. Unlike Blondie24, it has a
  single small hidden layer and no spatial preprocessing layer.
- **NEAT:** starts as the linear network. Mutations can add nodes
  (probability 0.15) and connections (0.35), but never delete them. In
  pilots, deletion disconnected input squares. NEAT networks are uncapped:
  final champions had 406–566 parameters, median 445.

Weights are initialised small (N(0, 0.1) for TD-Leaf, and as in the configs
for evolution) so that tanh does not saturate at the start. In early pilots,
large initial weights saturated 63–80% of positions and blocked learning.

### 3.3 Learners

**Evolution** (fixed-topology linear and skip, and NEAT; neat-python with
structural mutation disabled for the fixed topologies): population 96,
speciation, elitism 2, survival 0.2. Per genome per generation there are 14
games:
- 4 peer pairings;
- 2 hall-of-fame champions (archive of up to 30);
- anchor games against a random mover (1 pair) and a 1-ply material player
  (2 pairs).

Each pairing is played with both colours from the 32 training openings.
Fitness is shaped: any win beats any draw, which beats any loss, and draws
are ranked by material. A run lasts 1000 generations, which is 1,344,000
games.

**TD-Leaf(λ)** (self-play): λ = 0.7, constant learning rate 1e-3,
mini-batches of 28 games, 2 random opening plies after a training opening.
The update target is the value of the leaf of the principal variation from
the depth-4 search. The budget is 1,344,000 games, logged in "generations"
of 1,344 games for alignment with evolution.

Hyperparameters were set in pilots (seeds 0–2, excluded from the analysis)
and frozen. Neither learner was tuned against the test openings or the
expert evaluation.

### 3.4 Conditions, seeds and champions

There are five conditions: `evo_linear`, `evo_skip`, `evo_neat`,
`td_linear` and `td_skip`. Each has 10 seeds (100–109), for 50 runs in
total. The champion is the network at the end of training: evolution's
best-fitness genome of the last generation, or TD-Leaf's final weights.
There is no selection by probes, and the run is the unit of analysis.

### 3.5 Openings and data partitions

- **Training openings:** 32 frozen four-ply positions, used for training
  games only.
- **Ballots:** the 156 three-move ballots of the American Checkers
  Federation, split into two halves by a frozen hash (stratified by first
  move):
  - **dev** (78 ballots): used for monitoring during training only;
  - **test** (78 ballots): used once, by the final evaluation, after all 50
    runs finished and the evaluation and analysis code was committed.
- **Endgame set:** 2,000 critical 6-piece positions (seed 2026), with values
  from our own 6-piece database (pure rules).

### 3.6 Reference players

- **Expert:** a hand-crafted evaluation written before the main runs and
  never tuned against learned networks. It includes material (king 135,
  man 100), trading down when ahead, advancement, back rank and bridge,
  centre control, king centralisation, mobility, runaway men and endgame
  terms.
- **Basic:** a material-and-position evaluation, the engine's benchmark.

At depth 4 the expert scores 0.79 against the basic player on the dev
openings.

### 3.7 Endpoints and analysis

**Primary endpoint:** each champion's score against the expert at depth 4
on the 78 test ballots, playing both colours (156 games; win 1, draw ½,
loss 0).

Hypotheses:
- **H1a:** TD-linear > EVO-linear (one-sided).
- **H1b:** TD-skip > EVO-skip (one-sided).
- **H2:** EVO-NEAT ≠ EVO-skip (two-sided).
- **H3:** (TD-skip − TD-linear) − (EVO-skip − EVO-linear) > 0 (one-sided).

Each test is a Welch t-test on per-run scores. H3 uses the contrast's
standard error from the four cell variances, with Welch–Satterthwaite
degrees of freedom. The four tests are Holm-corrected at α = 0.05.
Robustness check: permutation tests with 100,000 resamples. No runs were
removed.

**Secondary analyses** (estimation only):
1. Depth transfer: each champion against the expert at equal depth 2, 4, 6
   and 8, with a per-run slope.
2. Round robin: all 50 champions plus the expert and basic players at
   depth 4, fitted with a Bradley–Terry model (Elo scale, expert = 0), with
   a bootstrap over openings.
3. 6-piece endgame move error at depth 4.
4. Learning curves.
5. Compute.
6. NEAT against its starting topology (linear).

## 4. Results

The final evaluation played 230,256 games on the test openings (evaluation
commit `9a17be3`). No match was incomplete.

### 4.1 Primary endpoint and confirmatory tests

Table 1 and Figure 1 give the final champions' scores against the expert on
the test openings.

| Condition | Mean | 95% CI |
|---|---|---|
| TD-Leaf, skip | 0.537 | [0.476, 0.598] |
| TD-Leaf, linear | 0.438 | [0.418, 0.458] |
| Evolution, linear | 0.195 | [0.143, 0.247] |
| Evolution, skip | 0.183 | [0.133, 0.233] |
| Evolution, NEAT | 0.075 | [0.034, 0.117] |

**Table 1.** Score against the expert at depth 4 on the test openings
(n = 10 runs per condition, 156 games per run).

![Primary endpoint](figures/fig_primary.png)
**Figure 1.** Primary endpoint. Small marks: individual runs. Large mark and
bar: condition mean and 95% CI.

| | Estimate | 95% CI | Hedges' g | t (df) | p | p (Holm) | Permutation p (Holm) |
|---|---|---|---|---|---|---|---|
| H1a TD-lin − EVO-lin | +0.243 | [0.189, 0.297] | 4.22 | 9.86 (11.6) | <0.0001 | <0.0001 | 0.0001 |
| H1b TD-skip − EVO-skip | +0.354 | [0.281, 0.428] | 4.34 | 10.14 (17.3) | <0.0001 | <0.0001 | <0.0001 |
| H2 NEAT − EVO-skip | −0.107 | [−0.168, −0.047] | −1.60 | −3.74 (17.4) | 0.0016 | 0.0031 | 0.0053 |
| H3 interaction | +0.111 | [0.024, 0.199] | 1.65 | 2.60 (28.3) | 0.0073 | 0.0073 | 0.0057 |

**Table 2.** Confirmatory tests. All four reject H0 after Holm correction.
The permutation tests reach the same decisions.

**H1 (learning method).** TD-Leaf beat evolution with both networks, by
large margins: +0.24 with the linear network and +0.35 with the skip
network. Every TD-Leaf run scored higher than every evolution run with the
same network (Fig. 1).

**H2 (topology evolution).** NEAT scored 0.11 lower than fixed-topology
evolution with the skip network. It also scored 0.12 lower than the linear
network it started from (secondary, CI −0.18 to −0.06, p = 0.0008), even
though its networks grew to a median of 445 parameters.

**H3 (capacity × method).** Adding the hidden layer helped TD-Leaf
(+0.10) but did nothing for evolution (−0.01). The difference, +0.11, is
the preregistered interaction.

### 4.2 Learning curves

All 50 runs learned. Every run passed the learning gate (score ≥ 0.9
against a random mover and ≥ 0.3 against the 1-ply material player, on the
dev openings) within its first 30 equivalent generations (Fig. 2).

TD-Leaf rose almost at once. Its score against the expert passed 0.45
within the first ~40,000 games:
- TD-linear then stayed flat at about 0.45.
- TD-skip kept improving slowly and passed 0.5 after about 0.8 M games.

Evolution improved slowly over the first ~0.4 M games and then levelled
off: about 0.25 for linear and skip, and about 0.11 for NEAT. Evolution's
spread across seeds was much larger than TD-Leaf's.

![Learning curves](figures/fig_learning.png)
**Figure 2.** Training-probe score against the expert at depth 4 on the dev
openings. Mean of 10 seeds (5-probe moving average), band ±1 SD.

### 4.3 Round-robin ratings

The depth-4 round robin among all 52 players (Fig. 3) gives the same order:
- TD-skip: +1 Elo (95% CI −6 to +8), even with the expert;
- TD-linear: −88;
- basic hand-crafted evaluation: −140;
- evolution linear: −221;
- evolution skip: −235;
- NEAT: −377.

Both TD-Leaf conditions rate above the basic hand-crafted evaluation. No
evolution condition does.

![Ratings](figures/fig_elo.png)
**Figure 3.** Bradley–Terry ratings (Elo scale, expert = 0) from the depth-4
round robin on the test openings, with 95% bootstrap intervals over
openings.

### 4.4 Depth transfer

All champions were trained at depth 4. When both players search deeper
(Fig. 4), evolved evaluators gain steadily against the expert. Per-ply
slopes:
- evolution linear: +0.026 (CI 0.017–0.034);
- evolution skip: +0.031;
- NEAT: +0.026.

TD-Leaf evaluators do not gain:
- TD-linear: −0.015 (CI −0.021 to −0.009);
- TD-skip: −0.005 (CI −0.013 to +0.003).

At depth 8 the gap between methods narrows from about 0.3 to about 0.2, but
it does not close.

![Depth transfer](figures/fig_depth.png)
**Figure 4.** Score against the expert when both players search to the same
depth. Condition means with 95% CIs.

### 4.5 Endgame accuracy

On 2,000 critical 6-piece positions at depth 4, every learned evaluator
chose a non-optimal move more often than both hand-crafted ones:

| Player | Error rate | 95% CI |
|---|---|---|
| Expert | 0.047 | – |
| Basic | 0.063 | – |
| TD-Leaf, skip | 0.071 | [0.068, 0.075] |
| TD-Leaf, linear | 0.074 | [0.072, 0.077] |
| Evolution, linear | 0.090 | [0.081, 0.098] |
| Evolution, skip | 0.104 | [0.087, 0.122] |
| Evolution, NEAT | 0.133 | [0.100, 0.167] |

**Table 3.** 6-piece endgame error rate at depth 4. Lower is better.

The method ranking matches the primary endpoint, but the margins are
smaller.

### 4.6 Compute

All runs used one laptop (Intel i9-9880H, 8 cores, 16 GB RAM). Median wall
time per run:

| Condition | Median hours per run |
|---|---|
| Evolution, linear | 1.6 |
| Evolution, skip | 2.5 |
| NEAT | 3.4 |
| TD-Leaf, linear | 2.5 |
| TD-Leaf, skip | 5.5 |

The 50 runs took about 155 hours in total.

TD-Leaf with the skip network was the slowest condition per game. All
methods searched a similar number of nodes per move in evaluation (about
640–730 at depth 4), so the differences in strength are not due to search
effort.

## 5. Exploratory: a showcase agent for human play

This section was preregistered as exploratory and is not part of the
confirmatory analysis.

**Choosing the network.** We chose the showcase network on the dev
openings only. The three TD-skip runs with the best late training-probe
scores each played the expert at depth 8, with both sides probing the
6-piece database (156 games each):

| Run | Score | Wins | Draws | Losses |
|---|---|---|---|---|
| s102 | 0.644 | 63 | 75 | 18 |
| s103 | 0.628 | 60 | 76 | 20 |
| s107 | 0.619 | 59 | 75 | 22 |

**Timed play.** At 1 s per move, both sides with the database, s102 scored
0.519 (W40 D82 L34) against the expert. That is even, because the network
evaluates about 20–40% fewer nodes per second. Both reach depth 10–11 in
one second.

**The app.** The agent runs in a local web app with two levels:
- Hard: 1 s per move plus the database;
- Master: 5 s per move plus the database.

Human volunteers, including a strong local player, played 8 complete games
at Hard, and the program won all 8. A further 9 games were abandoned. The
app allowed take-backs. These informal games are not analysed further.
**[TODO: study games under `paper/HUMAN_GAMES_PROTOCOL.md` (fixed
2026-11-19 before collection): at least 10 players and 30 counted games,
no take-backs, consent recorded. Table from
`experiments/human_summary.py`.]**

## 6. Discussion

**Why TD-Leaf wins at equal budget.** The difference is how much each game
teaches:
- **TD-Leaf** gets a correction at every position of every game, so all
  1.34 M games train one network directly.
- **Evolution** turns each game into one result. It spreads 14 games per
  generation over each of 96 genomes and ranks them with a noisy fitness
  score.

TD-Leaf therefore reaches its plateau within a few percent of the budget.
Evolution keeps improving for longer but levels off much lower.
Our result agrees with earlier findings that TD learns faster [Runarsson &
Lucas 2005; Lucas & Runarsson 2006]. In Othello, well-tuned coevolution
eventually learned better strategies than TD [Lucas & Runarsson 2006]. We
see no sign of that here: at this budget the evolution curves are flat for
the last half of training. Our TD-Leaf learns from self-play alone. That is
worth noting, because Baxter et al. [2000] attributed KnightCap's success
largely to playing on-line against varied opponents rather than to
self-play.

**Capacity.** The hidden layer pays off only when the learner can use it.
Under evolution, the 341-parameter network was no better than the
37-parameter one. Under TD-Leaf it added 0.10 and made the difference
between being below the expert and being even with it. Blondie24 used a much larger
network (about 5,000 weights) in a different setup, with pure coevolution
and evaluation against humans. Our result therefore does not contradict
it. It does suggest that, at a fixed game budget, gradient
signal rather than network size limits evolved checkers evaluators.

**NEAT.** Starting minimal and growing did not help. NEAT finished below
both fixed topologies, including the linear network it started from. One
likely reason is that structural innovation splits the population into
species and spreads an already small number of games per genome even
thinner. Our NEAT settings (add-only mutations, chosen to avoid
disconnecting inputs) are one configuration, and we do not claim NEAT
cannot work for checkers.

**Depth transfer.** Evolved evaluators gain as search deepens, while
TD-Leaf evaluators stay flat or lose a little. One explanation is that
TD-Leaf fits its values to the leaves of a depth-4 search, so its evaluation
is tuned to that horizon. Evolved evaluators are weaker in absolute terms
and benefit more when deeper search corrects their errors, as hand-crafted
evaluations do. This is exploratory and needs a direct test, for example
training TD-Leaf at several depths.

**Limitations.**
- **One yardstick.** The expert evaluation is our own. It was fixed before
  the main runs and never tuned against learned networks, but it is not an
  independent strong engine. Ratings against established programs would
  place the results on an external scale.
- **One budget, one depth, one setting per learner.** At a much larger
  budget the ranking could change. Hyperparameters came from short pilots,
  so a better-tuned evolution setup could narrow the gap. Given the size of
  the effects (g > 4) and the flat evolution curves, we think it is unlikely
  to reverse H1.
- **Fitness design.** Our evolution uses shaped fitness, a hall of fame and
  anchor opponents. Pure coevolution as in Blondie24 might behave
  differently.
- **Endgame values** follow pure rules, without the 40-move or repetition
  draws.
- **Human games** are anecdotal so far.

## 7. Conclusion

At an equal budget of 1.34 M games, with the same search, features and
networks, TD-Leaf(λ) self-play learned much stronger checkers evaluation
functions than evolution. Topology evolution with NEAT made things worse.
The extra capacity of a hidden layer helped only TD-Leaf. The best learned
evaluator plays even with a carefully hand-crafted one at equal depth.
Combined with deeper search and an endgame database, it was hard to beat in
our first human games. All results come from a protocol frozen before the
main runs, with one documented deviation that did not affect any result.

## References

- Baxter, J., Tridgell, A., & Weaver, L. (2000). Learning to play chess
  using temporal differences. *Machine Learning*, 40(3), 243–263.
  doi:10.1023/A:1007634325138
- Chellapilla, K., & Fogel, D. B. (1999). Evolving neural networks to play
  checkers without relying on expert knowledge. *IEEE Transactions on
  Neural Networks*, 10(6), 1382–1391. doi:10.1109/72.809083
- Chellapilla, K., & Fogel, D. B. (2001). Evolving an expert checkers
  playing program without using human expertise. *IEEE Transactions on
  Evolutionary Computation*, 5(4), 422–428. doi:10.1109/4235.942536
- Fogel, D. B. (2002). *Blondie24: Playing at the Edge of AI*. Morgan
  Kaufmann.
- Lucas, S. M., & Runarsson, T. P. (2006). Temporal difference learning
  versus co-evolution for acquiring Othello position evaluation. *IEEE
  Symposium on Computational Intelligence and Games*, 52–59.
- Pollack, J. B., & Blair, A. D. (1998). Co-evolution in the successful
  learning of backgammon strategy. *Machine Learning*, 32(3), 225–240.
- Runarsson, T. P., & Lucas, S. M. (2005). Coevolution versus self-play
  temporal difference learning for acquiring position evaluation in
  small-board Go. *IEEE Transactions on Evolutionary Computation*, 9(6),
  628–640.
- Samuel, A. L. (1959). Some studies in machine learning using the game of
  checkers. *IBM Journal of Research and Development*, 3(3), 210–229.
- Schaeffer, J., Lake, R., Lu, P., & Bryant, M. (1996). CHINOOK: The world
  man-machine checkers champion. *AI Magazine*, 17(1), 21–29.
  doi:10.1609/aimag.v17i1.1208
- Schaeffer, J., Burch, N., Björnsson, Y., Kishimoto, A., Müller, M., Lake,
  R., Lu, P., & Sutphen, S. (2007). Checkers is solved. *Science*,
  317(5844), 1518–1522.
- Stanley, K. O., & Miikkulainen, R. (2002). Evolving neural networks
  through augmenting topologies. *Evolutionary Computation*, 10(2), 99–127.
- Sutton, R. S. (1988). Learning to predict by the methods of temporal
  differences. *Machine Learning*, 3(1), 9–44.
- Szubert, M., Jaśkowski, W., & Krawiec, K. (2009). Coevolutionary temporal
  difference learning for Othello. *IEEE Symposium on Computational
  Intelligence and Games*, 104–111. doi:10.1109/CIG.2009.5286486
- Tesauro, G. (1995). Temporal difference learning and TD-Gammon.
  *Communications of the ACM*, 38(3), 58–68.
- Veness, J., Silver, D., Uther, W., & Blair, A. (2009). Bootstrapping from
  game tree search. *Advances in Neural Information Processing Systems 22*,
  1937–1945.

## Appendix A: Deviations and execution log

1. **Accidental test-ballot games with throwaway networks (2026-10-23),
   before any main-run champion existed.** A smoke test of the evaluation
   script played 3,360 games on the test ballots between six throwaway
   2-generation networks and the reference players. The output was deleted
   unread, and the guard was fixed (see `PREREGISTRATION.md`, Deviations).
2. **Interruptions.** The campaign was paused several times by the operator
   and resumed from per-generation checkpoints, as the protocol allows.
   Once, `td_skip_s109` stopped at generation ~785 because the disk was
   full (from unrelated files). Its checkpoint was intact, and it resumed
   from there. No run was restarted from scratch, and no run was excluded.

## Appendix B: Reproduction

- Training: `zsh experiments/main_runs.sh`.
- Evaluation: `python3 experiments/main_eval.py --split test`.
- Analysis: `python3 experiments/main_analysis.py runs/main_eval`.
- Figures: `python3 paper/make_figures.py`.
- Showcase: `python3 experiments/showcase_select.py ...` and
  `python3 play.py`.
- Preregistration tag: `prereg-main-v1`. **[TODO: OSF link, Zenodo DOI for
  code, champions and evaluation games.]**
