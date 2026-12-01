# Human games protocol (exploratory, fixed before collection)

Fixed 2026-11-19, before any study game was played. It belongs to the
exploratory part of the paper (PREREGISTRATION.md section 9) and makes no
confirmatory claim. Any later change is listed at the bottom with its date
and reason.

## Agent

`python3 play.py` at commit of this file: network `td_skip_s102` + 6-piece
endgame database. Levels: **Hard** (1 s per move, primary) and **Master**
(5 s per move, secondary). Easy and Medium games are not reported.

## Which games count

- Only **study games**: "Study game" ticked in the app, so take-backs are
  off, and the consent box ticked. The player confirms they are 18 or older.
- **Per player, the first two complete study games per level**, ideally one
  as Black and one as White. Further games are allowed for fun but are not
  counted, so no single player dominates the table.
- A game is complete when it ends by the rules (win, loss or draw) or by
  resignation (a loss for the human). Unfinished study games are not
  dropped silently: their number is reported.
- Players are identified by nickname only during collection. A player who
  uses two nicknames should say so. The released data replace nicknames with
  P01, P02, ...

## How many

- Target: **at least 10 different players and at least 30 counted games**.
- Stop: at **40 counted games or on 2026-12-20**, whichever comes first.
  Collection does not stop early because of good or bad results.
- Wanted: some players who self-report "club" strength or above. Strong
  players are encouraged to play Master too.

## What the paper reports

- Wins, draws and losses for the program at each level, overall and by
  self-reported strength band.
- The number of players, the number of unfinished games and the median game
  length.
- No Elo or significance test: there are too few games, and the players are
  not a random sample.
- The 18 games with moves played 2026-11-15/16, before this protocol
  (take-backs allowed, no consent recorded), are mentioned only as an
  informal pilot with a count. Their moves are not released.

Summary: `python3 experiments/human_summary.py` (applies the rules above).

## Changes

- 2026-12-01: Two different people used the nickname "Benjamin" (confirmed by
  the organiser). The second person's games (from 2026-12-01) count as a
  separate player (`SAME_NICKNAME` in `experiments/human_summary.py`).
- 2026-12-01: Collection ended once the minimum (10 players, 30 counted games)
  was reached: 11 players, 31 games. This is earlier than the stop rule above
  (40 games or 2026-12-20); the decision was about time, not results.
