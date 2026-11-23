# Finish plan: 2026-11-23 → 2026-12-06

Two weeks, three tracks. **You** = Biniam, **Me** = Claude. Tick boxes as we go.
Done already: training (50/50), final evaluation, analysis, figures,
showcase agent (s102), human-games protocol, release archive, arXiv LaTeX
(`paper/arxiv/`).

## Decisions needed from you (by Wed 11-25)

- [ ] **D1 Hosting:** a VPS account (recommended: Hetzner CX32, about €7/month,
      4 vCPU / 8 GB) or another provider you already use.
- [ ] **D2 Domain:** buy one (about $10/year) or use the free provider address
      at first.
- [ ] **D3 Human study on the website:** allow consented *ranked* website games
      to count under the human-games protocol (a dated protocol change made
      before any game is counted). Recommended: yes, it is the easiest way to
      reach 10 players / 30 games.
- [ ] **D4 Publish:** OK to push `best`, the tags and make the GitHub repo
      public.

---

## Week 1 (Mon 11-23 → Sun 11-29): paper out, site built

### Track A: arXiv v1
| Day | Who | Task |
|---|---|---|
| Mon–Tue | You | [ ] Create arXiv account; start a submission to get the endorsement code |
| Mon–Tue | You | [ ] Ask 1–3 people (cs.NE / cs.LG / cs.AI authors) to endorse |
| Mon–Wed | You | [ ] Read `paper/arxiv/main.pdf` end to end; send me any changes |
| Tue | Me  | [ ] Repo clean-up: README for the public repo (what it is, how to play, how to reproduce), remove stray files |
| after D4 | Me | [ ] Push `best` → merge to `master`, push tags `prereg-main-v1`, `release-v1` |
| after D4 | You | [ ] Make the GitHub repo public |
| Thu | You | [ ] (Optional) Zenodo: upload `runs/release/release-v1/`, send me the DOI |
| Thu | Me  | [ ] Apply your edits + DOI, rebuild `arxiv_upload.tar.gz` |
| Fri–Sat | You | [ ] Submit to arXiv (form text in `paper/arxiv/SUBMISSION.md`) once endorsed |

### Track B: website (build)
| Day | Who | Task |
|---|---|---|
| Tue–Wed | Me | [ ] Server app: accounts (nickname + password, 18+ box, research opt-in), games stored in SQLite |
| Wed–Thu | Me | [ ] Ranked games vs Easy/Medium/Hard/Master, server makes all AI moves; ladder unlocks |
| Thu–Fri | Me | [ ] Leaderboards (Glicko-2 for humans, AI levels as fixed anchors), Hall of Fame (beat Master), most wins, unbeaten run |
| Fri | Me | [ ] Game replay page + share link |
| Sat | Me | [ ] Privacy page and terms (short), rate limits, max concurrent games |
| Sat–Sun | Me | [ ] Tests; load test so the laptop/server limits are known |

### Track C: human games
| Day | Who | Task |
|---|---|---|
| any | You | [ ] Keep collecting study games locally with `python3 play.py` (tick Study + consent, same nickname, 2× Hard, strong players also 2× Master) |
| after D3 | Me | [ ] Record the protocol change in `paper/HUMAN_GAMES_PROTOCOL.md` *before* any website game is counted; extend `human_summary.py` to read website games |

---

## Week 2 (Mon 11-30 → Sun 12-06): site live, bots, players

### Track B: website (launch + bots)
| Day | Who | Task |
|---|---|---|
| Mon | You | [ ] Give me server access (SSH key) and domain DNS |
| Mon–Tue | Me | [ ] Deploy: engine build, endgame DB, HTTPS, automatic restart, nightly database backup |
| Tue | You | [ ] Play 3–5 test games on the live site, report problems |
| Tue–Thu | Me | [ ] Bot API: token per bot, position in PDN/FEN, move back within the time limit (Lichess-style); bot ladder on the 156 ACF ballots |
| Thu | Me | [ ] Example bot (~50 lines of Python) + "Bring your own AI" page |
| Fri | Me | [ ] Post-game "where did I go wrong" (engine + endgame DB) |
| Fri | Me | [ ] Add site link to repo README and to the paper (for v2) |

### Track C: launch and players
| Day | Who | Task |
|---|---|---|
| Wed–Sun | You | [ ] Invite players: strong local players, checkers clubs/groups, friends; post on social media and checkers forums |
| Wed–Sun | You | [ ] Share the bot API with programmer friends / communities |
| Sun | Me | [ ] Run `human_summary.py`: progress vs target (10 players, 30 games) |

### Track A: arXiv
| Day | Who | Task |
|---|---|---|
| Mon–Tue | — | [ ] arXiv moderation (1–2 working days), paper appears with an arXiv ID |
| when live | Me | [ ] Add the arXiv ID to README and `CITATION.cff` |

---

## After the two weeks (not in scope, dates fixed by the protocol)

- Human-games collection stops at 40 counted games or **2026-12-20**.
- Then: Me fills the Section 5 table, You submit **arXiv v2** (human games,
  Zenodo DOI, site link).
- Optional later: AI in the browser (WebAssembly), daily challenge, monthly
  bot tournament, journal/conference submission.

## Risks
- **Endorsement delay:** the only thing that can block v1. Ask several people
  on day 1.
- **Server load:** a Master move uses one CPU core for 5 s; limit concurrent
  ranked games and queue the rest.
- **Too few human games by 12-20:** the paper reports what was collected; the
  protocol forbids extending quietly, so any change is dated and stated.
