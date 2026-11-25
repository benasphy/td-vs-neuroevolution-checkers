"""Analysis of the exploratory robustness checks (paper/REVISION_PLAN.md, B1-B4).

NOT preregistered. Reads ``runs/robustness/*/games.jsonl`` (from
``robustness_eval.py``) and the frozen test games in ``runs/main_eval``;
writes ``runs/robustness/report.md`` and ``results.json``.

    python3 experiments/robustness_analysis.py

B1 popsample  random final-population genomes vs the chosen champion (dev)
B2 devcap     dev scores under the 150-ply (training) and 200-ply (test) caps
B3 newset     champions on 100 new random openings
B4 bootstrap  two-way bootstrap (runs x openings) of the confirmatory
              contrasts on the test games, and paired-by-opening differences
"""

from __future__ import annotations

import gzip
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.main_analysis import interaction, welch  # noqa: E402
from experiments.main_eval import CONDITIONS, read_jsonl  # noqa: E402

ROOT = Path("runs/robustness")
MAIN = Path("runs/main_eval/games.jsonl")
CONTRASTS = {
    "H1a": {"td_linear": 1, "evo_linear": -1},
    "H1b": {"td_skip": 1, "evo_skip": -1},
    "H2": {"evo_neat": 1, "evo_skip": -1},
    "H3": {"td_skip": 1, "td_linear": -1, "evo_skip": -1, "evo_linear": 1},
}
BOOT = 10_000


def vs_expert(rows, cap=None):
    """{player: {opening: [scores]}} for games against the expert.

    ``cap`` rescoring: games longer than ``cap`` plies count as draws."""
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["depth"] != 4 or "expert" not in (r["a"], r["b"]):
            continue
        player = r["b"] if r["a"] == "expert" else r["a"]
        s = r["score_a"] if r["a"] == player else 1.0 - r["score_a"]
        if cap is not None and r["plies"] > cap:
            s = 0.5
        out[player][r["opening_id"]].append(s)
    return out


def player_means(table) -> dict:
    return {p: float(np.mean([s for v in ops.values() for s in v])) for p, ops in table.items()}


def condition_of(name: str) -> str:
    return next(c for c in CONDITIONS if name.startswith(c + "_s"))


def by_condition(means: dict) -> dict:
    cells = defaultdict(list)
    for name, m in sorted(means.items()):
        if name in ("basic", "expert"):
            continue
        cells[condition_of(name)].append(m)
    return dict(cells)


def ci_mean(x):
    from scipy import stats
    x = np.asarray(x, float)
    half = stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return float(x.mean()), [float(x.mean() - half), float(x.mean() + half)]


def tests(cells) -> dict:
    return {"H1a": welch(cells["td_linear"], cells["evo_linear"], "greater"),
            "H1b": welch(cells["td_skip"], cells["evo_skip"], "greater"),
            "H2": welch(cells["evo_neat"], cells["evo_skip"], "two-sided"),
            "H3": interaction(cells)}


def fmt_tests(t) -> list[str]:
    lines = ["| | Estimate | 95% CI | t (df) | p |", "|---|---|---|---|---|"]
    for h, r in t.items():
        lines.append(f"| {h} | {r['estimate']:+.3f} | [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]"
                     f" | {r['t']:.2f} ({r['df']:.1f}) | {r['p']:.4f} |")
    return lines


def cond_table(cells, extra=None) -> list[str]:
    lines = ["| Condition | n | Mean | 95% CI |", "|---|---|---|---|"]
    for c in CONDITIONS:
        if c in cells:
            m, ci = ci_mean(cells[c])
            lines.append(f"| {c} | {len(cells[c])} | {m:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] |")
    for name, v in (extra or {}).items():
        lines.append(f"| {name} | 1 | {v:.3f} | |")
    return lines


# --------------------------------------------------------------------------- B2
def devcap(report, results):
    rows = read_jsonl(ROOT / "devcap/games.jsonl")
    if not rows:
        return
    res = {}
    lines = ["## B2 Dev ballots: 150-ply cap (training probes) vs 200-ply cap (test)", "",
             "| Condition | dev, cap 150 | dev, cap 200 | games > 150 plies |",
             "|---|---|---|---|"]
    long_share = defaultdict(list)
    for r in rows:
        p = r["b"] if r["a"] == "expert" else r["a"]
        long_share[condition_of(p)].append(r["plies"] > 150)
    c150 = by_condition(player_means(vs_expert(rows, cap=150)))
    c200 = by_condition(player_means(vs_expert(rows)))
    for c in (c for c in CONDITIONS if c in c150):
        a, b = float(np.mean(c150[c])), float(np.mean(c200[c]))
        share = float(np.mean(long_share[c]))
        res[c] = {"cap150": a, "cap200": b, "share_over_150": share}
        lines.append(f"| {c} | {a:.3f} | {b:.3f} | {share:.0%} |")
    report += lines + [""]
    results["devcap"] = res


# --------------------------------------------------------------------------- B3
def newset(report, results):
    rows = read_jsonl(ROOT / "newset/games.jsonl")
    if not rows:
        return
    manifest = json.loads((ROOT / "newset/manifest.json").read_text())
    means = player_means(vs_expert(rows))
    cells = by_condition(means)
    t = tests(cells)
    sub = {}
    for plies in (6, 12):
        sel = [r for r in rows if r["opening_id"].startswith(f"new{plies}_")]
        sub[plies] = by_condition(player_means(vs_expert(sel)))
    results["newset"] = {"openings": len(manifest["openings"]), "games": len(rows),
                         "cells": cells, "basic": means.get("basic"), "tests": t,
                         "by_plies": {k: {c: float(np.mean(v)) for c, v in s.items()}
                                      for k, s in sub.items()}}
    report += [f"## B3 New opening set ({len(manifest['openings'])} openings, "
               f"{len(rows)} games, vs expert, depth 4, cap 200)", ""]
    report += cond_table(cells, {"basic evaluation": means["basic"]} if "basic" in means
                         else None)
    report += ["", "By opening length (mean over runs):", "",
               "| Condition | 6 random plies | 12 random plies |", "|---|---|---|"]
    report += [f"| {c} | {np.mean(sub[6][c]):.3f} | {np.mean(sub[12][c]):.3f} |"
               for c in CONDITIONS]
    report += ["", "Same tests as the confirmatory analysis (exploratory here):", ""]
    report += fmt_tests(t) + [""]


# --------------------------------------------------------------------------- B1
def popsample(report, results):
    rows = read_jsonl(ROOT / "popsample/games.jsonl")
    dev = read_jsonl(ROOT / "devcap/games.jsonl")
    if not rows or not dev:
        return
    champ = player_means(vs_expert(dev))
    pop = player_means(vs_expert(rows))
    by_run = defaultdict(list)
    for name, m in pop.items():
        by_run[name.rsplit("_g", 1)[0]].append(m)
    # Is the champion itself (an elite) among the sampled genomes?
    champ_keys = {}
    for run in by_run:
        with gzip.open(Path("runs/main") / run / "latest_champion.pkl.gz", "rb") as f:
            champ_keys[run] = pickle.load(f).key
    sampled_champ = sum(f"{run}_g{k}" in pop for run, k in champ_keys.items())
    res, lines = {}, [
        "## B1 Champion choice: 10 random final-population genomes per evolution run",
        "", "Dev ballots, vs expert, depth 4, cap 200. Champion = the preregistered "
        "best-fitness genome.", "",
        "| Condition | champion (mean) | population mean | population best | "
        "runs where champion > pop. median | best pop. genome, max over runs |",
        "|---|---|---|---|---|---|"]
    for c in CONDITIONS:
        runs = sorted(r for r in by_run if r.startswith(c + "_s"))
        if not runs:
            continue
        ch = [champ[r] for r in runs]
        pm = [float(np.mean(by_run[r])) for r in runs]
        pb = [float(np.max(by_run[r])) for r in runs]
        above = sum(champ[r] > np.median(by_run[r]) for r in runs)
        res[c] = {"champion": float(np.mean(ch)), "pop_mean": float(np.mean(pm)),
                  "pop_best": float(np.mean(pb)), "champion_above_median": int(above),
                  "runs": len(runs), "max_single_genome": float(max(pb)),
                  "per_run": {r: {"champion": champ[r], "pop": by_run[r]} for r in runs}}
        lines.append(f"| {c} | {np.mean(ch):.3f} | {np.mean(pm):.3f} | {np.mean(pb):.3f} | "
                     f"{above}/{len(runs)} | {max(pb):.3f} |")
    td = {c: float(np.mean([champ[n] for n in champ if n.startswith(c + "_s")]))
          for c in ("td_linear", "td_skip")}
    lines += ["", f"TD on the same dev games: td_linear {td['td_linear']:.3f}, "
              f"td_skip {td['td_skip']:.3f}.",
              f"Champion itself among the sampled genomes in {sampled_champ} of "
              f"{len(by_run)} runs.", ""]
    results["popsample"] = res | {"td_dev": td, "champion_sampled": sampled_champ}
    report += lines


# --------------------------------------------------------------------------- B4
def bootstrap(report, results):
    rows = read_jsonl(MAIN)
    table = vs_expert([r for r in rows if r["a"] != "basic" and r["b"] != "basic"])
    openings = sorted({o for v in table.values() for o in v})
    runs = {c: sorted(p for p in table if p != "basic" and condition_of(p) == c)
            for c in CONDITIONS}
    # score[c] : runs x openings (mean of the two colours)
    score = {c: np.array([[np.mean(table[r][o]) for o in openings] for r in runs[c]])
             for c in CONDITIONS}
    rng = np.random.default_rng(20261125)
    n_op = len(openings)
    est = {h: sum(s * score[c].mean() for c, s in w.items()) for h, w in CONTRASTS.items()}
    boots = {h: np.empty(BOOT) for h in CONTRASTS}
    op_only = {h: np.empty(BOOT) for h in CONTRASTS}
    for b in range(BOOT):
        ops = rng.integers(0, n_op, n_op)
        means, means_op = {}, {}
        for c in CONDITIONS:
            rr = rng.integers(0, score[c].shape[0], score[c].shape[0])
            means[c] = score[c][np.ix_(rr, ops)].mean()
            means_op[c] = score[c][:, ops].mean()
        for h, w in CONTRASTS.items():
            boots[h][b] = sum(s * means[c] for c, s in w.items())
            op_only[h][b] = sum(s * means_op[c] for c, s in w.items())
    res = {}
    lines = ["## B4 Two-way bootstrap on the test games (runs and openings resampled)", "",
             f"{BOOT:,} resamples; openings resampled jointly across conditions (paired), "
             "runs within condition.", "",
             "| | Estimate | 95% CI, two-way | share <= 0 | 95% CI, openings only |",
             "|---|---|---|---|---|"]
    for h in CONTRASTS:
        lo, hi = np.percentile(boots[h], [2.5, 97.5])
        olo, ohi = np.percentile(op_only[h], [2.5, 97.5])
        le0 = float(np.mean(boots[h] <= 0)) if h != "H2" else float(np.mean(boots[h] >= 0))
        res[h] = {"estimate": float(est[h]), "ci95_two_way": [float(lo), float(hi)],
                  "share_wrong_sign": le0, "ci95_openings_only": [float(olo), float(ohi)]}
        lines.append(f"| {h} | {est[h]:+.3f} | [{lo:.3f}, {hi:.3f}] | {le0:.4f} | "
                     f"[{olo:.3f}, {ohi:.3f}] |")
    lines += ["", "(For H2 the 'share' column is the share >= 0.)", "",
              "Paired by opening (mean over the 10 runs per condition, both colours):", "",
              "| Comparison | openings where first is better | equal | worse |",
              "|---|---|---|---|"]
    paired = {}
    for a, b in (("td_linear", "evo_linear"), ("td_skip", "evo_skip"),
                 ("td_skip", "evo_linear"), ("td_linear", "evo_skip")):
        d = score[a].mean(0) - score[b].mean(0)
        better, eq, worse = int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())
        paired[f"{a}-{b}"] = {"better": better, "equal": eq, "worse": worse,
                              "min_diff": float(d.min())}
        lines.append(f"| {a} vs {b} | {better} | {eq} | {worse} |")
    lines.append("")
    results["bootstrap"] = res | {"paired_by_opening": paired, "openings": n_op}
    report += lines


# --------------------------------------------------------------------------- C
def exploratory(report, results):
    rows = read_jsonl(ROOT / "exploratory/games.jsonl")
    if not rows:
        return
    runs = player_means(vs_expert(rows))
    main = player_means(vs_expert(read_jsonl(MAIN)))
    sets = defaultdict(dict)
    for name, m in runs.items():
        cond, _, seed = name.rpartition("_s")
        sets[cond][int(seed)] = m
    lines = ["## C Exploratory evolution runs (test ballots, vs expert, depth 4)", "",
             "| Set | runs | mean | main evo_skip, same seeds | difference (paired) |",
             "|---|---|---|---|---|"]
    res = {}
    for cond, by_seed in sorted(sets.items()):
        seeds = sorted(by_seed)
        new = np.array([by_seed[s] for s in seeds])
        ref = np.array([main[f"evo_skip_s{s}"] for s in seeds])
        res[cond] = {"seeds": seeds, "scores": new.tolist(), "main_same_seeds": ref.tolist()}
        lines.append(f"| {cond} | {len(seeds)} | {new.mean():.3f} | {ref.mean():.3f} | "
                     f"{(new - ref).mean():+.3f} |")
    td = [m for n, m in main.items() if n.startswith("td_skip_s")]
    lines += ["", f"For scale: td_skip mean {np.mean(td):.3f} (10 runs).", ""]
    results["exploratory"] = res
    report += lines


# --------------------------------------------------------------------------- D
def cake(report, results):
    path = Path("runs/external_cake/games.jsonl")
    rows = read_jsonl(path)
    if not rows:
        return
    # Cake deepens in odd steps (1, 3, 5, ...) and stops at the first step >= the
    # requested depth, so requested depths 2 and 3 are the same search: report 1, 3.
    groups = ("expert", "basic") + CONDITIONS
    lines = ["## D External engine: Cake 1.22, book off (dev ballots, our depth 4)", "",
             "Cake searches odd nominal depths only (plus its own extensions); requested "
             "depth 2 equals depth 3, so only 1 and 3 are shown.", "",
             "| Player | n | vs Cake d1 | 95% CI | W-D-L | vs Cake d3 | 95% CI | W-D-L |",
             "|---|---|---|---|---|---|---|---|"]
    res = {}
    for g in groups:
        cells = []
        for d in (1, 3):
            sel = [r for r in rows if r["condition"] == g and r["cake_depth"] == d]
            per = defaultdict(list)
            for r in sel:
                per[r["player"]].append(r["score"])
            pm = [float(np.mean(v)) for v in per.values()]
            w = sum(r["score"] == 1 for r in sel)
            dr = sum(r["score"] == 0.5 for r in sel)
            if len(pm) > 1:
                m, ci = ci_mean(pm)
                ci_s = f"[{ci[0]:.3f}, {ci[1]:.3f}]"
            else:
                m, ci, ci_s = pm[0], None, ""
            cells.append((m, ci_s, f"{w}-{dr}-{len(sel) - w - dr}", len(pm)))
            res.setdefault(g, {})[f"d{d}"] = {"mean": m, "ci95": ci, "runs": pm,
                                               "wdl": [w, dr, len(sel) - w - dr]}
        lines.append(f"| {g} | {cells[0][3]} | " + " | ".join(
            f"{m:.3f} | {ci} | {wdl}" for m, ci, wdl, _ in cells) + " |")
    lines.append("")
    results["cake"] = res
    report += lines


def main() -> int:
    report = ["# Robustness checks (exploratory, NOT preregistered)", "",
              "Requested by reviewers; specified in paper/REVISION_PLAN.md (B1-B4) on "
              "2026-11-25, after the main results.", ""]
    results = {}
    for part in (devcap, newset, popsample, bootstrap, exploratory, cake):
        part(report, results)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "report.md").write_text("\n".join(report) + "\n")
    (ROOT / "results.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
