"""Preregistered analysis of the main evaluation (PREREGISTRATION.md, main-v1).

    python3 experiments/main_analysis.py runs/main_eval     # writes report.md, results.json

Reads ``games.jsonl``, ``endgame.jsonl`` and ``manifest.json`` written by
``experiments/main_eval.py``. Unit of analysis: one run (seed).

Confirmatory family (Holm, alpha 0.05), each on the per-run primary score
(champion vs expert, depth 4):
  H1a td_linear > evo_linear   (Welch t, one-sided)
  H1b td_skip   > evo_skip     (Welch t, one-sided)
  H2  evo_neat != evo_skip     (Welch t, two-sided)
  H3  (td_skip - td_linear) - (evo_skip - evo_linear) > 0
      (contrast t with Welch-Satterthwaite df, one-sided)
Robustness: permutation tests with 100,000 resamples (H3: residuals of the
additive method + architecture model are permuted).

Secondary estimates (95% CIs, no correction): depth slopes, Bradley-Terry
ratings from the round robin (bootstrap over openings), endgame error rates,
NEAT vs linear.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.main_eval import (CONDITIONS, PRIMARY_DEPTH, REFERENCES,  # noqa: E402
                                   SWEEP_DEPTHS, read_jsonl)

ALPHA = 0.05
PERMUTATIONS = 100_000
BOOTSTRAP = 1000
SEED = 20261023


# --------------------------------------------------------------------- stats
def hedges_g(x, y) -> float:
    nx, ny = len(x), len(y)
    sp = math.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1))
                   / (nx + ny - 2))
    if sp == 0:
        return math.nan
    return (np.mean(x) - np.mean(y)) / sp * (1 - 3 / (4 * (nx + ny) - 9))


def welch(x, y, alternative: str) -> dict:
    """Welch t-test of mean(x) - mean(y); 95% CI is always two-sided."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    vx, vy = np.var(x, ddof=1) / len(x), np.var(y, ddof=1) / len(y)
    se = math.sqrt(vx + vy)
    diff = float(np.mean(x) - np.mean(y))
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1)) if se else math.inf
    return _t_result(diff, se, df, alternative) | {"g": float(hedges_g(x, y))}


def interaction(cells: dict) -> dict:
    """Contrast (td_skip - td_linear) - (evo_skip - evo_linear), one-sided > 0."""
    sign = {"td_skip": 1, "td_linear": -1, "evo_skip": -1, "evo_linear": 1}
    est = sum(s * np.mean(cells[c]) for c, s in sign.items())
    parts = [np.var(cells[c], ddof=1) / len(cells[c]) for c in sign]
    se = math.sqrt(sum(parts))
    df = (sum(parts) ** 2 / sum(p ** 2 / (len(cells[c]) - 1) for p, c in zip(parts, sign))
          if se else math.inf)
    pooled = math.sqrt(sum((len(cells[c]) - 1) * np.var(cells[c], ddof=1) for c in sign)
                       / sum(len(cells[c]) - 1 for c in sign))
    return _t_result(float(est), se, df, "greater") | {
        "g": float(est / pooled) if pooled else math.nan}


def _t_result(diff, se, df, alternative) -> dict:
    if se == 0:
        p = 0.0 if (diff > 0 if alternative == "greater" else diff != 0) else 1.0
        return {"estimate": diff, "se": 0.0, "df": df, "t": math.copysign(math.inf, diff),
                "p": p, "ci95": [diff, diff]}
    t = diff / se
    p = (stats.t.sf(t, df) if alternative == "greater"
         else 2 * stats.t.sf(abs(t), df))
    half = stats.t.ppf(0.975, df) * se
    return {"estimate": diff, "se": se, "df": float(df), "t": float(t), "p": float(p),
            "ci95": [diff - half, diff + half]}


def holm(pvalues: dict) -> dict:
    """Holm-adjusted p-values (step-down, monotone)."""
    order = sorted(pvalues, key=pvalues.get)
    m, running, out = len(order), 0.0, {}
    for i, name in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[name]))
        out[name] = running
    return out


def permutation_two_sample(x, y, alternative, rng, n=PERMUTATIONS) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    pooled = np.concatenate([x, y])
    observed = x.mean() - y.mean()
    perms = rng.permuted(np.tile(pooled, (n, 1)), axis=1)
    diffs = perms[:, :len(x)].mean(1) - perms[:, len(x):].mean(1)
    hits = diffs >= observed - 1e-12 if alternative == "greater" else \
        np.abs(diffs) >= abs(observed) - 1e-12
    return float((hits.sum() + 1) / (n + 1))


def permutation_interaction(cells, rng, n=PERMUTATIONS) -> float:
    """Permute residuals of the additive model (method + architecture)."""
    names = ["evo_linear", "evo_skip", "td_linear", "td_skip"]
    y = np.concatenate([cells[c] for c in names])
    lab = np.concatenate([[i] * len(cells[c]) for i, c in enumerate(names)])
    method, arch = lab // 2, lab % 2
    X = np.column_stack([np.ones_like(y), method, arch])
    fitted = X @ np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - fitted

    def contrast(values):
        means = np.array([values[lab == i].mean() for i in range(4)])
        return (means[3] - means[2]) - (means[1] - means[0])

    observed = contrast(y)
    perms = rng.permuted(np.tile(resid, (n, 1)), axis=1) + fitted
    sims = np.array([contrast(row) for row in perms])
    return float(((sims >= observed - 1e-12).sum() + 1) / (n + 1))


def t_interval(values) -> dict:
    values = np.asarray(values, float)
    m = float(values.mean())
    if len(values) < 2:
        return {"mean": m, "ci95": [math.nan, math.nan], "n": len(values)}
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values))
    return {"mean": m, "ci95": [m - half, m + half], "n": len(values)}


def tally(games, players):
    """(score matrix S[i, j] = points of i against j, game counts N)."""
    idx = {p: i for i, p in enumerate(players)}
    S = np.zeros((len(players), len(players)))
    N = np.zeros_like(S)
    for a, b, s in games:
        i, j = idx[a], idx[b]
        S[i, j] += s
        S[j, i] += 1 - s
        N[i, j] += 1
        N[j, i] += 1
    return S, N


def bradley_terry(S, N, players, anchor="expert", prior=0.5, iters=2000):
    """Elo-scale ratings (anchor = 0) by the MM algorithm; draws count as half
    wins. Each player also gets ``prior`` virtual draws against the anchor so
    all-loss or all-win players stay finite."""
    idx = {p: i for i, p in enumerate(players)}
    k = len(players)
    wins = S.sum(1).astype(float)
    n = N.astype(float).copy()
    z = idx[anchor]
    for i in range(k):
        if i != z:
            wins[i] += prior / 2
            wins[z] += prior / 2
            n[i, z] += prior
            n[z, i] += prior
    p = np.ones(k)
    for _ in range(iters):
        denom = (n / (p[:, None] + p[None, :])).sum(1)
        new = wins / denom
        new /= np.exp(np.mean(np.log(new)))
        if np.max(np.abs(new - p)) < 1e-12:
            p = new
            break
        p = new
    return {pl: float(400 * math.log10(p[idx[pl]] / p[z])) for pl in players}


# ------------------------------------------------------------------ analysis
def load(eval_dir: Path):
    manifest = json.loads((eval_dir / "manifest.json").read_text())
    games = read_jsonl(eval_dir / "games.jsonl")
    endgame = read_jsonl(eval_dir / "endgame.jsonl")
    return manifest, games, endgame


def match_scores(games) -> dict:
    """(a, b, depth) -> list of a's scores."""
    out = defaultdict(list)
    for g in games:
        out[(g["a"], g["b"], g["depth"])].append(g["score_a"])
    return out


def score_vs(scores, name, opponent, depth):
    if (name, opponent, depth) in scores:
        return float(np.mean(scores[(name, opponent, depth)]))
    if (opponent, name, depth) in scores:
        return 1.0 - float(np.mean(scores[(opponent, name, depth)]))
    return None


def analyse(manifest, games, endgame) -> dict:
    rng = np.random.default_rng(SEED)
    champs = manifest["champions"]
    scores = match_scores(games)
    n_openings = len(manifest["openings"])
    expected_games = 2 * n_openings
    incomplete = sorted(f"{k[0]} vs {k[1]} d{k[2]}" for k, v in scores.items()
                        if len(v) != expected_games)

    primary = {c["name"]: score_vs(scores, c["name"], "expert", PRIMARY_DEPTH) for c in champs}
    cells = {cond: np.array([primary[c["name"]] for c in champs
                             if c["condition"] == cond and primary[c["name"]] is not None])
             for cond in CONDITIONS}
    result = {"manifest": {k: manifest[k] for k in ("eval_version", "split", "git")},
              "games": len(games), "incomplete_matches": incomplete,
              "primary_scores": primary,
              "conditions": {c: t_interval(v) for c, v in cells.items() if len(v)}}

    tests = {}
    ok = all(len(cells[c]) >= 2 for c in CONDITIONS)
    if ok:
        tests["H1a"] = welch(cells["td_linear"], cells["evo_linear"], "greater")
        tests["H1b"] = welch(cells["td_skip"], cells["evo_skip"], "greater")
        tests["H2"] = welch(cells["evo_neat"], cells["evo_skip"], "two-sided")
        tests["H3"] = interaction(cells)
        adjusted = holm({h: t["p"] for h, t in tests.items()})
        perm = {
            "H1a": permutation_two_sample(cells["td_linear"], cells["evo_linear"], "greater", rng),
            "H1b": permutation_two_sample(cells["td_skip"], cells["evo_skip"], "greater", rng),
            "H2": permutation_two_sample(cells["evo_neat"], cells["evo_skip"], "two-sided", rng),
            "H3": permutation_interaction(cells, rng),
        }
        perm_adj = holm(perm)
        for h, t in tests.items():
            t.update({"p_holm": adjusted[h], "reject": adjusted[h] < ALPHA,
                      "p_perm": perm[h], "p_perm_holm": perm_adj[h],
                      "perm_agrees": (perm_adj[h] < ALPHA) == (adjusted[h] < ALPHA)})
    result["confirmatory"] = tests

    # Secondary 1: depth sweep and per-run slopes.
    depths = sorted((PRIMARY_DEPTH,) + tuple(SWEEP_DEPTHS))
    sweep, slopes = {}, defaultdict(list)
    for c in champs:
        row = {d: score_vs(scores, c["name"], "expert", d) for d in depths}
        sweep[c["name"]] = row
        if all(v is not None for v in row.values()):
            slopes[c["condition"]].append(float(np.polyfit(depths, [row[d] for d in depths], 1)[0]))
    result["depth"] = {
        "by_condition": {cond: {d: t_interval([sweep[c["name"]][d] for c in champs
                                               if c["condition"] == cond
                                               and sweep[c["name"]][d] is not None])
                                for d in depths}
                         for cond in CONDITIONS if any(c["condition"] == cond for c in champs)},
        "slope_per_ply": {cond: t_interval(v) for cond, v in slopes.items()}}

    # Secondary 2: round-robin ratings with bootstrap over openings.
    players = [c["name"] for c in champs] + list(REFERENCES)
    rr = [g for g in games if g["depth"] == PRIMARY_DEPTH]
    have = {g["a"] for g in rr} | {g["b"] for g in rr}
    if set(players) <= have:
        point = bradley_terry(*tally([(g["a"], g["b"], g["score_a"]) for g in rr], players),
                              players)
        by_open = defaultdict(list)
        for g in rr:
            by_open[g["opening_id"]].append((g["a"], g["b"], g["score_a"]))
        open_ids = sorted(by_open)
        per_open = [tally(by_open[o], players) for o in open_ids]
        S_all = np.stack([s for s, _ in per_open])
        N_all = np.stack([n for _, n in per_open])
        boots = defaultdict(list)
        for _ in range(BOOTSTRAP):
            pick = rng.choice(len(open_ids), len(open_ids))
            ratings = bradley_terry(S_all[pick].sum(0), N_all[pick].sum(0), players, iters=500)
            for pl, v in ratings.items():
                boots[pl].append(v)
        cond_boot = {cond: [float(np.mean([boots[c["name"]][b] for c in champs
                                           if c["condition"] == cond]))
                            for b in range(BOOTSTRAP)]
                     for cond in CONDITIONS if any(c["condition"] == cond for c in champs)}
        result["ratings"] = {
            "players": {pl: {"elo": point[pl],
                             "ci95": [float(np.percentile(boots[pl], 2.5)),
                                      float(np.percentile(boots[pl], 97.5))]}
                        for pl in players},
            "conditions": {cond: {"elo": float(np.mean([point[c["name"]] for c in champs
                                                        if c["condition"] == cond])),
                                  "ci95": [float(np.percentile(v, 2.5)),
                                           float(np.percentile(v, 97.5))]}
                           for cond, v in cond_boot.items()},
            "anchor": "expert", "bootstrap": BOOTSTRAP}

    # Secondary 3: endgame accuracy.
    eg = {r["player"]: r for r in endgame}
    result["endgame"] = {
        "references": {r: eg[r]["error_rate"] for r in REFERENCES if r in eg},
        "by_condition": {cond: t_interval([eg[c["name"]]["error_rate"] for c in champs
                                           if c["condition"] == cond and c["name"] in eg])
                         for cond in CONDITIONS
                         if any(c["condition"] == cond and c["name"] in eg for c in champs)}}

    # Secondary 6: NEAT vs its starting topology (linear).
    if len(cells["evo_neat"]) >= 2 and len(cells["evo_linear"]) >= 2:
        result["neat_vs_linear"] = welch(cells["evo_neat"], cells["evo_linear"], "two-sided")
    return result


# -------------------------------------------------------------------- report
def _ci(d):
    return f"[{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"


def report(r: dict) -> str:
    lines = [f"# Main evaluation report ({r['manifest']['split']} split)", "",
             f"Evaluation {r['manifest']['eval_version']}, commit "
             f"`{r['manifest']['git']['commit'][:10]}`, {r['games']} games."]
    if r["incomplete_matches"]:
        lines += ["", f"**Incomplete matches: {len(r['incomplete_matches'])}** "
                  "(results are provisional)."]
    lines += ["", "## Primary endpoint: score vs expert, depth 4", "",
              "| Condition | n | Mean | 95% CI |", "|---|---|---|---|"]
    for c, d in r["conditions"].items():
        lines.append(f"| {c} | {d['n']} | {d['mean']:.3f} | {_ci(d)} |")
    if r["confirmatory"]:
        lines += ["", "## Confirmatory tests (Holm over H1a, H1b, H2, H3)", "",
                  "| | Estimate | 95% CI | g | t (df) | p | p Holm | Reject H0 | "
                  "p perm (Holm) |", "|---|---|---|---|---|---|---|---|---|"]
        for h, t in r["confirmatory"].items():
            lines.append(
                f"| {h} | {t['estimate']:+.3f} | {_ci(t)} | {t['g']:.2f} | "
                f"{t['t']:.2f} ({t['df']:.1f}) | {t['p']:.4f} | {t['p_holm']:.4f} | "
                f"{'yes' if t['reject'] else 'no'} | {t['p_perm']:.4f} ({t['p_perm_holm']:.4f})"
                + ("" if t["perm_agrees"] else " **disagrees**") + " |")
    if r.get("depth"):
        depths = sorted({int(d) for v in r["depth"]["by_condition"].values() for d in v})
        lines += ["", "## Depth transfer: score vs expert at equal depth", "",
                  "| Condition | " + " | ".join(f"d{d}" for d in depths) + " | Slope / ply |",
                  "|---|" + "---|" * (len(depths) + 1)]
        for cond, row in r["depth"]["by_condition"].items():
            slope = r["depth"]["slope_per_ply"].get(cond)
            cells = " | ".join(f"{row[d]['mean']:.3f}" if row[d]["n"] else "-" for d in depths)
            tail = f"{slope['mean']:+.4f} {_ci(slope)}" if slope else "-"
            lines.append(f"| {cond} | {cells} | {tail} |")
    if r.get("ratings"):
        lines += ["", "## Round-robin ratings (Elo scale, expert = 0, depth 4)", "",
                  "| | Elo | 95% CI (bootstrap over openings) |", "|---|---|---|"]
        for cond, d in r["ratings"]["conditions"].items():
            lines.append(f"| {cond} (mean of runs) | {d['elo']:+.0f} | "
                         f"[{d['ci95'][0]:+.0f}, {d['ci95'][1]:+.0f}] |")
        for ref in REFERENCES:
            d = r["ratings"]["players"][ref]
            lines.append(f"| {ref} | {d['elo']:+.0f} | [{d['ci95'][0]:+.0f}, {d['ci95'][1]:+.0f}] |")
    if r.get("endgame", {}).get("by_condition"):
        lines += ["", "## Endgame: 6-piece move error rate at depth 4 (lower is better)", "",
                  "| | Error | 95% CI |", "|---|---|---|"]
        for cond, d in r["endgame"]["by_condition"].items():
            lines.append(f"| {cond} | {d['mean']:.3f} | {_ci(d)} |")
        for ref, v in r["endgame"]["references"].items():
            lines.append(f"| {ref} | {v:.3f} | |")
    if r.get("neat_vs_linear"):
        t = r["neat_vs_linear"]
        lines += ["", f"NEAT - linear (evolution): {t['estimate']:+.3f} {_ci(t)}, "
                  f"p = {t['p']:.4f} (two-sided, secondary)."]
    return "\n".join(lines) + "\n"


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return x


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("eval_dir", type=Path)
    args = p.parse_args(argv)
    result = analyse(*load(args.eval_dir))
    (args.eval_dir / "results.json").write_text(json.dumps(_jsonable(result), indent=2))
    text = report(result)
    (args.eval_dir / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
