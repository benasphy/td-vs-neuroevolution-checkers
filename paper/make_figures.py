"""Paper figures for the main runs (prereg main-v1).

    python3 paper/make_figures.py      # -> paper/figures/fig*.pdf + .png

Inputs: runs/main_eval/results.json (written by experiments/main_analysis.py)
and runs/main/<condition>_s<seed>/probes.csv (training probes, dev ballots).

Encoding, the same in every figure: colour = learning method (TD-Leaf blue,
evolution orange); marker + line style = network (linear, skip, NEAT).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures"
RESULTS = ROOT / "runs" / "main_eval" / "results.json"
RUNS = ROOT / "runs" / "main"
GAMES_PER_GEN = 1344

TD, EVO = "#2a78d6", "#eb6834"
INK, INK2, GRID, REF = "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"
# Top-to-bottom order in tables and legends: strongest first.
CONDS = ["td_skip", "td_linear", "evo_linear", "evo_skip", "evo_neat"]
STYLE = {
    "td_skip":    dict(label="TD-Leaf, skip",      color=TD,  marker="s", ls="--"),
    "td_linear":  dict(label="TD-Leaf, linear",    color=TD,  marker="o", ls="-"),
    "evo_linear": dict(label="Evolution, linear",  color=EVO, marker="o", ls="-"),
    "evo_skip":   dict(label="Evolution, skip",    color=EVO, marker="s", ls="--"),
    "evo_neat":   dict(label="Evolution, NEAT",    color=EVO, marker="^", ls=":"),
}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": REF,
    "axes.linewidth": 0.6, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"  {OUT.relative_to(ROOT)}/{name}.pdf")


def parity(ax, horizontal=True, text="expert level", x=0.995):
    (ax.axvline if horizontal else ax.axhline)(0.5, color=REF, lw=0.9, ls=(0, (4, 3)), zorder=1)
    if horizontal:
        ax.text(0.5, 1.0, f" {text}", transform=ax.get_xaxis_transform(), color=INK2,
                fontsize=7.5, va="bottom", ha="left")
    else:
        ax.text(x, 0.493, text, transform=ax.get_yaxis_transform(), color=INK2,
                fontsize=7.5, va="top", ha="right")


def fig_primary(res):
    """Per-run score vs expert d4 (test split): dots + mean and 95% CI."""
    by_cond = {c: [] for c in CONDS}
    for name, s in res["primary_scores"].items():
        by_cond[name.rsplit("_s", 1)[0]].append(s)
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    rng = np.random.default_rng(0)
    for i, c in enumerate(CONDS):
        st, y = STYLE[c], len(CONDS) - 1 - i
        xs = np.array(by_cond[c])
        # per-run dots in a strip just above the condition's mean +- CI
        ax.scatter(xs, y + 0.24 + rng.uniform(-0.08, 0.08, len(xs)), s=14, color=st["color"],
                   alpha=0.45, linewidths=0, marker=st["marker"], zorder=2)
        ci = res["conditions"][c]
        lo, hi = ci["ci95"]
        ax.plot([lo, hi], [y, y], color=INK, lw=1.6, solid_capstyle="round", zorder=3)
        ax.plot(ci["mean"], y, marker=st["marker"], ms=7, color=st["color"],
                mec="white", mew=1.2, zorder=4, ls="none")
        ax.text(0.765, y, f"{ci['mean']:.2f}", va="center", ha="right", fontsize=7.5,
                color=INK)
    parity(ax)
    ax.set_yticks(range(len(CONDS)), [STYLE[c]["label"] for c in reversed(CONDS)])
    ax.set_xlim(0, 0.77)
    ax.set_ylim(-0.5, len(CONDS) - 0.4)
    ax.set_xlabel("Score vs expert, depth 4 (test openings; 0.5 = even)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_primary")


def load_curves():
    curves = {}
    for c in CONDS:
        runs = []
        for d in sorted(p for p in RUNS.glob(f"{c}_s*") if p.is_dir()):
            with open(d / "probes.csv") as f:
                rows = list(csv.DictReader(f))
            runs.append({int(r["gen"]): float(r["expert4_score"]) for r in rows})
        gens = sorted(set.intersection(*(set(r) for r in runs)))
        curves[c] = (np.array(gens), np.array([[r[g] for g in gens] for r in runs]))
    return curves


def smooth(y, k=5):
    """Centred moving average (edges use the available window)."""
    out = np.empty_like(y)
    for i in range(len(y)):
        lo, hi = max(0, i - k // 2), min(len(y), i + k // 2 + 1)
        out[i] = y[lo:hi].mean()
    return out


def fig_learning(curves):
    """Training probe score vs expert d4 (dev openings) over training games."""
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for c in CONDS:
        st = STYLE[c]
        gens, Y = curves[c]
        x = gens * GAMES_PER_GEN / 1e6
        mean = smooth(Y.mean(0))
        sd = smooth(Y.std(0, ddof=1))
        ax.fill_between(x, mean - sd, mean + sd, color=st["color"], alpha=0.10, lw=0)
        ax.plot(x, mean, color=st["color"], ls=st["ls"], lw=1.5, label=st["label"])
        ax.plot(x[-1], mean[-1], marker=st["marker"], ms=5, color=st["color"],
                mec="white", mew=0.8, ls="none")
    parity(ax, horizontal=False)
    ax.set_xlim(0, 1.38)
    ax.set_ylim(0, 0.7)
    ax.set_xlabel("Training games (millions)")
    ax.set_ylabel("Score vs expert, depth 4\n(dev openings)")
    ax.legend(loc="upper left", ncol=2, handlelength=2.6, columnspacing=1.2)
    save(fig, "fig_learning")


def fig_depth(res):
    """Score vs expert at equal depth 2-8 (test split): condition means, 95% CI."""
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    offs = dict(zip(CONDS, np.linspace(-0.24, 0.24, len(CONDS))))
    for c in CONDS:
        st = STYLE[c]
        row = res["depth"]["by_condition"][c]
        ds = sorted(int(d) for d in row)
        m = np.array([row[str(d)]["mean"] for d in ds])
        lo = np.array([row[str(d)]["ci95"][0] for d in ds])
        hi = np.array([row[str(d)]["ci95"][1] for d in ds])
        x = np.array(ds) + offs[c]
        ax.vlines(x, lo, hi, color=st["color"], lw=1.0, alpha=0.8)
        ax.plot(x, m, color=st["color"], ls=st["ls"], lw=1.5, marker=st["marker"], ms=5,
                mec="white", mew=0.8, label=st["label"])
    parity(ax, horizontal=False, x=0.865)
    ax.set_xticks([2, 4, 6, 8])
    ax.set_xlim(1.4, 8.6)
    ax.set_ylim(0, 0.7)
    ax.set_xlabel("Search depth, both players (plies)")
    ax.set_ylabel("Score vs expert (test openings)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=2.6)
    save(fig, "fig_depth")


def fig_elo(res):
    """Round-robin Bradley-Terry ratings at depth 4, expert = 0."""
    rat = res["ratings"]
    rows = [(STYLE[c]["label"], rat["conditions"][c], STYLE[c]) for c in CONDS]
    rows += [("Expert (hand-crafted)", rat["players"]["expert"], None),
             ("Basic (hand-crafted)", rat["players"]["basic"], None)]
    rows.sort(key=lambda r: r[1]["elo"], reverse=True)
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    for i, (label, r, st) in enumerate(rows):
        y = len(rows) - 1 - i
        lo, hi = r["ci95"]
        color = st["color"] if st else INK2
        marker = st["marker"] if st else "D"
        ax.plot(r["elo"], y, marker=marker, ms=7, color=color, mec="white", mew=1.2,
                ls="none", zorder=3)
        txt = "0 (anchor)" if not st and label.startswith("Expert") else (
            f"{r['elo']:+.0f}  [{lo:+.0f}, {hi:+.0f}]")
        ax.text(r["elo"] + 14, y, txt, va="center", fontsize=7.5)
    ax.axvline(0, color=REF, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.set_xlim(-420, 130)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Elo relative to the expert (depth 4 round robin)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_elo")


def main() -> int:
    res = json.loads(RESULTS.read_text())
    assert res["manifest"]["split"] == "test" and not res["incomplete_matches"]
    print("Writing figures:")
    fig_primary(res)
    fig_learning(load_curves())
    fig_depth(res)
    fig_elo(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
