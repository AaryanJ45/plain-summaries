"""Draw the results figures from results/summary_<dataset>.csv.

    python scripts/make_figures.py
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/figures"

SYSTEMS = [("bart_base", "BART-base", "#2a78d6"), ("flan_t5", "Flan-T5-base", "#eb6834"),
           ("gemini-basic", "Gemini basic", "#1baf7a"), ("gemini-guided", "Gemini guided", "#eda100")]
PANELS = [("rouge1", "Q1 ROUGE-1 vs journalist (higher is better)", "{:.1f}"),
          ("fk_grade", "Q2 reading grade level (lower is better)", "{:.1f}"),
          ("jargon_explained_rate", "Q3 jargon explained (higher is better)", "{:.2f}"),
          ("abs_hype_shift", "Q4 change in hype vs paper (lower is better)", "{:.2f}"),
          ("factual_support", "Q5 factual support (higher is better)", "{:.2f}")]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


def load(dataset: str) -> dict:
    with open(ROOT / f"results/summary_{dataset}.csv") as f:
        return {(r["system"], r["metric"]): (float(r["mean"]), float(r["ci_low"]), float(r["ci_high"]), int(r["n"]))
                for r in csv.DictReader(f)}


def draw(dataset: str, title: str):
    stats = load(dataset)
    panels = [p for p in PANELS if (SYSTEMS[0][0], p[0]) in stats]
    cols = 3
    rows = -(-(len(panels) + 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.6 * rows), facecolor=SURFACE)
    axes = axes.flatten()
    n = stats[(SYSTEMS[0][0], panels[0][0])][3]
    for ax, (metric, label, fmt) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        top = max(stats[(s[0], metric)][2] for s in SYSTEMS)
        ax.set_xlim(0, top * 1.2)
        pad = top * 0.02
        for i, (system, name, color) in enumerate(SYSTEMS):
            mean, lo, hi, _ = stats[(system, metric)]
            y = len(SYSTEMS) - 1 - i
            ax.barh(y, mean, height=0.55, color=color, edgecolor=SURFACE, linewidth=2, zorder=2)
            ax.plot([lo, hi], [y, y], color=INK, linewidth=1.2, zorder=3)
            ax.text(max(hi, mean) + pad, y, fmt.format(mean), va="center", fontsize=9, color=INK)
        journalist = stats.get(("journalist", metric))
        if journalist:
            ax.axvline(journalist[0], color=MUTED, linestyle="--", linewidth=1, zorder=1)
            ax.text(journalist[0], len(SYSTEMS) - 0.35, "journalist", ha="center", va="bottom", fontsize=8, color=MUTED)
        ax.set_yticks(range(len(SYSTEMS)))
        ax.set_yticklabels([s[1] for s in SYSTEMS][::-1], fontsize=9, color=INK)
        ax.set_title(label, fontsize=10, loc="left", color=INK)
        ax.set_ylim(-0.6, len(SYSTEMS) - 0.1)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.tick_params(axis="x", labelsize=8, colors=MUTED, length=0)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    for ax in axes[len(panels):]:
        ax.axis("off")
    legend_ax = axes[len(panels)]
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in SYSTEMS]
    legend_ax.legend(handles, [s[1] for s in SYSTEMS], loc="center left", frameon=False, fontsize=10)
    fig.suptitle(f"{title} (n = {n}; bars show means, lines the 95% interval)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / f"{dataset}.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", OUT / f"{dataset}.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    draw("scitechnews", "SciTechNews test papers")
    draw("recent", "Recent AI papers")
