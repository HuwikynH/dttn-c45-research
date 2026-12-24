"""Architecture / pipeline diagram of DGSA-GAT for thesis reports (vector PDF + PNG).

Usage:
  python scripts/make_architecture_figure.py [--out docs/thesis/figures/dgsa]
Left: pipeline (flows -> scaling -> kNN graph -> two DGSA-GAT layers -> prediction + attention).
Right: one node's aggregation; an injected far-away edge gets ~0 weight from the distance gate,
and the self-anchor keeps at least beta_min of the node's own message.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED, LINE = "#0b0b0b", "#52514e", "#8a8985"
OURS, ATTACK, BENIGN_FILL = "#2a78d6", "#eb6834", "#eef4fc"


def box(ax, x, y, w, h, text, fill="white", edge=LINE, weight="normal", size=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                linewidth=0.8, edgecolor=edge, facecolor=fill))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, weight=weight,
            linespacing=1.25)


def arrow(ax, a, b, color=MUTED, style="-|>", lw=0.9, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=8, color=color, linewidth=lw, linestyle=ls))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="docs/thesis/figures/dgsa")
    out = Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(7.0, 2.9))

    # ---- Left: pipeline ----------------------------------------------------------------
    ax = fig.add_axes((0.0, 0.0, 0.58, 1.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    steps = [
        (0.83, "Flow records\n(39 numeric features)"),
        (0.66, "Min-max scaling\n(fit on training split)"),
        (0.49, "Similarity graph\n11 nearest neighbours, Euclidean"),
    ]
    for y, text in steps:
        box(ax, 0.05, y, 0.36, 0.12, text)
    for (y1, _), (y2, _) in zip(steps, steps[1:]):
        arrow(ax, (0.23, y1), (0.23, y2 + 0.12))
    box(ax, 0.02, 0.10, 0.42, 0.30, "", fill=BENIGN_FILL, edge=OURS)
    ax.text(0.23, 0.365, "DGSA-GAT (2 layers)", ha="center", va="center", fontsize=7.5, color=INK, weight="bold")
    box(ax, 0.05, 0.225, 0.36, 0.10, "Distance-gated attention\n" + r"$e'_{ij}=e_{ij}-\gamma\,d_{ij}^{2}/\tau^{2}$", size=6.6)
    box(ax, 0.05, 0.12, 0.36, 0.075, "Self-anchor " + r"$\beta\geq\beta_{\min}$", size=6.6)
    arrow(ax, (0.23, 0.49), (0.23, 0.40))
    box(ax, 0.55, 0.62, 0.40, 0.14, "Benign / attack\nprediction", weight="bold")
    box(ax, 0.55, 0.20, 0.40, 0.18, "Explanation:\nattention weights on\nneighbouring flows")
    arrow(ax, (0.44, 0.30), (0.55, 0.69))
    arrow(ax, (0.44, 0.25), (0.55, 0.29))
    ax.text(0.75, 0.50, "Evasion attack:\nedges injected into\nthe test graph", ha="center", va="center",
            fontsize=6.4, color=ATTACK, style="italic")
    arrow(ax, (0.62, 0.45), (0.42, 0.53), color=ATTACK, ls="--")

    # ---- Right: one node's aggregation -------------------------------------------------
    bx = fig.add_axes((0.60, 0.05, 0.39, 0.90))
    bx.set_xlim(-1.35, 1.35)
    bx.set_ylim(-1.2, 1.25)
    bx.set_aspect("equal")
    bx.axis("off")
    center = (0.0, 0.0)
    neighbours = [(-0.80, 0.50), (-0.85, -0.25), (-0.35, -0.80), (0.75, 0.70)]
    for nx, ny in neighbours:
        bx.plot([nx, 0], [ny, 0], color=OURS, linewidth=1.4, zorder=1)
        bx.scatter([nx], [ny], s=140, color=OURS, edgecolor="white", linewidth=1.0, zorder=3)
    far = (1.15, -0.55)
    bx.plot([far[0], 0], [far[1], 0], color=ATTACK, linewidth=1.0, linestyle="--", zorder=1)
    bx.scatter([far[0]], [far[1]], s=140, color=ATTACK, marker="s", edgecolor="white", linewidth=1.0, zorder=3)
    bx.scatter([0], [0], s=420, color="white", edgecolor=INK, linewidth=1.2, zorder=4)
    bx.text(0, 0, r"$i$", ha="center", va="center", fontsize=9, zorder=5)
    # Self-loop drawn above the node, outside its marker.
    loop = FancyArrowPatch((0.09, 0.24), (-0.09, 0.24), connectionstyle="arc3,rad=1.9", arrowstyle="-|>",
                           mutation_scale=7, color=INK, linewidth=0.9, zorder=4)
    bx.add_patch(loop)
    bx.text(0.0, 0.66, r"self: $\beta\geq\beta_{\min}=0.5$", ha="center", fontsize=6.6, color=INK)
    bx.text(-1.25, 1.12, r"similar kNN neighbours: share $1-\beta$", fontsize=6.4, color=OURS, ha="left")
    bx.text(far[0], far[1] - 0.30, "injected, far:\n" + r"weight $\approx e^{-\gamma d^{2}/\tau^{2}}\approx 0$",
            fontsize=6.2, color=ATTACK, ha="center", va="top")

    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_architecture.{ext}", dpi=300, bbox_inches="tight")
    print(f"Saved {out / 'fig_architecture.pdf'}")


if __name__ == "__main__":
    main()
