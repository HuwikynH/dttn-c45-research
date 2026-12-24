"""Main results table and two figures for the ICCIES paper, from the copied tables in docs/results.

Reads only docs/results/<run>/{clean,attacks}.csv, so anyone with the repo can regenerate them.
Usage:
  python scripts/make_paper_figures.py [--out artifacts/paper_figures]
Writes main_results.{md,tex,csv}, main_results_table.tex (complete table float),
fig_accuracy_vs_budget.{pdf,png}, fig_attention_change.{pdf,png}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUNS = {"CICIoT2023 (63 files)": "docs/results/all_ciciot_20261015_1426",
        "UNSW-NB15 (official split)": "docs/results/v2_unsw_20261015_1433"}
LABELS = {"mlp": "MLP", "sage": "GraphSAGE", "gat": "GAT", "sa-gat-0.5": "SA-GAT",
          "dg-gat": "DG-GAT", "dgsa-gat-0.5": "DGSA-GAT (ours)"}
TABLE_ORDER = ["mlp", "sage", "gat", "sa-gat-0.5", "dg-gat", "dgsa-gat-0.5"]
# Entity -> style, fixed across figures. Hues: first three slots of the reference categorical
# palette (validated all-pairs for colour-vision deficiency); MLP is a neutral reference.
# Markers and dash patterns carry identity in grayscale print.
STYLE = {
    "dgsa-gat-0.5": dict(color="#2a78d6", marker="o", linestyle="-"),
    "gat": dict(color="#eb6834", marker="s", linestyle="--"),
    "sage": dict(color="#1baf7a", marker="^", linestyle="-."),
    "mlp": dict(color="#8a8985", marker="D", linestyle=":"),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def per_seed(attacks: pd.DataFrame) -> pd.DataFrame:
    """Average attack seeds within each model seed (as in the paper tables)."""
    frame = attacks.copy()
    frame["induced_error_rate"] = (frame["n_evaded"] + frame["n_benign_to_attack"]) / (
        frame["n_detected_clean"] + frame["n_benign_correct_clean"])
    cols = ["attacked_accuracy", "induced_error_rate", "l2_node_js_changed_mean"]
    return frame.groupby(["model", "mode", "budget_fraction", "model_seed"])[cols].mean().reset_index()


def pm(values: pd.Series, digits: int = 3) -> tuple[float, float]:
    return float(values.mean()), float(values.std(ddof=1))


def main_table(out: Path) -> None:
    rows = []
    for dataset, root in RUNS.items():
        clean = pd.read_csv(f"{root}/clean.csv")
        seeds = per_seed(pd.read_csv(f"{root}/attacks.csv"))
        for model in TABLE_ORDER:
            sel = lambda mode, b: seeds[(seeds.model == model) & (seeds["mode"] == mode) & np.isclose(seeds.budget_fraction, b)]
            row = {"dataset": dataset, "model": LABELS[model]}
            row["clean_f1"] = pm(clean[clean.model == model]["macro_f1"])
            row["acc_cross_5"] = pm(sel("cross", 0.05)["attacked_accuracy"])
            row["acc_cross_10"] = pm(sel("cross", 0.10)["attacked_accuracy"])
            row["err_near_5"] = pm(sel("cross_near", 0.05)["induced_error_rate"] * 100)
            js = sel("cross", 0.05)["l2_node_js_changed_mean"]
            row["js_cross_5"] = pm(js) if js.notna().any() else (np.nan, np.nan)
            rows.append(row)
    cols = [("clean_f1", "Clean macro-F1", 3), ("acc_cross_5", "Acc. cross 5%", 3), ("acc_cross_10", "Acc. cross 10%", 3),
            ("err_near_5", "Induced error cross_near 5% (%)", 2), ("js_cross_5", "Attention JS cross 5%", 3)]
    fmt = lambda v, d: "—" if np.isnan(v[0]) else f"{v[0]:.{d}f} ± {v[1]:.{d}f}"
    flat = pd.DataFrame([{"dataset": r["dataset"], "model": r["model"], **{name: fmt(r[k], d) for k, name, d in cols}} for r in rows])
    flat.to_csv(out / "main_results.csv", index=False)
    md = ["| " + " | ".join(flat.columns) + " |", "|" + "---|" * len(flat.columns)]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in flat.itertuples(index=False)]
    (out / "main_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    tex = [r"\begin{tabular}{llccccc}", r"\toprule",
           r"Dataset & Model & Clean macro-F1 & Acc.\ cross 5\% & Acc.\ cross 10\% & Induced err.\ cross\_near 5\% (\%) & Attention JS cross 5\% \\",
           r"\midrule"]
    for i, r in enumerate(flat.itertuples(index=False)):
        if i and r.dataset != flat.iloc[i - 1].dataset:
            tex.append(r"\midrule")
        cells = [r.dataset if i == 0 or r.dataset != flat.iloc[i - 1].dataset else "", r.model, *list(r)[2:]]
        cells = [c.replace("±", r"$\pm$").replace("—", "--").replace("%", r"\%") for c in cells]
        tex.append(" & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out / "main_results.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    # Complete float for the paper; needs \usepackage{booktabs} and \usepackage{graphicx}.
    # The caption is left for the authors to write.
    wrapped = [r"% Requires in the preamble: \usepackage{booktabs} \usepackage{graphicx}",
               r"\begin{table}[t]", r"\centering",
               r"\caption{TODO: caption written by the authors.}", r"\label{tab:main-results}",
               r"\resizebox{\textwidth}{!}{%", *tex, r"}", r"\end{table}"]
    (out / "main_results_table.tex").write_text("\n".join(wrapped) + "\n", encoding="utf-8")


def _axes_style(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelsize=7, width=0.6)


def line_panels(out: Path, metric: str, models: list[str], ylabel: str, name: str, clean_value) -> None:
    budgets = [0.0, 0.01, 0.05, 0.10]
    # Same y-scale within a dataset column so random and adaptive injection compare directly.
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.6), sharex=True, sharey="col")
    for col, (dataset, root) in enumerate(RUNS.items()):
        clean = pd.read_csv(f"{root}/clean.csv")
        seeds = per_seed(pd.read_csv(f"{root}/attacks.csv"))
        for row, mode in enumerate(("cross", "cross_near")):
            ax = axes[row, col]
            # Draw the proposed model last so it sits on top where curves coincide.
            for z, model in enumerate(reversed(models)):
                means, stds = [], []
                for b in budgets:
                    if b == 0.0:
                        values = clean_value(clean[clean.model == model])
                    else:
                        values = seeds[(seeds.model == model) & (seeds["mode"] == mode)
                                       & np.isclose(seeds.budget_fraction, b)][metric]
                    means.append(values.mean())
                    stds.append(values.std(ddof=1))
                means, stds = np.array(means), np.array(stds)
                x = np.array(budgets) * 100
                style = STYLE[model]
                ax.fill_between(x, means - stds, means + stds, color=style["color"], alpha=0.12, linewidth=0, zorder=z)
                ax.plot(x, means, color=style["color"], linestyle=style["linestyle"], linewidth=1.6,
                        marker=style["marker"], markersize=4.5, markeredgecolor="white", markeredgewidth=0.6,
                        label=LABELS[model], zorder=10 + z)
            _axes_style(ax)
            ax.set_xticks([0, 1, 5, 10])
            title = "random cross-class injection" if mode == "cross" else "adaptive (nearest benign) injection"
            ax.set_title(f"{dataset}\n{title}", fontsize=7.5, color=INK, loc="left")
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=7.5, color=INK)
            if row == 1:
                ax.set_xlabel("Injected edges (% of graph edges)", fontsize=7.5, color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = [labels.index(LABELS[m]) for m in models]  # legend in the listed order, ours first
    handles, labels = [handles[i] for i in order], [labels[i] for i in order]
    fig.legend(handles, labels, loc="lower center", ncol=len(models), frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="artifacts/paper_figures")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    main_table(out)
    # Clean point (0%) uses clean accuracy so all budgets share one metric.
    line_panels(out, "attacked_accuracy", ["dgsa-gat-0.5", "gat", "sage", "mlp"], "Accuracy",
                "fig_accuracy_vs_budget", lambda c: c["accuracy"])
    # No perturbation -> no attention change at 0%.
    line_panels(out, "l2_node_js_changed_mean", ["dgsa-gat-0.5", "gat"],
                "Attention change (layer-2 JS,\nnodes with changed neighbours)", "fig_attention_change",
                lambda c: pd.Series(np.zeros(len(c))))
    print(f"Saved to {out.resolve()}")


if __name__ == "__main__":
    main()
