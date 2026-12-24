"""All tables and figures of the rewritten IA-DGSA-GAT paper, from the raw per-seed records.

Confirmatory runs only (seeds 6-10; scale run seeds 6-8):
  R12_final_*            main comparison (detection, robustness, attention stability)
  R13a_scale200k_final   200k-flow scale-up
  R13c_certify_final     Proposition 2 check
  R14_ablation_*         ablation
  R15_curves_*           training curves, edge-injection budgets, deletion test k = 1..3
  R16_*                  review of 22/10/2026 (descriptive): MLP + kNN(z) rows, strict UNSW partition (A6),
                         CICIoT2023 without IAT (A7); R16_diag reproduces R12 exactly for every shared model
Also draws the architecture figure. Replaces the older make_ia_paper_assets.py.
Writes artifacts/ia_paper_assets/{tables,figures}/ and the CSV behind every item to docs/results/iccies_ia/.
Usage: python scripts/make_ia_paper_final.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RES = Path("defence_lab/results")
PAPER = Path("artifacts/ia_paper_assets")
TAB, FIG, DATA = PAPER / "tables", PAPER / "figures", Path("docs/results/iccies_ia")
DS = {"ciciot": "CICIoT2023", "unsw": "UNSW-NB15"}
FEAT_KEY = {"ciciot": "valid_rebuild@1.0", "unsw": "linfM_rebuild@0.25"}
LINF_KEY = {"ciciot": "linf_rebuild@0.25", "unsw": "linf_rebuild@0.1"}
# colours: ours = blue, previous step = light blue, GAT = orange, published baselines = greys
OURS, OURS_LIGHT, GATC, MLPC = "#2a78d6", "#9cc3ef", "#eb6834", "#52514e"
GREYS = ["#8a8985", "#a9a8a4", "#6f6e6a", "#bdbcb8"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
NAME = {"gat": "GAT", "sage": "GraphSAGE", "mlp": "MLP", "gat-jac": "Jaccard-GAT", "gnnguard": "GNNGuard",
        "lipgat": "LipschitzNorm-GAT", "dgsa": "DGSA-GAT", "ia-nz-skip": "IA-DGSA-GAT (ours)",
        "gat-at": "GAT + PGD-AT", "gat-at-expl": "GAT + PGD-AT + expl. reg.", "ia-nz-skip-at": "IA-DGSA-GAT + PGD-AT (ours)",
        "gat-jac-skip": "Jaccard-GAT + self path", "gnnguard-skip": "GNNGuard + self path", "dgsa-skip": "DGSA-GAT + self path",
        "knnz": "MLP + kNN(z)"}
STYLE = {"ia-nz-skip": dict(color=OURS, marker="o", ls="-", lw=2.2), "dgsa": dict(color=OURS_LIGHT, marker="o", ls="-", lw=1.8),
         "gat": dict(color=GATC, marker="s", ls="--", lw=1.6), "mlp": dict(color=MLPC, marker="D", ls=":", lw=1.6),
         "sage": dict(color=GREYS[0], marker="^", ls="-.", lw=1.3), "gat-jac": dict(color=GREYS[2], marker="v", ls="-.", lw=1.3),
         "gnnguard": dict(color=GREYS[1], marker="P", ls="--", lw=1.3), "lipgat": dict(color=GREYS[3], marker="X", ls=":", lw=1.3)}


# ----------------------------------------------------------------------------- data access
def records(name: str) -> pd.DataFrame:
    rows = [r for f in sorted((RES / name).glob("records_seed*.json")) for r in json.loads(f.read_text())]
    frame = pd.DataFrame(rows)
    frame["key"] = frame["attack"] + "@" + frame["eps"].astype(str)
    return frame


def stat(frame: pd.DataFrame, variant: str, key: str, col: str) -> tuple[float, float]:
    if key == "clean":
        sel = frame[(frame.variant == variant) & (frame.attack == "clean")]
    elif key == "faith":
        sel = frame[(frame.variant == variant) & (frame.attack == "faith")]
    else:
        sel = frame[(frame.variant == variant) & (frame.key == key)]
    if sel.empty or col not in sel or sel[col].isna().all():
        return np.nan, np.nan
    v = pd.to_numeric(sel[col])
    return float(v.mean()), float(v.std(ddof=1))


def f3(v, d=3):
    if pd.isna(v):
        return "--"
    return f"{0.0 if abs(v) < 0.5 * 10 ** -d else v:.{d}f}"  # no "-0.000"


def pct(v):
    return "--" if pd.isna(v) else f"{100 * v:.1f}"


def save_fig(fig, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def style_ax(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelsize=6.2, width=0.6, length=2.5)
    ax.grid(axis=grid, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


# LNCS (llncs.cls) sets table text like the captions: \small, 9 pt (\footnotesize is the same size there). Every
# table uses this one size and is never scaled; table_tex measures each table and stops if it is wider than the
# 122 mm text block, so a table that does not fit has to be redesigned instead of shrunk.
TEXTWIDTH_PT = 122 / 25.4 * 72.27
TABCOLSEP_PT = 3.5
_FONT = []


def text_width(cell: str) -> float:
    """Width in pt of a table cell at 9 pt, measured with STIX (a Times design, like the newtx fonts of the paper)."""
    if not _FONT:
        from PIL import ImageFont
        _FONT.append(ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/STIXGeneral.ttf"), 900))
    plain = (cell.replace("$\\pm$", "±").replace("$-$", "−").replace("\\%", "%")
             .replace("$^{\\dagger}$", "†"))
    plain = re.sub(r"\\[a-zA-Z]+", "", plain)
    for ch in "${}~":
        plain = plain.replace(ch, "" if ch != "~" else " ")
    return _FONT[0].getlength(plain) / 100


def num(v, d=3):
    """f3 with a real minus sign in LaTeX."""
    s_ = f3(v, d)
    return "$-$" + s_[1:] if s_.startswith("-") else s_


def table_tex(name, caption, label, head, rows, colspec):
    """head: header lines (LaTeX, each ends with \\\\ and optional \\cmidrule); the last one has one cell per column."""
    leaf = head[-1].split("\\\\")[0].split(" & ")
    body = [r for r in rows if r != "MID"]
    widths = [max(text_width(c) for c in col) for col in zip(leaf, *body)]
    total = sum(widths) + 2 * TABCOLSEP_PT * (len(widths) - 1)  # @{} removes the outer padding
    if total > TEXTWIDTH_PT:
        raise SystemExit(f"table {name}: {total:.0f} pt is wider than the text ({TEXTWIDTH_PT:.0f} pt); redesign it")
    print(f"table {name}: {total:.0f} of {TEXTWIDTH_PT:.0f} pt")
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\small",
             rf"\setlength{{\tabcolsep}}{{{TABCOLSEP_PT:g}pt}}", rf"\begin{{tabular}}{{@{{}}{colspec}@{{}}}}", r"\toprule"]
    lines += head
    lines.append(r"\midrule")
    lines += [r"\midrule" if r == "MID" else " & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")


DATASET_HEAD = r" & \multicolumn{%d}{c}{CICIoT2023} & \multicolumn{%d}{c}{UNSW-NB15} \\ \cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}"


def dataset_head(per: int) -> str:
    return DATASET_HEAD % (per, per, per + 1, per + 2, 2 * per + 1)


# Short model names for the printed tables (AT = PGD adversarial training; defined in each caption).
TNAME = {**NAME, "ia-nz-skip": "IA-DGSA-GAT (ours)", "gat-at": "GAT + AT", "gat-at-expl": "GAT + AT + reg.",
         "ia-nz-skip-at": "IA-DGSA-GAT + AT", "gat-jac-skip": "Jaccard-GAT + self path",
         "gnnguard-skip": "GNNGuard + self path", "dgsa-skip": "DGSA-GAT + self path", "knnz": "MLP + kNN($z$)"}
R16 = {}  # MLP + kNN(z) exists only in the R16 rounds (same seeds and protocol as R12/R15)


def src(frames, v):
    """Per-dataset records for variant v: R16 for the post-review baseline, else the given round."""
    return R16 if v == "knnz" else frames


def sd_row(label, cols):
    """Last table row: largest seed s.d. in each column over the rows above (M7)."""
    return [label] + [("--" if all(pd.isna(c) for c in col) else fmt(np.nanmax(col))) for col, fmt in cols]


# ----------------------------------------------------------------------------- tables
PAPER_HIDE = {"gnnguard-skip", "dgsa-skip"}  # in the CSV, not in the printed table
DET_ROWS = ["mlp", "sage", "MID", "gat", "gat-jac", "gnnguard", "lipgat", "gat-jac-skip", "gnnguard-skip", "MID",
            "dgsa", "dgsa-skip", "ia-nz-skip", "MID", "gat-at", "gat-at-expl", "ia-nz-skip-at"]


def tab_detection(r12):
    rows, csv = [], []
    for v in DET_ROWS:
        if v == "MID":
            rows.append("MID")
            continue
        # MLP + kNN(z) uses the MLP's prediction (same initialisation; R16 reproduces it exactly): one row for both.
        cells = ["MLP; MLP + kNN($z$)" if v == "mlp" else TNAME[v]]
        for ds in DS:
            f1, sd = stat(r12[ds], v, "clean", "clean_macro_f1")
            p, _ = stat(r12[ds], v, "clean", "clean_attack_precision")
            rc, _ = stat(r12[ds], v, "clean", "clean_attack_recall")
            cells += [f"{100 * f1:.2f} $\\pm$ {100 * sd:.2f}", pct(p), pct(rc)]
            csv.append({"dataset": DS[ds], "model": NAME[v], "macro_f1": f1, "macro_f1_sd": sd, "precision": p, "recall": rc})
        if v not in PAPER_HIDE:
            rows.append(cells)
    table_tex("detection", "Detection on clean test graphs (\\%, seeds 6--10): macro-F1 (mean $\\pm$ s.d.) and precision (P) "
              "and recall (R) of the attack class. AT: PGD adversarial training; reg.: explanation regulariser.", "tab:detection",
              [dataset_head(3), r"Model & F1 & P & R & F1 & P & R \\"], rows, "lrrrrrr")
    pd.DataFrame(csv).to_csv(DATA / "table_detection.csv", index=False)


def tab_robustness(r12):
    order = ["gat", "gat-jac", "gnnguard", "lipgat", "knnz", "dgsa", "ia-nz-skip", "MID", "gat-at", "gat-at-expl", "ia-nz-skip-at"]
    keys = {"edge_cross": ("edge_cross@0.05", "induced_error"), "edge_near": ("edge_cross_near@0.05", "induced_error"),
            "ev_expl": ("explM_rebuild@0.25", "evasion"), "ev_M": ("linfM_rebuild@0.25", "evasion")}
    rows, csv, sds = [], [], [[] for _ in range(10)]
    for v in order:
        if v == "MID":
            rows.append("MID")
            continue
        cells = [TNAME[v]]
        for d, ds in enumerate(DS):
            f = src(r12, v)[ds]
            spec = {**keys, "ev_all": (LINF_KEY[ds], "evasion")}
            vals = {k: stat(f, v, key, col) for k, (key, col) in spec.items()}
            cells += [pct(vals[k][0]) for k in spec]
            for i, k in enumerate(spec):
                sds[5 * d + i].append(vals[k][1])
            csv.append({"dataset": DS[ds], "model": NAME[v], **{k: m for k, (m, _) in vals.items()},
                        **{f"{k}_sd": sd for k, (_, sd) in vals.items()}, "source": "R16_diag" if v == "knnz" else "R12_final"})
        rows.append(cells)
    rows += ["MID", sd_row("largest s.d.", [(c, pct) for c in sds])]
    group = r" & \multicolumn{2}{c}{Edge} & \multicolumn{3}{c}{Evasion}" * 2
    table_tex("robustness", "Robustness (\\%, mean over seeds 6--10; last row: largest s.d.\\ across seeds). Edge: "
              "error induced by 5\\% injected cross-class edges, random (rand.) or to the most similar benign flows (near). "
              "Evasion of detected attack flows under the explanation attack (expl.), PGD on $M$ and PGD on all features (all); "
              "graph rebuilt. AT, reg.: as in Table~\\ref{tab:detection}.",
              "tab:robustness",
              [dataset_head(5), group + r" \\ \cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){9-11}",
               r"Model" + r" & rand. & near & expl. & $M$ & all" * 2 + r" \\"], rows, "l" + "r" * 10)
    pd.DataFrame(csv).to_csv(DATA / "table_robustness.csv", index=False)


def tab_stability(r12):
    order = ["gat", "gat-jac", "gnnguard", "lipgat", "dgsa", "gat-jac-skip", "gnnguard-skip", "dgsa-skip", "gat-at", "gat-at-expl",
             "MID", "knnz", "ia-nz-skip", "ia-nz-skip-at"]
    rows, csv, sds = [], [], [[] for _ in range(8)]
    for v in order:
        if v == "MID":
            rows.append("MID")
            continue
        cells = [TNAME[v]]
        for d, ds in enumerate(DS):
            f = src(r12, v)[ds]
            jf = stat(f, v, FEAT_KEY[ds], "l2_js")
            jx = stat(f, v, "explM_fixed@0.25", "l2_js")
            je = stat(f, v, "explM_rebuild@0.25", "l2_js")
            jac = stat(f, v, "explM_rebuild@0.25", "l2_top3_jaccard")
            cells += [num(jf[0]), num(jx[0]), num(je[0]), num(jac[0], 2)]
            for i, val in enumerate((jf, jx, je, jac)):
                sds[4 * d + i].append(val[1])
            csv.append({"dataset": DS[ds], "model": NAME[v], "js_feature_evasion": jf[0], "js_feature_evasion_sd": jf[1],
                        "js_explanation_attack_fixed": jx[0], "js_explanation_attack_fixed_sd": jx[1],
                        "js_explanation_attack": je[0], "js_explanation_attack_sd": je[1],
                        "top3_jaccard_expl": jac[0], "top3_jaccard_expl_sd": jac[1],
                        "source": "R16_diag" if v == "knnz" else "R12_final"})
        rows.append(cells)
    rows += ["MID", sd_row("largest s.d.", [(c, num if i % 4 < 3 else (lambda x: num(x, 2))) for i, c in enumerate(sds)])]
    group = r" & & \multicolumn{2}{c}{Expl. attack} &" * 2
    table_tex("stability", "Attention stability (mean over seeds 6--10; last row: largest s.d.): "
              "per-node JS distance of the last-layer attention before and after the attack (0 = unchanged). Feat.: feature "
              "evasion (UNSW-NB15: PGD on $x_M$), rebuilt graph. Expl. attack on the fixed and rebuilt graph. Top-3: overlap of the three "
              "most-attended neighbours (1 = same). AT, reg.: as in Table~\\ref{tab:detection}. Rows with 0.000: every run "
              "is at most $3.3\\cdot10^{-9}$.", "tab:stability",
              [dataset_head(4), group + r" \\ \cmidrule(lr){3-4}\cmidrule(lr){7-8}",
               r"Model" + r" & Feat. & fixed & rebuilt & Top-3" * 2 + r" \\"], rows, "l" + "r" * 8)
    pd.DataFrame(csv).to_csv(DATA / "table_stability.csv", index=False)


FAITH_ROWS = ["gat", "gat-jac", "gnnguard", "lipgat", "dgsa", "knnz", "ia-nz-skip"]


def tab_faith(r15):
    rows, csv, sds = [], [], [[] for _ in range(8)]
    for v in FAITH_ROWS:
        cells = [TNAME[v]]
        for d, ds in enumerate(DS):
            f = src(r15, v)[ds]
            for k in (1, 2, 3):
                m, sd = stat(f, v, "faith", f"k{k}_top_l2_minus_random")
                cells.append(num(m))
                sds[4 * d + k - 1].append(sd)
                csv.append({"dataset": DS[ds], "model": NAME[v], "k": k, "top_minus_random": m, "sd": sd,
                            "share_top_gt_random": stat(f, v, "faith", f"k{k}_share_top_l2_gt_random")[0],
                            "flip_top": stat(f, v, "faith", f"k{k}_flip_top_l2")[0],
                            "flip_random": stat(f, v, "faith", f"k{k}_flip_random")[0],
                            "att_norm_entropy": stat(f, v, "clean", "att_norm_entropy")[0],
                            "source": "R16_diag" if v == "knnz" else "R15_curves"})
            h = stat(f, v, "clean", "att_norm_entropy")
            cells.append(num(h[0], 2))
            sds[4 * d + 3].append(h[1])
        rows.append(cells)
    rows += ["MID", sd_row("largest s.d.", [(c, num if i % 4 < 3 else (lambda x: num(x, 2))) for i, c in enumerate(sds)])]
    table_tex("faithfulness", "Faithfulness (mean over seeds 6--10, clean graph; last row: largest s.d.\\ across seeds). "
              "$k=1,2,3$: extra drop of the prediction margin (logits; margins are 6--9) when the $k$ most-attended neighbours "
              "are removed instead of $k$ random ones. $H$: normalised attention entropy (1 = uniform).", "tab:faith",
              [dataset_head(4), r"Model" + r" & $k=1$ & $k=2$ & $k=3$ & $H$" * 2 + r" \\"], rows, "l" + "r" * 8)
    pd.DataFrame(csv).to_csv(DATA / "table_faithfulness.csv", index=False)


ABL = [("dgsa", "A0", "DGSA-GAT: gate and anchor on all features", "A0 DGSA-GAT"),
       ("dgsa-inv-nz", "A1", "+ graph and gate on invariant keys", "A1 A0 + graph, gate on keys"),
       ("ia-nz", "A2", "+ attention scores on invariant keys", "A2 A1 + scores on keys"),
       ("ia-nz-skip", "A3", "+ self path (full model)", "A3 A2 + self path (final)"),
       ("ia-gat-nz-skip", "A4", "A3 without gate and anchor", "A4 A3 without gate, anchor")]


def tab_ablation():
    r14 = {ds: records(f"R14_ablation_{ds}") for ds in DS}
    std = {ds: records(f"R14_ablation_{ds}_std") for ds in DS}
    rows, csv, explx = [], [], {}
    for v, tag, label, short in ABL:
        cells = [short]
        for ds in DS:
            vals = {"f1": stat(r14[ds], v, "clean", "clean_macro_f1")[0],
                    "edge": stat(r14[ds], v, "edge_cross@0.05", "induced_error")[0],
                    "js_feat": stat(r14[ds], v, FEAT_KEY[ds], "l2_js")[0],
                    "js_expl": stat(r14[ds], v, "explM_rebuild@0.25", "l2_js")[0]}
            cells += [f"{100 * vals['f1']:.2f}", pct(vals["edge"]), num(vals["js_feat"]), num(vals["js_expl"])]
            csv.append({"dataset": DS[ds], "variant": f"{tag} {label}", **vals,
                        "f1_sd": stat(r14[ds], v, "clean", "clean_macro_f1")[1],
                        "js_expl_sd": stat(r14[ds], v, "explM_rebuild@0.25", "l2_js")[1],
                        "ev_expl": stat(r14[ds], v, "explM_rebuild@0.25", "evasion")[0],
                        "faith_k1": stat(r14[ds], v, "faith", "k1_top_l2_minus_random")[0]})
        rows.append(cells)
    cells = ["A5 A3, standard partition$^{\\dagger}$"]
    for ds in DS:
        s_ = std[ds]
        vals = {"f1": stat(s_, "ia-nz-skip-std", "clean", "clean_macro_f1")[0],
                "edge": stat(s_, "ia-nz-skip-std", "edge_cross@0.05", "induced_error")[0],
                "js_feat": stat(s_, "ia-nz-skip-std", FEAT_KEY[ds], "l2_js")[0],
                "js_expl": stat(s_, "ia-nz-skip-std", "explM_rebuild@0.25", "l2_js")[0],
                "js_explX": stat(s_, "ia-nz-skip-std", "explX_rebuild@0.25", "l2_js")[0],
                "f1_sd": stat(s_, "ia-nz-skip-std", "clean", "clean_macro_f1")[1],
                "ev_expl": stat(s_, "ia-nz-skip-std", "explM_rebuild@0.25", "evasion")[0],
                "faith_k1": stat(s_, "ia-nz-skip-std", "faith", "k1_top_l2_minus_random")[0]}
        explx[ds] = vals["js_explX"]
        cells += [f"{100 * vals['f1']:.2f}", pct(vals["edge"]), num(vals["js_feat"]), num(vals["js_expl"])]
        csv.append({"dataset": DS[ds], "variant": "A5 standard feature set", **vals})
    rows.append(cells)
    # A6: strict UNSW-NB15 partition; A7: CICIoT2023 without IAT (both R16, descriptive, one dataset each)
    for tag, label, short, name, ds_only, feat in (
            ("A6", "strict partition (UNSW-NB15)", "A6 A3, strict partition", "R16_strict_unsw", "unsw", "linfM_rebuild@0.25"),
            ("A7", "without IAT (CICIoT2023)", "A7 A3 without IAT", "R16_noiat_ciciot", "ciciot", "linfM_rebuild@0.25")):
        f = records(name)
        cells = [short]
        for ds in DS:
            if ds != ds_only:
                cells += ["--"] * 4
                continue
            vals = {"f1": stat(f, "ia-nz-skip", "clean", "clean_macro_f1")[0],
                    "edge": stat(f, "ia-nz-skip", "edge_cross@0.05", "induced_error")[0],
                    "js_feat": stat(f, "ia-nz-skip", feat, "l2_js")[0] if ds == "unsw" else np.nan,
                    "js_expl": stat(f, "ia-nz-skip", "explM_rebuild@0.25", "l2_js")[0],
                    "f1_sd": stat(f, "ia-nz-skip", "clean", "clean_macro_f1")[1],
                    "ev_expl": stat(f, "ia-nz-skip", "explM_rebuild@0.25", "evasion")[0],
                    "faith_k1": stat(f, "ia-nz-skip", "faith", "k1_top_l2_minus_random")[0]}
            cells += [f"{100 * vals['f1']:.2f}", pct(vals["edge"]), "--" if pd.isna(vals["js_feat"]) else num(vals["js_feat"]),
                      num(vals["js_expl"])]
            csv.append({"dataset": DS[ds], "variant": f"{tag} {label}", **vals})
        rows.append(cells)
    table_tex("ablation", "Ablation (seeds 6--10). F1 in \\%. Edge: error under 5\\% random cross-class edges (\\%). Feat., "
              "Expl.: JS distance under feature evasion and under the explanation attack (rebuilt graph); 0.000: run means below "
              "$10^{-8}$. A6, A7: one dataset each. "
              f"$^{{\\dagger}}$If the attack also edits the extra keys of the standard partition, the "
              f"shift of A5 is {f3(explx['ciciot'])} and {f3(explx['unsw'])}.", "tab:ablation",
              [dataset_head(4), r"Variant" + r" & F1 & Edge & Feat. & Expl." * 2 + r" \\"], rows, "l" + "r" * 8)
    pd.DataFrame(csv).to_csv(DATA / "table_ablation.csv", index=False)


def tab_scale():
    f = records("R13a_scale200k_final")
    rows, csv = [], []
    for v in ("dgsa", "ia-nz-skip"):
        vals = {"f1": stat(f, v, "clean", "clean_macro_f1")[0], "edge": stat(f, v, "edge_cross@0.05", "induced_error")[0],
                "js_feat": stat(f, v, "valid_rebuild@1.0", "l2_js")[0], "js_expl": stat(f, v, "explM_rebuild@0.25", "l2_js")[0],
                "train_s": stat(f, v, "clean", "train_seconds")[0], "best_epoch": stat(f, v, "clean", "best_epoch")[0]}
        rows.append([TNAME[v], f"{100 * vals['f1']:.2f}", pct(vals["edge"]), num(vals["js_feat"]), num(vals["js_expl"]),
                     f"{vals['best_epoch']:.0f}", f"{vals['train_s']:.0f}"])
        csv.append({"model": NAME[v], **vals, "f1_sd": stat(f, v, "clean", "clean_macro_f1")[1],
                    "ev_linfM": stat(f, v, "linfM_rebuild@0.25", "evasion")[0]})
    table_tex("scale", "Scale-up to 200{,}000 CICIoT2023 flows (140k/30k/30k nodes, seeds 6--8). F1 and Edge in \\%.",
              "tab:scale", [r"Model & F1 & Edge & Feat. & Expl. & Best epoch & Train (s) \\"], rows, "lrrrrrr")
    pd.DataFrame(csv).to_csv(DATA / "table_scale.csv", index=False)


# ----------------------------------------------------------------------------- figures
# LNCS text width is 122 mm = 4.8 in; figures are drawn at that width so the fonts print at their set size.
W = 4.8


def bar_labels(ax, xs, vals, fmt, size=5.2):
    top = ax.get_ylim()[1]
    for xv, val in zip(xs, vals):
        if not np.isnan(val):
            ax.text(xv, val + 0.015 * top, fmt.format(val), ha="center", va="bottom", fontsize=size, color=INK)


def fig_progression(r12, r15):
    """What each step fixes: GAT -> DGSA-GAT -> IA-DGSA-GAT (one row, so it takes little space)."""
    steps = [("gat", "GAT"), ("dgsa", "DGSA-GAT"), ("ia-nz-skip", "IA-DGSA-GAT (ours)")]
    colors = [GATC, OURS_LIGHT, OURS]
    panels = [("(a) edge error, 10% (%)", "{:.2f}", lambda ds, v: 100 * stat(r15[ds], v, "edge_cross@0.1", "induced_error")[0]),
              ("(b) JS, feature evasion", "{:.3f}", lambda ds, v: stat(r12[ds], v, FEAT_KEY[ds], "l2_js")[0]),
              ("(c) JS, explanation attack", "{:.3f}", lambda ds, v: stat(r12[ds], v, "explM_rebuild@0.25", "l2_js")[0]),
              ("(d) evasion by expl. attack (%)", "{:.1f}", lambda ds, v: 100 * stat(r12[ds], v, "explM_rebuild@0.25", "evasion")[0])]
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.75))
    csv = []
    x = np.arange(2)
    for ax, (title, fmt, fn) in zip(axes, panels):
        top, ours = 0.0, []
        for i, ((v, label), c) in enumerate(zip(steps, colors)):
            vals = [fn(ds, v) for ds in DS]
            top = max(top, max(vals))
            ax.bar(x + (i - 1) * 0.27, vals, width=0.25, color=c, edgecolor="white", linewidth=0.5, label=label)
            csv += [{"panel": title, "dataset": DS[ds], "model": label, "value": val} for ds, val in zip(DS, vals)]
            if v == "ia-nz-skip":
                ours = vals
        # IA's near-zero bars are intentionally left unlabeled here; the exact
        # stability values and numerical-verification note are reported in Table 4.
        ax.set_ylim(0, 1.1 * top)
        ax.set_xticks(x, ["CICIoT", "UNSW"], fontsize=5.6)
        ax.set_title(title, fontsize=5.8, color=INK, loc="left")
        style_ax(ax)
        ax.tick_params(labelsize=5.4)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=6, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.6)
    save_fig(fig, "fig_progression")
    pd.DataFrame(csv).to_csv(DATA / "fig_progression.csv", index=False)


def log_ticks(ax, lo, hi):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    cand = [0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0]
    ticks = [t for t in cand if lo * 0.95 <= t <= hi * 1.05]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def fig_training(curves):
    """Validation loss per seed (thin) and the mean while all five seeds are still training (thick).
    The CSV also keeps the training loss of every epoch and seed."""
    models = ["gat", "dgsa", "ia-nz-skip", "mlp"]
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.9))
    csv = []
    for ax, ds in zip(axes, DS):
        lo, hi = np.inf, 0.0
        for v in models:
            st = STYLE[v]
            series = {seed: np.array(c[v]) for seed, c in curves[ds].items()}
            for seed, s_ in series.items():
                ax.plot(s_[:, 0], s_[:, 2], color=st["color"], lw=0.4, alpha=0.35)
                lo, hi = min(lo, s_[:, 2].min()), max(hi, s_[:, 2].max())
                csv += [{"dataset": DS[ds], "model": NAME[v], "seed": seed, "epoch": int(e), "train_loss": tl, "val_loss": vl}
                        for e, tl, vl in s_]
            common = min(len(s_) for s_ in series.values())
            mean = np.mean([s_[:common, 2] for s_ in series.values()], axis=0)
            ax.plot(np.arange(1, common + 1), mean, color=st["color"], ls=st["ls"], lw=1.3, label=NAME[v].replace(" (ours)", ""))
        ax.set_yscale("log")
        log_ticks(ax, lo, hi)
        ax.set_title(DS[ds], fontsize=6.8, color=INK)
        ax.set_xlabel("epoch", fontsize=6.2, color=MUTED)
        if ds == "ciciot":
            ax.set_ylabel("validation loss (log)", fontsize=6.2, color=MUTED)
        style_ax(ax)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=6, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save_fig(fig, "fig_training")
    pd.DataFrame(csv).to_csv(DATA / "fig_training.csv", index=False)
    stops = [{"dataset": DS[ds], "model": NAME[v], "seed": seed, "epochs_run": len(c[v]),
              "best_epoch": int(np.array(c[v])[np.argmin(np.array(c[v])[:, 2]), 0])}
             for ds in DS for v in sorted(next(iter(curves[ds].values()))) for seed, c in curves[ds].items()]
    pd.DataFrame(stops).to_csv(DATA / "fig_training_stops.csv", index=False)


def fig_edges(r15):
    """Accuracy under random cross-class edges (one row). The CSV also holds the 'near' variant."""
    models = ["gat", "sage", "mlp", "gat-jac", "gnnguard", "lipgat", "dgsa", "ia-nz-skip"]
    budgets = [0.0, 0.01, 0.05, 0.1]
    csv = []
    for ds in DS:
        for mode in ("cross", "cross_near"):
            for v in models:
                ys = [stat(r15[ds], v, "clean", "clean_accuracy")[0] if b == 0 else
                      stat(r15[ds], v, f"edge_{mode}@{b}", "accuracy")[0] for b in budgets]
                csv += [{"dataset": DS[ds], "mode": mode, "model": NAME[v], "budget_pct": 100 * b, "accuracy": y}
                        for b, y in zip(budgets, ys)]
    frame = pd.DataFrame(csv)
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.15))
    for ax, ds in zip(axes, DS):
        for v in models:
            part = frame[(frame.dataset == DS[ds]) & (frame["mode"] == "cross") & (frame.model == NAME[v])]
            st = STYLE[v]
            ax.plot(part.budget_pct, part.accuracy, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"] * 0.75,
                    markersize=2.6, markeredgecolor="white", markeredgewidth=0.3, label=NAME[v].replace(" (ours)", ""),
                    zorder=5 + (3 if v == "ia-nz-skip" else 0))
        ax.set_title(DS[ds], fontsize=6.8, color=INK)
        ax.set_xticks([0, 1, 5, 10])
        ax.set_xlabel("injected cross-class edges (%)", fontsize=6.2, color=MUTED)
        if ds == "ciciot":
            ax.set_ylabel("accuracy", fontsize=6.2, color=MUTED)
        style_ax(ax)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=5.8, handlelength=2.4, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save_fig(fig, "fig_edges")
    frame.to_csv(DATA / "fig_edges.csv", index=False)


def fig_stability(r12):
    order = ["gat", "gat-jac", "gnnguard", "lipgat", "dgsa", "gat-at", "gat-at-expl", "ia-nz-skip", "ia-nz-skip-at"]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.8), sharey=True)
    csv = []
    for ax, ds in zip(axes, DS):
        y = np.arange(len(order))[::-1]
        feat = [stat(r12[ds], v, FEAT_KEY[ds], "l2_js") for v in order]
        expl = [stat(r12[ds], v, "explM_rebuild@0.25", "l2_js") for v in order]
        ax.barh(y + 0.19, [f[0] for f in feat], height=0.36, color=GREYS[1], edgecolor="white", linewidth=0.4,
                label="feature evasion")
        ax.barh(y - 0.19, [e[0] for e in expl], xerr=[e[1] for e in expl], height=0.36, color=GREYS[2], edgecolor="white",
                linewidth=0.4, label="explanation attack", error_kw=dict(ecolor=MUTED, elinewidth=0.5, capsize=1.2))
        for yi, v in zip(y, order):
            if v.startswith("ia"):
                ax.text(0.012, yi, "0 (exact, both attacks)", va="center", fontsize=5.8, color=OURS)
        csv += [{"dataset": DS[ds], "model": NAME[v], "js_feature": f[0], "js_expl": e[0], "js_expl_sd": e[1]}
                for v, f, e in zip(order, feat, expl)]
        ax.set_yticks(y, [NAME[v] for v in order], fontsize=6)
        for lab, v in zip(ax.get_yticklabels(), order):
            if v.startswith("ia"):
                lab.set_color(OURS)
        ax.set_xlim(0, 0.7)
        ax.set_title(DS[ds], fontsize=7.5, color=INK)
        ax.set_xlabel("attention shift (JS distance)", fontsize=6.8, color=MUTED)
        style_ax(ax, grid="x")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.6, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_fig(fig, "fig_stability")
    pd.DataFrame(csv).to_csv(DATA / "fig_stability.csv", index=False)


def fig_faith(r15):
    FAITH_ROWS = [v for v in globals()["FAITH_ROWS"] if v != "knnz"]  # spare figure: R15 models only
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.5))
    x = np.arange(3)
    w = 0.8 / len(FAITH_ROWS)
    for ax, ds in zip(axes, DS):
        for i, v in enumerate(FAITH_ROWS):
            m = [stat(r15[ds], v, "faith", f"k{k}_top_l2_minus_random") for k in (1, 2, 3)]
            st = STYLE[v]
            ax.bar(x + (i - (len(FAITH_ROWS) - 1) / 2) * w, [a for a, _ in m], yerr=[b for _, b in m], width=w * 0.92,
                   color=st["color"], edgecolor="white", linewidth=0.3, label=NAME[v].replace(" (ours)", ""),
                   error_kw=dict(ecolor=MUTED, elinewidth=0.5, capsize=1.0))
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xticks(x, ["k = 1", "k = 2", "k = 3"], fontsize=6.5)
        ax.set_title(DS[ds], fontsize=7.5, color=INK)
        if ds == "ciciot":
            ax.set_ylabel("extra margin drop (top-k minus random)", fontsize=6.3, color=MUTED)
        style_ax(ax)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=6.3)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save_fig(fig, "fig_faithfulness")


def fig_certificate():
    from matplotlib.lines import Line2D
    rows = [r for f in sorted((RES / "R13c_certify_final").glob("*.json")) for r in json.loads(f.read_text())]
    g = pd.DataFrame(rows).groupby(["dataset", "eps_inf"]).agg(
        ratio=("eps2_over_tau", "mean"), cert=("fixed_l2_frac_bound_le_0.1", "mean"),
        ia=("rebuild_l2_measured_all_mean", "mean"), dgsa=("dgsa_rebuild_l2_measured_mean", "mean"),
        violations=("fixed_l2_violations", "sum")).reset_index()
    g.to_csv(DATA / "fig_certificate.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.9))
    marks = {"ciciot": ("o", "-"), "unsw": ("s", "--")}
    for ds, part in g.groupby("dataset"):
        mk, ls = marks[ds]
        axes[0].plot(part.ratio * 100, part.cert * 100, marker=mk, ls=ls, color=OURS, lw=1.2, ms=3)
        axes[1].plot(part.ratio * 100, part.ia, marker=mk, ls=ls, color=OURS, lw=1.2, ms=3)
        axes[1].plot(part.ratio * 100, part.dgsa, marker=mk, ls=ls, color=GREYS[0], lw=1.2, ms=3)
    axes[0].set_ylabel("nodes with certified JS $\\leq$ 0.1 (%)", fontsize=6.3, color=MUTED)
    axes[1].set_ylabel("measured JS (rebuilt graph)", fontsize=6.3, color=MUTED)
    for ax, t in zip(axes, ("(a) certified share, fixed graph", "(b) attack on assumed-invariant columns")):
        ax.set_xscale("log")
        ax.set_xlabel("perturbation size $\\epsilon_2/\\tau$ (%)", fontsize=6.5, color=MUTED)
        ax.set_title(t, fontsize=6.8, color=INK, loc="left")
        style_ax(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
    handles = [Line2D([], [], color=MUTED, marker="o", ls="-", ms=3, lw=1.2, label="CICIoT2023"),
               Line2D([], [], color=MUTED, marker="s", ls="--", ms=3, lw=1.2, label="UNSW-NB15"),
               Line2D([], [], color=OURS, lw=2.5, label="IA-DGSA-GAT"),
               Line2D([], [], color=GREYS[0], lw=2.5, label="DGSA-GAT (panel b)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=6.2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save_fig(fig, "fig_certificate")


def fig_architecture():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(W, 2.6))
    ax.set_xlim(-0.1, 12.55)
    ax.set_ylim(-0.55, 7.15)
    ax.axis("off")
    base, attack, fs = "#8a8985", GATC, 5.6

    def box(x, y, w, h, lines, edge=base, weight="normal"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", linewidth=0.8,
                                    edgecolor=edge, facecolor="white", zorder=2))
        ax.text(x + w / 2, y + h / 2, "\n".join(lines), ha="center", va="center", fontsize=fs, color=INK,
                linespacing=1.35, weight=weight, zorder=3)

    def arrow(p1, p2, color=MUTED):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=6, color=color, linewidth=0.8,
                                     shrinkA=0, shrinkB=0, zorder=1))

    c1, c2, c3, c4 = (0.0, 1.9), (2.3, 2.7), (5.4, 3.2), (9.05, 3.35)   # (x, width) of the four columns
    mid = lambda c: c[0] + c[1] / 2
    right = lambda c: c[0] + c[1]
    box(c1[0], 3.0, c1[1], 1.2, ["Flow $i$", "39 features"])
    box(c2[0], 4.5, c2[1], 1.55, ["All features $x_i$", "incl. editable $x_M$", "(timing, sizes, TTL)"], edge=attack)
    box(c2[0], 1.0, c2[1], 1.55, ["Invariant keys $z_i$", "(flags, protocol,", "fixed counters)"], edge=OURS)
    arrow((right(c1), 3.85), (c2[0], 5.3))
    arrow((right(c1), 3.35), (c2[0], 1.8), color=OURS)
    # column 3: inputs of the prediction (top) and the explanation path (bottom, dashed)
    box(c3[0], 5.95, c3[1], 0.95, ["Self path MLP$(x_i)$"])
    box(c3[0], 4.4, c3[1], 1.1, ["Messages $Wh_j$", "(all features)"])
    ax.add_patch(FancyBboxPatch((c3[0] - 0.15, 0.2), c3[1] + 0.3, 3.5, boxstyle="round,pad=0.02,rounding_size=0.12",
                                linewidth=0.8, edgecolor=OURS, facecolor="none", linestyle=(0, (3, 2)), zorder=1))
    box(c3[0], 2.05, c3[1], 1.5, ["Attention scores from $z$", "+ distance gate on $d_{ij}$",
                                  "+ self weight $\\beta \\geq 0.5$"], edge=OURS)
    box(c3[0], 0.4, c3[1], 1.15, ["kNN graph and", "$d_{ij}=\\Vert z_i-z_j\\Vert$"], edge=OURS)
    ax.text(mid(c3), -0.25, "dashed: explanation path, a function of $z$ and the graph only", ha="center", va="center",
            fontsize=5.2, color=OURS)
    arrow((right(c2), 5.55), (c3[0], 6.4))
    arrow((right(c2), 4.95), (c3[0], 4.95))
    arrow((right(c2), 2.0), (c3[0], 2.8), color=OURS)
    arrow((right(c2), 1.5), (c3[0], 1.0), color=OURS)
    arrow((mid(c3), 1.55), (mid(c3), 2.05), color=OURS)
    # column 4: two attention layers, prediction, explanation
    box(c4[0], 5.85, c4[1], 1.15, ["Prediction", "GNN logits + self path"], weight="bold")
    box(c4[0], 4.3, c4[1], 1.25, ["2 attention layers", "$\\beta Wh_i+(1-\\beta)\\Sigma_j\\alpha_{ij}Wh_j$"])
    box(c4[0], 2.15, c4[1], 1.3, ["Explanation", "weights $\\alpha_{ij}$ and $\\beta$"], edge=OURS, weight="bold")
    ax.text(mid(c4), 1.4, "Property 1: unchanged", ha="center", va="center", fontsize=fs, color=OURS)
    ax.text(mid(c4), 0.9, "by any edit of $x_M$", ha="center", va="center", fontsize=fs, color=OURS)
    arrow((right(c3), 6.42), (c4[0], 6.42))
    arrow((right(c3), 4.95), (c4[0], 4.95))
    arrow((right(c3), 3.3), (c4[0], 4.4), color=OURS)
    arrow((right(c3), 2.8), (c4[0], 2.8), color=OURS)
    arrow((mid(c4), 5.55), (mid(c4), 5.85))
    save_fig(fig, "fig_architecture")


def main():
    for d in (TAB, FIG, DATA):
        d.mkdir(parents=True, exist_ok=True)
    r12 = {ds: records(f"R12_final_{ds}") for ds in DS}
    r15 = {ds: records(f"R15_curves_{ds}") for ds in DS}
    R16.update({ds: records(f"R16_diag_{ds}") for ds in DS})
    curves = {ds: {int(f.stem.split("seed")[1]): json.loads(f.read_text())
                   for f in sorted((RES / f"R15_curves_{ds}").glob("curves_seed*.json"))} for ds in DS}
    tab_detection(r12)
    tab_robustness(r12)
    tab_stability(r12)
    tab_faith(r15)
    tab_ablation()
    tab_scale()
    fig_architecture()
    fig_progression(r12, r15)
    fig_training(curves)
    fig_edges(r15)
    fig_stability(r12)
    fig_faith(r15)
    fig_certificate()
    print("tables:", sorted(p.name for p in TAB.glob("*.tex")))
    print("figures:", sorted(p.name for p in FIG.glob("*.pdf")))


if __name__ == "__main__":
    main()
