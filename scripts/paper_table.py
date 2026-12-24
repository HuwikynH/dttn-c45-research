"""Model-comparison tables for the paper from a scripts/run_paper.sh output folder.

Usage:
  python scripts/paper_table.py --root artifacts/<paper_run>
Writes <root>/paper_tables.md and clean.csv / attacks.csv / faithfulness.csv.
Per model: mean +- std over model seeds (attack seeds are averaged within each model seed first).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["mlp", "sage", "gat", "sa-gat-0.25", "sa-gat-0.5", "sa-gat-0.75", "dg-gat", "dgsa-gat-0.5"]
# Exploratory run: SA-GAT(0.5) was the pre-registered main model; confirmatory run: DGSA-GAT(0.5).


def _markdown(frame: pd.DataFrame) -> str:
    cells = frame.astype(str)
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(row) + " |" for row in cells.itertuples(index=False)]
    return "\n".join(lines)


def _pm(values: pd.Series, digits: int = 4) -> str:
    values = values.dropna()
    if values.empty:
        return "—"
    return f"{values.mean():.{digits}f} ± {values.std(ddof=1) if len(values) > 1 else 0:.{digits}f}"


def _models(root: Path) -> list[str]:
    found = [d.name for d in root.iterdir() if (d / "baseline").is_dir()]
    return [m for m in ORDER if m in found] + sorted(set(found) - set(ORDER))


def clean_table(root: Path) -> pd.DataFrame:
    rows = []
    for model in _models(root):
        for run in sorted((root / model / "baseline").glob("*/metrics.json")):
            m = json.loads(run.read_text())
            beta = m["run"].get("learned_beta") or []
            rows.append({"model": model, "seed": m["run"]["seed"], **m["metrics"],
                         "best_epoch": m["run"]["best_epoch"],
                         "beta_layer1": beta[0] if beta else np.nan, "beta_layer2": beta[1] if len(beta) > 1 else np.nan})
    return pd.DataFrame(rows)


def attack_table(root: Path) -> pd.DataFrame:
    frames = []
    for model in _models(root):
        path = root / model / "attacks" / "attack_metrics.json"
        if path.exists():
            frames.append(pd.DataFrame(json.loads(path.read_text())).assign(model=model))
    frame = pd.concat(frames, ignore_index=True)
    correct = frame["n_detected_clean"] + frame["n_benign_correct_clean"]
    frame["false_alarm_rate"] = frame["n_benign_to_attack"] / frame["n_benign_correct_clean"]
    # Attack-induced error: correct clean predictions turned wrong (evasions + false alarms).
    frame["induced_error_rate"] = (frame["n_evaded"] + frame["n_benign_to_attack"]) / correct
    for col in ("l1_node_js_changed_mean", "l2_node_js_changed_mean", "l1_node_topk_jaccard_changed_mean"):
        if col not in frame:
            frame[col] = np.nan
        frame[col] = pd.to_numeric(frame[col])
    return frame


def faithfulness_table(root: Path) -> pd.DataFrame:
    frames = []
    for model in _models(root):
        path = root / model / "faithfulness" / "faithfulness_per_node.csv.gz"
        if not path.exists():
            continue
        nodes = pd.read_csv(path)
        nodes["attack_seed"] = nodes["attack_seed"].fillna(-1)
        wide = nodes.pivot_table(index=["model_seed", "condition", "attack_seed", "k", "node", "pred", "clean_pred"],
                                 columns="kind", values=["delta", "flip"]).reset_index()
        wide.columns = ["_".join(c).strip("_") for c in wide.columns]
        wide["top_minus_random"] = wide["delta_top_l2"] - wide["delta_random"]
        wide["changed"] = wide["pred"] != wide["clean_pred"]
        frames.append(wide.assign(model=model))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    out = ["# Paper tables", "", f"Source: `{root}`. Mean ± std over model seeds; attack seeds averaged within each model seed.", ""]
    main_model = "dgsa-gat-0.5" if (root / "dgsa-gat-0.5").is_dir() else "sa-gat-0.5"

    clean = clean_table(root)
    clean.to_csv(root / "clean.csv", index=False)
    summary = clean.groupby("model", sort=False).agg(
        n_seeds=("seed", "size"), accuracy=("accuracy", _pm), macro_f1=("macro_f1", _pm),
        attack_precision=("attack_precision", _pm), attack_recall=("attack_recall", _pm),
        best_epoch=("best_epoch", lambda s: _pm(s, 1)), beta_layer1=("beta_layer1", lambda s: _pm(s, 3)),
        beta_layer2=("beta_layer2", lambda s: _pm(s, 3))).reset_index()
    out += ["## Clean test performance", "", _markdown(summary), ""]

    attacks = attack_table(root)
    attacks.to_csv(root / "attacks.csv", index=False)
    metrics = ["attacked_accuracy", "attacked_macro_f1", "evasion_rate", "false_alarm_rate", "induced_error_rate",
               "l1_node_js_changed_mean", "l2_node_js_changed_mean", "l1_node_topk_jaccard_changed_mean"]
    per_seed = attacks.groupby(["model", "mode", "budget_fraction", "model_seed"], sort=False)[metrics].mean().reset_index()
    for (mode, budget), group in per_seed.groupby(["mode", "budget_fraction"], sort=True):
        table = group.groupby("model", sort=False).agg(**{m: (m, _pm) for m in metrics}).reset_index()
        out += [f"## Attack: {mode}, budget {budget:g}", "", _markdown(table), ""]

    checks = [f"## Pre-registered checks (main model: {main_model})", ""]
    MAIN, REFS = main_model, ("gat", "sage")
    f1 = clean.groupby("model")["macro_f1"].mean()
    if MAIN in f1 and "gat" in f1:
        diff = (f1[MAIN] - f1["gat"]) * 100
        checks.append(f"- P1 clean macro-F1: {MAIN} {f1[MAIN]:.4f} vs gat {f1['gat']:.4f} "
                      f"(difference {diff:+.2f} pp; criterion ≥ −1 pp → {'met' if diff >= -1 else 'not met'})")
    target = per_seed[(per_seed["mode"] == "cross") & np.isclose(per_seed["budget_fraction"], 0.05)]
    err = target.groupby("model")["induced_error_rate"].mean()
    if MAIN in err:
        refs = ", ".join(f"{r} {err[r]:.4f}" for r in REFS if r in err)
        met = all(err[MAIN] < err[r] for r in REFS if r in err)
        checks.append(f"- P2 cross 5% induced error: {MAIN} {err[MAIN]:.4f} vs {refs} → {'met' if met else 'not met'}")
    for col, label in (("l1_node_js_changed_mean", "layer 1"), ("l2_node_js_changed_mean", "layer 2")):
        js = target.groupby("model")[col].mean()
        if MAIN in js and "gat" in js:
            checks.append(f"- P3 cross 5% node JS ({label}, changed nodes): {MAIN} {js[MAIN]:.4f} vs gat {js['gat']:.4f} "
                          f"→ {'met' if js[MAIN] < js['gat'] else 'not met'}")
    if main_model == "dgsa-gat-0.5":
        # Confirmatory criteria C1-C4 (docs/PROJECT_MEMORY.md section 10d).
        def mean_at(mode, col):
            sel = per_seed[(per_seed["mode"] == mode) & np.isclose(per_seed["budget_fraction"], 0.05)]
            return sel.groupby("model")[col].mean()
        conf = ["", "Confirmatory criteria (section 10d):"]
        if MAIN in f1 and "gat" in f1:
            d = (f1[MAIN] - f1["gat"]) * 100
            conf.append(f"- C1 clean macro-F1 {MAIN} − gat = {d:+.2f} pp (≥ −1 pp → {'met' if d >= -1 else 'not met'})")
        acc = mean_at("cross", "attacked_accuracy")
        if MAIN in acc and "gat" in acc:
            conf.append(f"- C2 cross 5% attacked accuracy {MAIN} {acc[MAIN]:.4f} vs gat {acc['gat']:.4f} "
                        f"→ {'met' if acc[MAIN] > acc['gat'] else 'not met'} (sage {acc.get('sage', float('nan')):.4f}, "
                        f"mlp {acc.get('mlp', float('nan')):.4f})")
        near = mean_at("cross_near", "induced_error_rate")
        if MAIN in near and "gat" in near:
            conf.append(f"- C3 cross_near 5% induced error {MAIN} {near[MAIN]:.4f} vs gat {near['gat']:.4f} "
                        f"→ {'met' if near[MAIN] < near['gat'] else 'not met'} (sage {near.get('sage', float('nan')):.4f})")
        js2 = mean_at("cross", "l2_node_js_changed_mean")
        if MAIN in js2 and "gat" in js2:
            conf.append(f"- C4 cross 5% layer-2 node JS {MAIN} {js2[MAIN]:.4f} vs gat {js2['gat']:.4f} "
                        f"→ {'met' if js2[MAIN] < js2['gat'] else 'not met'}")
        checks += conf
    out += checks + [""]

    faith = faithfulness_table(root)
    if not faith.empty:
        faith.to_csv(root / "faithfulness.csv", index=False)
        rows = []
        for (model, condition), group in faith[faith["k"] == 1].groupby(["model", "condition"], sort=False):
            seeds = group.groupby("model_seed").agg(top_minus_random=("top_minus_random", "mean"))
            changed = group[group["changed"]]
            rows.append({"model": model, "condition": condition,
                         "top_minus_random (k=1)": _pm(seeds["top_minus_random"]),
                         "changed nodes": int(len(changed)),
                         "restored by top-1": f"{int(changed['flip_top_l2'].sum())}/{len(changed)}" if len(changed) else "—",
                         "restored by random-1 (expected)": f"{changed['flip_random'].sum():.1f}/{len(changed)}" if len(changed) else "—"})
        out += ["## Faithfulness (deletion test, layer-2 ranking)", "", _markdown(pd.DataFrame(rows)), ""]
    (root / "paper_tables.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
