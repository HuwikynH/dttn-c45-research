"""Per-seed report table (one row per model) with median and min-max, from diagnose_runs.py output.

Usage:
  PYTHONPATH=src python scripts/seed_table.py --run-root artifacts/<run> [--attack-dir D --diagnosis-dir D]
Writes per_seed_table.csv and per_seed_table.md into the diagnosis folder.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

EDGE_MODES = ("add", "delete", "cross", "cross_near")


def _counts(rows: pd.DataFrame, num: str, den: str) -> tuple[str, float]:
    rows = rows.sort_values("attack_seed")
    text = ", ".join(f"{n}/{d}" for n, d in zip(rows[num], rows[den]))
    return text, rows[num].sum() / rows[den].sum()


def _markdown(frame: pd.DataFrame) -> str:
    """Minimal markdown table (avoids an optional tabulate dependency)."""
    cells = frame.astype(str)
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(row) + " |" for row in cells.itertuples(index=False)]
    return "\n".join(lines)


def build(attack_dir: Path, diagnosis_dir: Path) -> pd.DataFrame:
    per_run = pd.read_csv(diagnosis_dir / "per_run.csv")
    per_attack = pd.read_csv(diagnosis_dir / "per_attack.csv")
    records = pd.DataFrame(json.loads((attack_dir / "attack_metrics.json").read_text()))
    records["run_name"] = records["run"].map(lambda p: Path(p).name)
    rows = []
    for run in per_run.sort_values(["data_seed", "init_seed"]).itertuples():
        row = {"model": records.loc[records.run_name == run.run, "model"].iloc[0] if "model" in records else "gat",
               "data_seed": run.data_seed, "init_seed": run.init_seed,
               "clean_accuracy": run.clean_accuracy, "clean_macro_f1": run.clean_macro_f1,
               "clean_attack_recall": run.clean_attack_recall, "best_epoch": run.best_epoch,
               "best_val_loss": run.best_val_loss}
        for mode in sorted(per_attack["mode"].unique()):
            for budget in sorted(per_attack.loc[per_attack["mode"] == mode, "budget_fraction"].unique()):
                tag = f"{mode}{budget * 100:g}%" if mode in EDGE_MODES else f"{mode}_eps{budget:g}"
                sel = per_attack[(per_attack.run_name == run.run) & (per_attack["mode"] == mode)
                                 & (per_attack.budget_fraction == budget)]
                rec = records[(records.run_name == run.run) & (records["mode"] == mode)
                              & (records.budget_fraction == budget)]
                row[f"{tag}_evaded"], row[f"{tag}_evasion_rate"] = _counts(sel, "n_evaded", "n_detected_clean")
                row[f"{tag}_false_alarm"], row[f"{tag}_false_alarm_rate"] = _counts(
                    sel, "n_benign_to_attack", "n_benign_correct_clean")
                row[f"{tag}_accuracy"] = rec["attacked_accuracy"].mean()
                # Edge edits: nodes whose neighbour set changed; feature edits keep the graph, so all nodes.
                scope = "changed_mean" if mode in EDGE_MODES else "mean"
                for name, column in (("l1_node_js", f"l1_node_js_{scope}"),
                                     ("l1_top3_jaccard", f"l1_node_topk_jaccard_{scope}")):
                    # Models without attention (GraphSAGE, MLP) have no attention columns.
                    row[f"{tag}_{name}"] = pd.to_numeric(rec[column]).mean() if column in rec else float("nan")
        row["l2_src_score_gap"] = run.l2_src_score_gap_benign_minus_attack
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, help="folder holding baseline/, attacks/, diagnosis/")
    parser.add_argument("--attack-dir", help="default: <run-root>/attacks")
    parser.add_argument("--diagnosis-dir", help="default: <run-root>/diagnosis")
    args = parser.parse_args()
    root = Path(args.run_root)
    out = Path(args.diagnosis_dir) if args.diagnosis_dir else root / "diagnosis"
    table = build(Path(args.attack_dir) if args.attack_dir else root / "attacks", out)
    numeric = table.select_dtypes("number").drop(columns=["data_seed", "init_seed"])
    stats = pd.DataFrame({"median": numeric.median(), "min": numeric.min(), "max": numeric.max()})
    table.to_csv(out / "per_seed_table.csv", index=False)
    md = ["# Per-seed table", "", _markdown(table.round(4)), "",
          "## Median and min-max over seeds", "", _markdown(stats.round(4).reset_index(names="metric"))]
    (out / "per_seed_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print(stats.round(4).to_string())
    print(f"Saved {out / 'per_seed_table.md'}")


if __name__ == "__main__":
    main()
