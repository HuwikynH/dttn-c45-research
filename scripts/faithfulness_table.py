"""Per-model faithfulness tables (median and min-max over models) from evaluate-faithfulness output.

Usage:
  python scripts/faithfulness_table.py --faith-dir artifacts/<run>/faithfulness_<time>
Writes faithfulness_table.csv / .md and restoration_table.csv / .md into that folder.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _markdown(frame: pd.DataFrame) -> str:
    cells = frame.astype(str)
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(row) + " |" for row in cells.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--faith-dir", required=True)
    args = parser.parse_args()
    root = Path(args.faith_dir)
    nodes = pd.read_csv(root / "faithfulness_per_node.csv.gz")
    nodes["attack_seed"] = nodes["attack_seed"].fillna(-1)
    wide = nodes.pivot_table(index=["init_seed", "condition", "attack_seed", "k", "node"],
                             columns="kind", values=["delta", "flip"]).reset_index()
    wide.columns = ["_".join(c).strip("_") for c in wide.columns]
    wide["top_minus_random"] = wide["delta_top_l2"] - wide["delta_random"]
    # Deletion effect of the top-attention edge(s), averaged over nodes then over perturbation seeds.
    per_seed = wide.groupby(["init_seed", "condition", "attack_seed", "k"]).agg(
        n_nodes=("node", "size"), delta_top_l2=("delta_top_l2", "mean"), delta_top_l1=("delta_top_l1", "mean"),
        delta_random=("delta_random", "mean"), delta_bottom_l2=("delta_bottom_l2", "mean"),
        top_minus_random=("top_minus_random", "mean"),
        share_top_gt_random=("top_minus_random", lambda s: (s > 0).mean()),
        flip_top_l2=("flip_top_l2", "mean"), flip_random=("flip_random", "mean"))
    table = per_seed.groupby(["init_seed", "condition", "k"]).mean().reset_index()
    stats = table.drop(columns="init_seed").groupby(["condition", "k"]).agg(["median", "min", "max"])
    stats.columns = [f"{c}_{s}" for c, s in stats.columns]
    table.to_csv(root / "faithfulness_table.csv", index=False)

    # Nodes whose prediction the perturbation changed: does deleting the top-attention edge(s)
    # restore the clean prediction more often than deleting random edges?
    nodes["changed"] = nodes["pred"] != nodes["clean_pred"]
    changed = wide.merge(nodes[nodes["kind"] == "top_l2"][["init_seed", "condition", "attack_seed", "k", "node", "changed"]],
                         on=["init_seed", "condition", "attack_seed", "k", "node"])
    changed = changed[changed["changed"]]
    restore = changed.groupby(["init_seed", "condition", "k"]).agg(
        n_changed=("node", "size"), restored_top_l2=("flip_top_l2", "sum"),
        restored_random_expected=("flip_random", "sum")).reset_index()
    restore["restore_rate_top_l2"] = restore["restored_top_l2"] / restore["n_changed"]
    restore["restore_rate_random"] = restore["restored_random_expected"] / restore["n_changed"]
    restore.to_csv(root / "restoration_table.csv", index=False)

    md = ["# Faithfulness deletion test", "",
          "delta = drop in the node's prediction margin after deleting k incoming edges "
          "(top_l2/top_l1 = highest layer-2/layer-1 attention, bottom_l2 = lowest, random = mean of random draws).", "",
          "## Per model (mean over nodes and perturbation seeds)", "", _markdown(table.round(4)), "",
          "## Median and min-max over models", "", _markdown(stats.round(4).reset_index()), "",
          "## Restoring predictions changed by the perturbation", "", _markdown(restore.round(4))]
    (root / "faithfulness_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print(stats[[c for c in stats.columns if c.split("_")[0] in ("delta", "top", "share", "flip")]].round(3).to_string())
    print(restore.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
