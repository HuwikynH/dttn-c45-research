"""Mean (std) over seeds of every lab metric, one table per attack; writes summary.csv next to the records."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

METRICS = ["clean_macro_f1", "evasion", "false_alarm", "induced_error", "l1_js", "l2_js", "l2_js_changed",
           "l2_js_unchanged", "l2_top3_jaccard", "edges_changed", "train_seconds",
           "k1_delta_top_l2", "k1_delta_random", "k1_top_l2_minus_random", "k1_share_top_l2_gt_random", "att_norm_entropy", "tau_value"]


def main(folder: str) -> None:
    out = Path(folder)
    frame = pd.DataFrame([r for f in sorted(out.glob("records_seed*.json")) for r in json.loads(f.read_text())])
    order = list(dict.fromkeys(frame["variant"]))
    cols = [m for m in METRICS if m in frame]
    frame[cols] = frame[cols].apply(pd.to_numeric)
    agg = frame.groupby(["attack", "eps", "variant"])[cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.insert(0, "n_seeds", frame.groupby(["attack", "eps", "variant"]).size())
    agg.reset_index().to_csv(out / "summary.csv", index=False)
    print(f"# {out.name}: seeds {sorted(frame['seed'].unique().tolist())}\n")
    for (attack, eps), part in frame.groupby(["attack", "eps"], sort=False):
        keep = [m for m in cols if part[m].notna().any() and m != "train_seconds"]
        mean = part.groupby("variant")[keep].mean().reindex(order).dropna(how="all")
        std = part.groupby("variant")[keep].std().reindex(mean.index)
        table = pd.DataFrame({c: [f"{m:.4f} ± {sd:.4f}" if pd.notna(m) else "—" for m, sd in zip(mean[c], std[c])]
                              for c in keep}, index=mean.index)
        print(f"## {attack} (eps {eps})\n")
        print("| variant | " + " | ".join(keep) + " |")
        print("|---|" + "---|" * len(keep))
        for name, row in table.iterrows():
            print(f"| {name} | " + " | ".join(row.tolist()) + " |")
        print()


if __name__ == "__main__":
    main(sys.argv[1])
