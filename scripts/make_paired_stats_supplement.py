"""Create seed-paired bootstrap CIs from the frozen R12 per-seed records."""
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/paper/iccies2027_ia/supplement_paired_ci.csv"
BASELINES = {
    "gat": "GAT",
    "gat-jac": "Jaccard-GAT",
    "gnnguard": "GNNGuard",
    "lipgat": "LipschitzNorm-GAT",
    "dgsa": "DGSA-GAT",
    "gat-jac-skip": "Jaccard-GAT + self path",
    "gnnguard-skip": "GNNGuard + self path",
    "dgsa-skip": "DGSA-GAT + self path",
    "gat-at": "GAT + AT",
    "gat-at-expl": "GAT + AT + reg.",
}
IA = "ia-nz-skip"
RESAMPLES = np.asarray(list(itertools.product(range(5), repeat=5)), dtype=np.int8)


def load_seed(dataset: str, seed: int) -> dict[str, list[dict]]:
    path = ROOT / f"defence_lab/results/R12_final_{dataset}/records_seed{seed}.json"
    data = json.loads(path.read_text())
    grouped: dict[str, list[dict]] = {}
    for row in data:
        grouped.setdefault(row["variant"], []).append(row)
    return grouped


def val_for(grouped: dict[str, list[dict]], variant: str, metric: str, dataset: str) -> float:
    rows = grouped[variant]
    if metric == "macro_f1":
        row = next(r for r in rows if r["attack"] == "clean")
        return float(row["clean_macro_f1"])
    eps = 0.25 if dataset == "ciciot" else 0.1
    row = next(r for r in rows if r["attack"] == "linfM_rebuild" and abs(float(r["eps"]) - eps) < 1e-9)
    return float(row["evasion"])


def main() -> None:
    out_rows = []
    for dataset in ("ciciot", "unsw"):
        seed_data = {seed: load_seed(dataset, seed) for seed in range(6, 11)}
        for baseline, label in BASELINES.items():
            for metric in ("macro_f1", "ev_M"):
                if any(IA not in g or baseline not in g for g in seed_data.values()):
                    continue
                diffs = np.array([
                    (val_for(g, IA, "macro_f1" if metric == "macro_f1" else "ev_M", dataset)
                     - val_for(g, baseline, "macro_f1" if metric == "macro_f1" else "ev_M", dataset)) * 100
                    for g in seed_data.values()
                ], dtype=float)
                boot = diffs[RESAMPLES].mean(axis=1)
                low, high = np.percentile(boot, [2.5, 97.5])
                out_rows.append({
                    "dataset": "CICIoT2023" if dataset == "ciciot" else "UNSW-NB15",
                    "contrast": f"IA-DGSA-GAT minus {label}",
                    "metric": "clean_macro_F1" if metric == "macro_f1" else "evasion_under_PGD_on_M",
                    "n_paired_seeds": 5,
                    "mean_paired_difference_pp": float(diffs.mean()),
                    "bootstrap_95_low_pp": float(low),
                    "bootstrap_95_high_pp": float(high),
                    "bootstrap_method": "paired seed resampling; all 5^5 resamples enumerated",
                    "seed_ids": "6-10",
                })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"Wrote {len(out_rows)} paired comparisons to {OUT}")


if __name__ == "__main__":
    main()
