"""Exploratory fixed-FAR evaluation of the UNSW-NB15 adversarially trained models.

For each existing confirmatory seed (6--10), retrain the three AT variants with the paper config,
set a threshold from validation benign scores at 5% FPR, then evaluate once on the held-out test split.
Also run the existing 50-step L_inf attack on x_M and report evasion at the locked threshold.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "defence_lab" / "code"))
from lab import Lab, config_args, parse_variant, pgd_columns  # noqa: E402

VARIANTS = [
    "gat-at=model:gat,at:0.1",
    "gat-at-expl=model:gat,at:0.1,expl:100",
    "ia-nz-skip-at=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1,at:0.1",
]
TARGET_FPR = 0.05
EPSILON = 0.1
PGD_STEPS = 50
OUT = ROOT / "docs" / "results" / "iccies_ia" / "fixed_far_unsw"


def positive_score(model, x, edges) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(x, edges)
        return torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()


def threshold_at_fpr(scores: np.ndarray, labels: np.ndarray, target: float) -> tuple[float, float]:
    """Lowest score threshold whose validation benign FPR does not exceed target."""
    benign = scores[labels == 0]
    candidates = np.unique(benign)
    candidates = np.r_[np.nextafter(float(benign.max()), math.inf), candidates]
    feasible = [(float(np.mean(benign >= t)), float(t)) for t in candidates
                if np.mean(benign >= t) <= target + 1e-12]
    if not feasible:
        raise RuntimeError("could not find a validation threshold at the requested FPR")
    fpr, threshold = min(feasible, key=lambda pair: pair[1])
    return threshold, fpr


def metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (scores >= threshold).astype(np.int64)
    tp = int(np.sum((labels == 1) & (pred == 1)))
    fp = int(np.sum((labels == 0) & (pred == 1)))
    fn = int(np.sum((labels == 1) & (pred == 0)))
    tn = int(np.sum((labels == 0) & (pred == 0)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1_pos = 2 * precision * recall / max(precision + recall, 1e-12)
    recall_neg = tn / max(tn + fp, 1)
    f1_neg = 2 * recall_neg * (tn / max(tn + fn, 1)) / max(recall_neg + tn / max(tn + fn, 1), 1e-12)
    return {
        "fpr": fp / max(fp + tn, 1), "recall": recall, "precision": precision,
        "macro_f1": (f1_pos + f1_neg) / 2,
    }


def run_seed(seed: int, completed: set[str] | None = None, on_row=None) -> list[dict]:
    config = str(ROOT / "configs" / "paper_unsw_v2.yaml")
    args = config_args(config, seed)
    args.feature_set = "unsw_cons"
    args.drop_after = []
    args.epochs, args.patience = 1000, 50
    device = torch.device("cpu")
    lab = Lab(args, device)
    x_val, y_val = lab.data["val"]
    x_test, y_test = lab.data["test"]
    y_val = np.asarray(y_val, dtype=np.int64)
    y_test = np.asarray(y_test, dtype=np.int64)
    rows = []

    for variant_text in VARIANTS:
        spec = parse_variant(variant_text)
        if completed and spec["name"] in completed:
            continue
        started = time.perf_counter()
        print(f"seed={seed} training {spec['name']}", flush=True)
        model, train_info = lab.train(spec)
        print(f"seed={seed} trained {spec['name']} in {time.perf_counter() - started:.1f}s", flush=True)
        train_elapsed = time.perf_counter() - started
        val_scores = positive_score(model, x_val, lab.edges("val", spec["graph"]))
        test_edges = lab.edges("test", spec["graph"])
        clean_scores = positive_score(model, x_test, test_edges)
        threshold, val_fpr = threshold_at_fpr(val_scores, y_val, TARGET_FPR)
        clean_metrics = metrics(clean_scores, y_test, threshold)

        attack_rows = np.flatnonzero(y_test == 1)
        x_adv = pgd_columns(model, x_test, test_edges, attack_rows, lab.edit_cols,
                            EPSILON, PGD_STEPS, "evade")
        adv_scores = positive_score(model, x_adv, test_edges)
        clean_detected = (y_test == 1) & (clean_scores >= threshold)
        evaded = clean_detected & (adv_scores < threshold)
        attacked_metrics = metrics(adv_scores, y_test, threshold)

        row = {
            "seed": seed, "variant": spec["name"], "target_validation_fpr": TARGET_FPR,
            "threshold": threshold, "validation_fpr": val_fpr,
            "test_fpr": clean_metrics["fpr"], "test_recall": clean_metrics["recall"],
            "test_precision": clean_metrics["precision"], "test_macro_f1": clean_metrics["macro_f1"],
            "pgd_evasion": float(evaded.sum() / max(clean_detected.sum(), 1)),
            "pgd_recall": attacked_metrics["recall"], "pgd_precision": attacked_metrics["precision"],
            "clean_attack_detected": int(clean_detected.sum()), "attack_flows": int((y_test == 1).sum()),
            "train_seconds": float(train_info["train_seconds"]), "wall_seconds": train_elapsed,
            "epsilon": EPSILON, "pgd_steps": PGD_STEPS,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        if on_row is not None:
            on_row(row)
    return rows


def write_outputs(records: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metadata.json").write_text(json.dumps({
        "config": "configs/paper_unsw_v2.yaml", "seeds": sorted({r["seed"] for r in records}), "target_validation_fpr": TARGET_FPR,
        "threshold_calibration": "validation benign scores only; threshold locked before test evaluation",
        "attack": f"L_inf PGD on unsw_cons editable fields, epsilon={EPSILON}, steps={PGD_STEPS}",
        "variants": VARIANTS, "note": "Exploratory follow-up; not pre-registered and not used for model selection.",
    }, indent=2) + "\n")
    fields = list(records[0])
    with (OUT / "per_seed.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    summary = []
    for variant in [parse_variant(v)["name"] for v in VARIANTS]:
        subset = [r for r in records if r["variant"] == variant]
        out = {"variant": variant, "seeds": len(subset)}
        for key in ("validation_fpr", "test_fpr", "test_recall", "test_precision", "test_macro_f1", "pgd_evasion", "pgd_recall"):
            vals = [r[key] for r in subset]
            out[f"{key}_mean"] = statistics.mean(vals)
            out[f"{key}_sd"] = statistics.stdev(vals) if len(vals) > 1 else ""
        summary.append(out)
    with (OUT / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[6, 7, 8, 9, 10])
    parser.add_argument("--resume", action="store_true", help="keep saved rows and skip completed seed/model pairs")
    args = parser.parse_args()
    all_records = []
    if args.resume and (OUT / "per_seed.csv").exists():
        with (OUT / "per_seed.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                record = {k: (int(v) if k == "seed" or k in {"clean_attack_detected", "attack_flows", "pgd_steps"}
                              else v if k == "variant" else float(v)) for k, v in row.items()}
                all_records.append(record)
    if all_records:
        write_outputs(all_records)
    for seed in args.seeds:
        completed = {r["variant"] for r in all_records if r["seed"] == seed}
        def save_row(row):
            all_records.append(row)
            write_outputs(all_records)
        run_seed(seed, completed=completed, on_row=save_row)
    write_outputs(all_records)
    print(f"Saved fixed-FAR results to {OUT}", flush=True)


if __name__ == "__main__":
    main()
