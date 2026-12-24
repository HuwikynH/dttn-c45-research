"""Per-run diagnosis of clean behaviour and evasion under random edge perturbations.

Usage:
  PYTHONPATH=src python scripts/diagnose_runs.py --baseline-dir artifacts/X/baseline \
      --attack-dir artifacts/X/attacks --output-dir artifacts/X/diagnosis
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from xai_robustness.attacks import perturb_edges
from xai_robustness.graph import edge_index_to_pairs
from xai_robustness.metrics import classification_metrics
from xai_robustness.model import model_from_checkpoint


def _load(run_dir: Path):
    ckpt = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    model = model_from_checkpoint(ckpt)
    model.eval()
    split = np.load(run_dir / "pilot_split.npz")
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    return model, split, metrics


def _logits(model, x, edges) -> np.ndarray:
    with torch.no_grad():
        return model(x, edges).numpy()


def _layer2_source_scores(model, x, edges) -> np.ndarray:
    """Per-node source term a_src . W h_j of layer-2 GAT attention (mean over heads).

    A node with a high source score captures most of the softmax attention of any
    target it is connected to, whatever that target's own features are.
    """
    conv = getattr(model, "conv2", None)
    conv = getattr(conv, "conv", conv)  # self-anchored layers wrap a GATConv
    if not hasattr(conv, "att_src"):
        return np.full(x.shape[0], np.nan)  # no attention (GraphSAGE, MLP)
    with torch.no_grad():
        h = model.embed(x, edges)
        wh = conv.lin(h) if getattr(conv, "lin", None) is not None else conv.lin_src(h)
        return (wh.view(-1, conv.heads, conv.out_channels) * conv.att_src).sum(-1).mean(-1).numpy()


def _neighbours(edges: torch.Tensor, n: int) -> list[set[int]]:
    result = [set() for _ in range(n)]
    for a, b in edge_index_to_pairs(edges):
        result[a].add(b)
        result[b].add(a)
    return result


def _attention_on(layer2, target: int, sources: list[int]) -> float:
    """Total layer-2 attention the target node gives to the listed source nodes."""
    if layer2 is None:
        return float("nan")
    src, dst, weights = layer2
    return float(weights[(dst == target) & np.isin(src, sources)].sum()) if sources else 0.0


def diagnose_run(run_dir: Path, attack_rows: pd.DataFrame) -> tuple[dict, list[dict]]:
    model, split, metrics = _load(run_dir)
    x = torch.from_numpy(split["x_test"])
    y = split["y_test"]
    edges = torch.from_numpy(split["edge_index_test"]).long()
    raw = split["raw_label_test"] if "raw_label_test" in split.files else np.full(len(y), "?")
    n = len(y)
    logits = _logits(model, x, edges)
    pred = logits.argmax(-1)
    margin = logits[:, 1] - logits[:, 0]  # >0 means "attack"
    self_only = _logits(model, x, torch.empty((2, 0), dtype=torch.long)).argmax(-1)
    neigh = _neighbours(edges, n)
    pairs = edge_index_to_pairs(edges)
    same = np.mean([y[a] == y[b] for a, b in pairs])
    attack = y == 1
    detected = attack & (pred == 1)
    benign_neigh_frac = np.array([np.mean([y[j] == 0 for j in nb]) if nb else np.nan for nb in neigh])
    run = metrics["run"]
    fingerprint = hashlib.sha1(split["x_test"].tobytes() + y.tobytes()).hexdigest()[:10]
    attack_types = pd.Series(raw[attack]).value_counts()
    src_score = _layer2_source_scores(model, x, edges)
    summary = {
        "run": run_dir.name,
        "data_seed": run.get("data_seed", run["seed"]), "init_seed": run.get("init_seed", run["seed"]),
        "test_fingerprint": fingerprint,
        **{f"clean_{k}": v for k, v in metrics["metrics"].items()},
        "best_epoch": run["best_epoch"], "best_val_loss": run.get("best_val_loss"),
        "epochs_completed": run["epochs_completed"],
        "self_only_accuracy": classification_metrics(y, self_only)["accuracy"],
        "self_only_attack_recall": classification_metrics(y, self_only)["attack_recall"],
        "graph_edge_homophily": float(same),
        "attack_nodes_benign_neighbour_frac": float(np.nanmean(benign_neigh_frac[attack])),
        # Clean-data indicator: >0 means benign nodes attract layer-2 attention more than attack nodes.
        "l2_src_score_gap_benign_minus_attack": float(np.median(src_score[y == 0]) - np.median(src_score[y == 1])),
        "detected_attack_margin_median": float(np.median(margin[detected])),
        "detected_attack_margin_lt1_frac": float(np.mean(margin[detected] < 1.0)),
        "n_attack_test": int(attack.sum()), "n_detected_clean": int(detected.sum()),
        "top_attack_types": "; ".join(f"{k}:{v}" for k, v in attack_types.head(5).items()),
    }
    evaded_rows = []
    for row in attack_rows.itertuples():
        if row.mode not in ("add", "delete", "cross", "cross_near"):
            continue  # per-node evasion details are only reconstructed for edge perturbations
        attacked, _ = perturb_edges(edges, n, row.budget_fraction, row.mode, int(row.attack_seed), labels=y,
                                    features=split["x_test"])
        with torch.no_grad():
            new_logits, attention = model(x, attacked, return_attention=True)
        new_pred = new_logits.numpy().argmax(-1)
        layer2 = (*attention[1][0].numpy(), attention[1][1].mean(-1).numpy()) if attention else None
        new_neigh = _neighbours(attacked, n)
        for i in np.flatnonzero(detected & (new_pred == 0)):
            added = new_neigh[i] - neigh[i]
            removed = neigh[i] - new_neigh[i]
            evaded_rows.append({
                "run": run_dir.name, "attack_seed": int(row.attack_seed), "mode": row.mode,
                "budget_fraction": row.budget_fraction, "node": int(i), "raw_label": str(raw[i]),
                "clean_margin": float(margin[i]),
                "n_edges_added": len(added), "n_benign_added": int(sum(y[j] == 0 for j in added)),
                "n_edges_removed": len(removed), "clean_degree": len(neigh[i]),
                "clean_benign_neighbour_frac": float(benign_neigh_frac[i]),
                "l2_attention_on_added_benign": _attention_on(layer2, i, [j for j in added if y[j] == 0]),
            })
    return summary, evaded_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--attack-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    attacks = pd.DataFrame(json.loads((Path(args.attack_dir) / "attack_metrics.json").read_text()))
    attacks["run_name"] = attacks["run"].map(lambda p: Path(p).name)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summaries, evaded = [], []
    for run_dir in sorted(p.parent for p in Path(args.baseline_dir).glob("*/model.pt")):
        rows = attacks[attacks["run_name"] == run_dir.name]
        summary, ev = diagnose_run(run_dir, rows)
        summaries.append(summary)
        evaded.extend(ev)
    per_run = pd.DataFrame(summaries)
    wanted = ["run_name", "data_seed", "init_seed", "attack_seed", "mode", "budget_fraction",
              "changed_pairs", "n_perturbed_nodes", "mean_l2_shift_std", "n_attack_test", "n_detected_clean",
              "n_evaded", "evasion_rate", "n_benign_correct_clean", "n_benign_to_attack", "attacked_accuracy",
              "prediction_flip_rate", "l1_node_js_mean", "l1_node_topk_jaccard_mean",
              "l1_node_js_changed_mean", "l1_node_topk_jaccard_changed_mean"]
    per_attack = attacks[[c for c in wanted if c in attacks]]  # edge- and feature-attack records differ
    evaded_df = pd.DataFrame(evaded)
    per_run.to_csv(out / "per_run.csv", index=False)
    per_attack.to_csv(out / "per_attack.csv", index=False)
    evaded_df.to_csv(out / "evaded_nodes.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print(per_run.drop(columns=["top_attack_types"]).round(4).to_string(index=False))
    print(per_attack.round(4).to_string(index=False))
    if not evaded_df.empty:
        print(evaded_df.groupby(["run", "raw_label"]).size().rename("evasions").to_string())
    print(f"Saved diagnosis to {out.resolve()}")


if __name__ == "__main__":
    main()
