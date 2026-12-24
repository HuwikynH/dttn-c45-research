#!/usr/bin/env python3
"""Compare archived GAT explanations on an exactly matched test split across init seeds.

This is a descriptive pilot analysis, with no training and no inference about DGSA/IA.
Run from the repository root; the output directory can already contain its design README.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from xai_robustness.metrics import classification_metrics, js_distance  # noqa: E402
from xai_robustness.model import model_from_checkpoint  # noqa: E402

SEEDS = tuple(range(7, 17))


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_sha(array: np.ndarray) -> str:
    a = np.asarray(array)
    h = hashlib.sha256()
    h.update(json.dumps([str(a.dtype), list(a.shape)]).encode())
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


def require_same_split(reference: dict, candidate: dict) -> None:
    if set(reference) != set(candidate):
        raise ValueError("Different split fields")
    for key in reference:
        if array_sha(reference[key]) != array_sha(candidate[key]):
            raise ValueError(f"Split alignment mismatch: {key}")


def profiles(edges, alpha, n: int, tolerance=1e-6) -> list[dict]:
    edges = np.asarray(edges)
    weights = np.asarray(alpha, dtype=np.float64).mean(axis=-1)
    buckets = [[] for _ in range(n)]
    for (src, dst), weight in zip(edges.T, weights):
        if src != dst:
            if not 0 <= src < n or not 0 <= dst < n or not np.isfinite(weight) or weight < 0:
                raise ValueError("Invalid attention edge or weight")
            buckets[int(dst)].append((int(src), float(weight)))
    result = []
    for bucket in buckets:
        if len({src for src, _ in bucket}) != len(bucket):
            raise ValueError("Duplicate incoming attention edge")
        total = sum(w for _, w in bucket)
        if total <= 0:
            result.append({"weights": {}, "top": set(), "wide": set(), "tie": False})
            continue
        items = sorted(((i, w / total) for i, w in bucket), key=lambda v: (-v[1], v[0]))
        k = min(3, len(items))
        threshold = items[k - 1][1] - tolerance
        result.append({"weights": dict(items), "top": {i for i, _ in items[:k]},
                       "wide": {i for i, w in items if w >= threshold},
                       "tie": len(items) > 3 and abs(items[2][1] - items[3][1]) <= tolerance})
    return result


def _jac(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def compare(left: list[dict], right: list[dict]) -> dict:
    if len(left) != len(right):
        raise ValueError("Different node counts")
    shifts, exact, wide, changes, js_no_tie, jac_no_tie = [], [], [], [], [], []
    tied = missing = 0
    for a, b in zip(left, right):
        if not a["weights"] or not b["weights"]:
            missing += 1
            continue
        keys = sorted(a["weights"].keys() | b["weights"].keys())
        shift = js_distance(np.array([a["weights"].get(k, 0) for k in keys]),
                            np.array([b["weights"].get(k, 0) for k in keys]))
        jac = _jac(a["top"], b["top"])
        shifts.append(shift)
        exact.append(jac)
        wide.append(_jac(a["wide"], b["wide"]))
        changes.append(a["top"] != b["top"])
        if a["tie"] or b["tie"]:
            tied += 1
        else:
            js_no_tie.append(shift)
            jac_no_tie.append(jac)
    mean = lambda v: float(np.mean(v)) if v else None
    return {"n_nodes": len(left), "n_comparable": len(shifts), "n_unavailable": missing,
            "js_mean": mean(shifts), "top3_jaccard_mean": mean(exact),
            "top3_changed_fraction": mean(changes), "tie_inclusive_jaccard_mean": mean(wide),
            "n_tie_either": tied, "tie_fraction_either": tied / len(shifts) if shifts else None,
            "n_no_tie": len(js_no_tie), "js_mean_no_tie": mean(js_no_tie),
            "top3_jaccard_mean_no_tie": mean(jac_no_tie)}


def restore_predictions(checkpoint: dict, split: dict, attention, metrics: dict):
    """Only use reconstructed predictions if both saved metrics and attention match."""
    model = model_from_checkpoint(checkpoint).eval()
    with torch.no_grad():
        logits, rebuilt = model(torch.from_numpy(split["x_test"]),
                                torch.from_numpy(split["edge_index_test"]), return_attention=True)
    for (saved_edges, saved_alpha), (edges, alpha) in zip(attention, rebuilt):
        if not torch.equal(saved_edges, edges) or not torch.allclose(saved_alpha, alpha, atol=1e-6, rtol=1e-5):
            raise ValueError("Rebuilt attention differs from archived attention")
    pred = logits.argmax(-1).numpy()
    measured = classification_metrics(split["y_test"], pred)
    for field, value in metrics["metrics"].items():
        if field in measured and not np.isclose(measured[field], value, atol=1e-12, rtol=1e-10):
            raise ValueError(f"Restored prediction metric differs: {field}")
    return pred


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(source: Path, out: Path) -> dict:
    torch.set_num_threads(2)
    models, per_seed, provenance = {}, [], {}
    reference_split = reference_checkpoint = reference_attention = None
    for seed in SEEDS:
        directory = source / f"data9_init{seed}"
        if seed == 9 and not directory.is_dir():
            directory = source / "seed_9"
        metrics = json.loads((directory / "metrics.json").read_text())
        if metrics["run"]["data_seed"] != 9 or metrics["run"]["init_seed"] != seed:
            raise ValueError(f"Unexpected data/init seed: {directory}")
        with np.load(directory / "pilot_split.npz", allow_pickle=False) as archive:
            split = {k: archive[k].copy() for k in archive.files}
        required = {"x_test", "y_test", "raw_label_test", "edge_index_test"}
        if not required.issubset(split):
            raise ValueError(f"Missing split identity fields: {directory}")
        checkpoint = torch.load(directory / "model.pt", weights_only=True, map_location="cpu")
        signature = {k: checkpoint[k] for k in ["preprocessor", "feature_columns", "neighbors", "metric", "symmetric",
                                               "in_channels", "hidden_channels", "heads", "dropout"]}
        signature.update({k: checkpoint.get(k) for k in ["model_kind", "anchor_min", "gate_gamma"]})
        signature = json.dumps(signature, sort_keys=True, ensure_ascii=False)
        if checkpoint.get("data_seed") != 9 or checkpoint.get("init_seed") != seed:
            raise ValueError(f"Checkpoint seed does not match metadata: {directory}")
        attention = torch.load(directory / "attention_test.pt", weights_only=True, map_location="cpu")
        if len(attention) != 2:
            raise ValueError("Expected two-layer GAT")
        edges, alpha = attention[-1]
        e = edges.numpy()
        neighbours = {(int(s), int(d)) for s, d in e.T if s != d}
        expected = {(int(s), int(d)) for s, d in split["edge_index_test"].T if s != d}
        if neighbours != expected:
            raise ValueError(f"Attention/split graph mismatch: {directory}")
        if reference_split is None:
            reference_split, reference_checkpoint = split, signature
            reference_attention = [layer[0].clone() for layer in attention]
        else:
            require_same_split(reference_split, split)
            if signature != reference_checkpoint:
                raise ValueError(f"Different preprocessing or graph config: {directory}")
            if any(not torch.equal(a, layer[0]) for a, layer in zip(reference_attention, attention)):
                raise ValueError(f"Different attention edge order: {directory}")
        profile = profiles(e, alpha.numpy(), len(split["y_test"]))
        pred_error = None
        try:
            prediction = restore_predictions(checkpoint, split, attention, metrics)
        except (ValueError, RuntimeError, KeyError) as exc:
            prediction, pred_error = None, str(exc)
        models[seed] = (profile, prediction)
        per_seed.append({"init_seed": seed, "data_seed": 9, "n_test": len(profile),
                         **metrics["metrics"], "n_rank3_ties": sum(p["tie"] for p in profile),
                         "prediction_reconstruction": "matched" if prediction is not None else "unavailable"})
        provenance[str(seed)] = {"directory": str(directory),
                                 "files": {n: file_sha(directory / n) for n in
                                           ["metrics.json", "pilot_split.npz", "attention_test.pt", "model.pt"]},
                                 "split_arrays": {k: array_sha(v) for k, v in split.items()},
                                 "prediction_error": pred_error}
    pairs = []
    for a, b in itertools.combinations(SEEDS, 2):
        pa, pred_a = models[a]
        pb, pred_b = models[b]
        agreement = float(np.mean(pred_a == pred_b)) if pred_a is not None and pred_b is not None else None
        pairs.append({"init_seed_a": a, "init_seed_b": b, **compare(pa, pb),
                      "prediction_agreement": agreement})
    fields = ["js_mean", "top3_jaccard_mean", "top3_changed_fraction", "tie_inclusive_jaccard_mean",
              "tie_fraction_either", "js_mean_no_tie", "top3_jaccard_mean_no_tie", "prediction_agreement"]
    summary = []
    for field in fields:
        values = [row[field] for row in pairs if row[field] is not None]
        summary.append({"metric": field, "n_pairs_available": len(values),
                        "mean": float(np.mean(values)) if values else None,
                        "sd_across_dependent_pairs": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                        "min": min(values) if values else None, "max": max(values) if values else None})
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "per_pair.csv", pairs)
    write_csv(out / "per_seed.csv", per_seed)
    write_csv(out / "summary.csv", summary)
    manifest = {"schema_version": 1, "analysis": "descriptive_fixed_split_init_consistency_pilot_gat",
                "script_sha256": file_sha(Path(__file__)), "seeds": list(SEEDS), "data_seed": 9,
                "n_models": len(models), "n_pairs": len(pairs), "n_test": len(reference_split["y_test"]),
                "identity": "All saved test arrays, preprocessing, feature order and attention edge order match exactly",
                "source": str(source), "sources": provenance,
                "run_config_sha256": file_sha(source / "run_config.json"),
                "outputs": {n: file_sha(out / n) for n in ["per_pair.csv", "per_seed.csv", "summary.csv"]},
                "interpretation": "Pairs share models and flows; pair SD is descriptive. Does not establish DGSA/IA consistency."}
    (out / "provenance.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return {"n_models": len(models), "n_pairs": len(pairs), "n_test": len(reference_split["y_test"]),
            "summary": summary}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/init_sweep_data9_20261014_1041/baseline"))
    parser.add_argument("--out", type=Path, default=Path("docs/results/thesis_init_consistency"))
    args = parser.parse_args()
    print(json.dumps(summarize(args.source, args.out), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
