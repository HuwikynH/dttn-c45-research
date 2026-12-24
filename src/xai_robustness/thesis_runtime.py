"""Portable, CPU-first thesis model bundles and offline robustness evaluation.

The model architectures and attacks are imported from the existing experiment code.
No conference manuscript or publication-export script is needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import cli
from .attacks import perturb_edges
from .edge_adversary import adaptive_edge_insertion
from .feature_pgd import pgd_feature_attack
from .graph import build_knn_edge_index, edge_index_to_pairs
from .metrics import classification_metrics, js_distance

ROOT = Path(__file__).resolve().parents[2]
LAB_DIR = ROOT / "defence_lab" / "code"
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))
from lab import (EDITABLE, Lab, assemble_lab_model, config_args, parse_variant, pgd_columns)  # noqa: E402

VERSION = 1
PRESETS = {
    "gat": "gat=model:gat",
    "dgsa": "dgsa=model:dgsa-gat",
    "ia": "ia=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1",
    "gat-at": "gat-at=model:gat,at:0.25",
    "dgsa-at": "dgsa-at=model:dgsa-gat,at:0.25",
    "ia-at": "ia-at=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1,at:0.25",
}
SCENARIOS = ("clean", "edge_cross", "edge_adaptive", "edge_delete", "valid_pgd", "linf_m", "explain_m")
DEFENSES = ("none", "q99")
JOINT_GROUPS = ("retained_unchanged", "retained_changed", "evaded_unchanged", "evaded_changed")


def tensor_digest(*values):
    """Hash array shapes, dtypes and values in their supplied order."""
    digest = hashlib.sha256()
    for value in values:
        array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
        array = np.ascontiguousarray(array)
        digest.update(json.dumps({"dtype": str(array.dtype), "shape": array.shape}, sort_keys=True).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fingerprint(x: np.ndarray, families: np.ndarray) -> str:
    h = hashlib.sha256(np.asarray(x, dtype="<f4").tobytes())
    h.update(json.dumps(families.tolist(), ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def _fresh_dir(path: Path) -> None:
    if path.exists():
        raise ValueError(f"Output already exists: {path}. Choose a new directory; existing results are preserved.")
    path.mkdir(parents=True)


def _source_files() -> dict[str, str]:
    names = ["defence_lab/code/lab.py", "defence_lab/code/baselines.py"]
    names += [f"src/xai_robustness/{n}.py" for n in
              ("model", "data", "graph", "attacks", "edge_adversary", "metrics", "feature_pgd", "thesis_runtime")]
    return {n: sha256(ROOT / n) for n in names}


def prepare_bundle(config: Path, out: Path, models=("gat", "dgsa", "ia"), seed=6,
                   max_per_class=None, epochs=None, feature_set="ciciot_cons") -> dict:
    """Fit a demo bundle once, preserving models and the exact held-out evaluation batch."""
    if not models or len(set(models)) != len(models) or any(m not in PRESETS for m in models):
        raise ValueError("Choose unique model presets from: " + ", ".join(PRESETS))
    args = config_args(str(config), seed)
    args.cpu = True
    args.feature_set = feature_set
    args.knn_backend = "torch"
    args.stable_knn_ties = True
    if max_per_class is not None:
        if max_per_class < 20:
            raise ValueError("--max-per-class must be at least 20")
        args.max_per_class = max_per_class
    if epochs is not None:
        args.epochs = epochs
    if args.epochs < 1 or args.patience < 1:
        raise ValueError("Epochs and patience must be positive")
    for attr in ("csv", "test_csv"):
        values = getattr(args, attr, None)
        if values:
            resolved = [str((ROOT / p).resolve()) if not Path(p).is_absolute() else str(p)
                        for p in cli._as_list(values)]
            if any(not Path(p).is_file() for p in resolved):
                raise ValueError(f"Dataset missing: {resolved}. Set dataset.path or mount the data volume.")
            setattr(args, attr, resolved)
    _fresh_dir(out)
    status_path = out / "preparation.json"
    write_json(status_path, {"status": "running", "started_at": cli._now()})
    try:
        lab = Lab(args, torch.device("cpu"))
        x, y = lab.data["test"]
        families = np.asarray(lab.raw_test).astype(str)
        write_json(out / "preprocessor.json", lab.preprocessor)
        arrays = {"x": x.cpu().numpy(), "y": y, "family": families,
                  "edges_all": lab.edges_all["test"].cpu().numpy(),
                  "edges_inv": lab.edges_inv["test"].cpu().numpy()}
        entries = {}
        for name in models:
            print(f"[prepare] {name}, seed={seed}, CPU", flush=True)
            spec = parse_variant(PRESETS[name])
            if spec["at"] > 0 and feature_set.startswith("unsw"):
                spec["at"] = 0.1
            model, train_info = lab.train(spec)
            with torch.no_grad():
                logits = model(x, lab.edges("test", spec["graph"]))
            arrays[f"logits_{name}"] = logits.cpu().numpy()
            checkpoint = f"{name}.pt"
            torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, out / checkpoint)
            xt, _ = lab.data["train"]
            et = lab.edges("train", spec["graph"])
            space = xt[:, lab.inv_cols] if spec["graph"] == "inv" else xt
            lengths = (space[et[0]] - space[et[1]]).norm(dim=-1)
            threshold = float(torch.quantile(lengths, 0.99)) if lengths.numel() else 0.0
            entries[name] = {"spec": spec, "checkpoint": checkpoint, "training": train_info,
                             "q99_train_edge_length": threshold,
                             "clean_metrics": classification_metrics(y, logits.argmax(-1).cpu().numpy())}
        np.savez_compressed(out / "test_split.npz", **arrays)
        files = ["preprocessor.json", "test_split.npz"] + [e["checkpoint"] for e in entries.values()]
        sources = list(dict.fromkeys(args.csv + (args.test_csv or [])))
        meta = {
            "schema_version": VERSION, "status": "complete", "created_at": cli._now(),
            "purpose": "thesis_demo_reconstruction", "dataset_kind": "offline_feature_csv",
            "note": "New demo fits; not the archived final research checkpoints or deployment evidence.",
            "seed": seed, "feature_set": feature_set, "feature_columns": lab.columns,
            "invariant_columns": lab.inv_cols, "editable_columns": lab.edit_cols,
            "args": {k: v for k, v in vars(args).items() if not callable(v)}, "models": entries,
            "graph": {"neighbors_argument": args.neighbors, "requested_other_neighbors": args.neighbors + 1,
                      "metric": args.metric, "symmetric": args.symmetric, "backend": "torch", "device": "cpu",
                      "stable_ties": True, "distance_layout": "contiguous", "tie_rule": "distance_then_node_index"},
            "split_sizes": {k: len(v[1]) for k, v in lab.data.items()},
            "split_fingerprint": fingerprint(arrays["x"], families),
            "environment": cli._environment(torch.device("cpu")),
            "source_files": _source_files(), "dataset_files": {p: sha256(Path(p)) for p in sources},
            "files": {p: sha256(out / p) for p in files},
        }
        write_json(out / "bundle.json", meta)
        write_json(status_path, {"status": "complete", "finished_at": cli._now()})
        return meta
    except Exception as exc:
        write_json(status_path, {"status": "failed", "error": str(exc), "finished_at": cli._now()})
        raise


class ThesisBundle:
    """CPU inference interface. Construction does not train or access original CSV files."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "bundle.json").read_text(encoding="utf-8"))
        if self.meta.get("schema_version") != VERSION or self.meta.get("status") != "complete":
            raise ValueError("Unsupported or incomplete thesis bundle")
        for name, expected in self.meta["files"].items():
            p = (self.path / name).resolve()
            if not p.is_relative_to(self.path.resolve()) or not p.is_file() or sha256(p) != expected:
                raise ValueError(f"Bundle file missing or checksum mismatch: {name}")
        self.preprocessor = json.loads((self.path / "preprocessor.json").read_text(encoding="utf-8"))
        self.columns = self.meta["feature_columns"]
        if self.preprocessor["kept_columns"] != self.columns:
            raise ValueError("Feature order does not match saved preprocessing")
        with np.load(self.path / "test_split.npz", allow_pickle=False) as data:
            self.reference = {k: data[k].copy(order="K") for k in data.files}
        if fingerprint(self.reference["x"], self.reference["family"]) != self.meta["split_fingerprint"]:
            raise ValueError("Held-out batch fingerprint mismatch")
        self._models = {}

    def load_model(self, name: str):
        if name not in self.meta["models"]:
            raise ValueError(f"Model {name!r} is not in the bundle")
        if name not in self._models:
            entry = self.meta["models"][name]
            # C45: dựng lại kiến trúc và nạp trọng số đã học từ checkpoint.
            model = assemble_lab_model(entry["spec"], argparse.Namespace(**self.meta["args"]),
                                       len(self.columns), self.meta["invariant_columns"])
            state = torch.load(self.path / entry["checkpoint"], map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            self._models[name] = model.eval()
        return self._models[name]

    def transform_frame(self, frame: pd.DataFrame) -> torch.Tensor:
        missing = sorted(set(self.columns) - set(frame.columns))
        if missing:
            raise ValueError("Missing model features: " + ", ".join(missing))
        values = frame[self.columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64, copy=True)
        values[~np.isfinite(values)] = np.nan
        row, col = np.nonzero(np.isnan(values))
        values[row, col] = np.asarray(self.preprocessor["medians"])[col]
        # C45: chuẩn hóa batch bằng thống kê đã lưu từ tập huấn luyện.
        x = (values - np.asarray(self.preprocessor["scaler_mean"])) / np.asarray(self.preprocessor["scaler_scale"])
        if not np.isfinite(x).all():
            raise ValueError("Non-finite features after preprocessing")
        return torch.from_numpy(x.astype(np.float32))

    def graph(self, x: torch.Tensor, name: str) -> torch.Tensor:
        # C45: kNN chọn cạnh dựa trên khoảng cách. IA dựng kNN trên các cột z.
        space = self.meta["models"][name]["spec"]["graph"]
        z = x[:, self.meta["invariant_columns"]] if space == "inv" else x
        a = self.meta["graph"]
        return build_knn_edge_index(z.detach().cpu().numpy(), neighbors=a["neighbors_argument"],
                                    metric=a["metric"], symmetric=a["symmetric"], backend="torch", device="cpu",
                                    stable_ties=a.get("stable_ties", False))

    def effective_graph(self, x, edges, name, defense):
        if defense == "none":
            return edges
        if defense != "q99":
            raise ValueError(f"Unknown defense: {defense}")
        space = self.meta["models"][name]["spec"]["graph"]
        z = x[:, self.meta["invariant_columns"]] if space == "inv" else x
        lengths = (z[edges[0]] - z[edges[1]]).norm(dim=-1)
        # C45: q99 so chiều dài cạnh với phân vị 99% đã tính trên đồ thị train.
        return edges[:, lengths <= self.meta["models"][name]["q99_train_edge_length"]]

    def predict(self, name: str, frame: pd.DataFrame, defense="none"):
        """Predict a whole flow window; graph context is required, not independent single-row inference."""
        x = self.transform_frame(frame)
        if len(x) < 2:
            raise ValueError("Provide at least two flows for a graph window")
        edges = self.effective_graph(x, self.graph(x, name), name, defense)
        with torch.no_grad():
            return self.load_model(name)(x, edges, return_attention=True)


def attention_profiles(attention, n: int) -> list[dict]:
    """Last-layer, head-averaged neighbour weights; exclude self then normalise.

    Rank by descending weight and node index. Report rank-3/4 ties separately.
    """
    edges, alpha = attention[-1]
    src, dst = edges.detach().cpu().numpy()
    weights = alpha.detach().float().mean(-1).cpu().numpy()
    buckets = [[] for _ in range(n)]
    for s, d, w in zip(src.tolist(), dst.tolist(), weights.tolist()):
        if s != d:
            buckets[d].append((s, max(0.0, w)))
    profiles = []
    for rows in buckets:
        total = sum(w for _, w in rows)
        if total <= 0:
            profiles.append({"weights": {}, "top": [], "tie_at_3": False,
                             "status": "no_neighbours" if not rows else "no_neighbour_weight"})
            continue
        rows = sorted(((s, w / total) for s, w in rows), key=lambda r: (-r[1], r[0]))
        profiles.append({"weights": dict(rows), "top": rows[:3], "status": "available",
                         "tie_at_3": len(rows) > 3 and abs(rows[2][1] - rows[3][1]) <= 1e-6})
    return profiles


def compare_profiles(left: dict, right: dict) -> dict:
    # C45: JS so phân bố trọng số, Jaccard so hai tập ID trong top-3.
    a, b = left["weights"], right["weights"]
    top_a, top_b = {k for k, _ in left["top"]}, {k for k, _ in right["top"]}
    union = top_a | top_b
    keys = sorted(set(a) | set(b))
    js = js_distance(np.array([a.get(k, 0) for k in keys]), np.array([b.get(k, 0) for k in keys])) if a and b else None
    return {"js": js, "top3_jaccard": len(top_a & top_b) / len(union) if union else 1.0,
            "top3_changed": top_a != top_b, "neighbour_set_changed": set(a) != set(b),
            "attention_changed_above_1e_6": js > 1e-6 if js is not None else None,
            "clean_status": left["status"], "attacked_status": right["status"],
            "clean_tie_at_3": left["tie_at_3"], "attacked_tie_at_3": right["tie_at_3"]}


def joint_group(truth: int | None, clean: int, attacked: int, explanation_changed: bool):
    if truth != 1 or clean != 1:
        return None
    return ("evaded" if attacked == 0 else "retained") + ("_changed" if explanation_changed else "_unchanged")


def _batch(bundle: ThesisBundle, csv: Path | None):
    if csv is None:
        r = bundle.reference
        return torch.from_numpy(r["x"]), r["y"], r["family"], "saved_test_batch"
    is_json = Path(csv).suffix.lower() == '.json'
    if is_json:
        from .json_inputs import read_json_batch
        source = read_json_batch(csv, bundle.columns)
        frame = pd.DataFrame([f['features'] for f in source['flows']], columns=bundle.columns)
        frame[bundle.meta['args']['label_column']] = [f['evaluation']['family'] for f in source['flows']]
    else:
        frame = pd.read_csv(csv)
    x = bundle.transform_frame(frame)
    label_col = bundle.meta["args"]["label_column"]
    if label_col and label_col in frame:
        if frame[label_col].isna().any():
            raise ValueError("Evaluation labels cannot be missing")
        families = frame[label_col].astype(str).to_numpy()
        tokens = bundle.meta["args"]["benign_tokens"]
        y = np.array([0 if any(t.lower() in f.lower() for t in tokens) else 1 for f in families])
        if is_json and y.tolist() != [f['evaluation']['truth'] for f in source['flows']]:
            raise ValueError('JSON truth labels disagree with the saved benign-label rule')
    else:
        families, y = np.full(len(frame), "", dtype=str), None
    return x, y, families, "external_json_batch" if is_json else "external_csv_batch"


def _attack(bundle, model, x, clean_edges, original_edges, y, scenario, epsilon, steps, budget, seed,
            *, model_name=None, defense="none", threshold=.5, audit=None):
    if scenario == "clean":
        return x.clone(), original_edges.clone()
    if y is None:
        raise ValueError(f"Scenario {scenario} needs offline ground-truth labels; use clean for unlabeled inference")
    if scenario == "edge_adaptive":
        space = bundle.meta["models"][model_name]["spec"]["graph"]
        z = x[:, bundle.meta["invariant_columns"]] if space == "inv" else x
        edges, details = adaptive_edge_insertion(
            model, x, original_edges, y, space=z,
            effective_graph=lambda e: bundle.effective_graph(x, e, model_name, defense),
            budget_fraction=budget, rounds=min(steps, 8), seed=seed, threshold=threshold)
        if audit is not None:
            audit.update(details)
        return x.clone(), edges
    if scenario in ("edge_cross", "edge_delete"):
        if not 0 <= budget <= 1:
            raise ValueError("Edge budget must be between 0 and 1")
        mode = "cross" if scenario == "edge_cross" else "delete"
        if mode == "cross" and (not np.any(y == 0) or not np.any(y == 1)):
            raise ValueError("edge_cross needs both benign and attack labels in the evaluation batch")
        edges, _ = perturb_edges(original_edges, len(x), budget, mode, seed, labels=y)
        return x.clone(), edges
    attack_rows = np.flatnonzero(y == 1)
    if not len(attack_rows):
        return x.clone(), original_edges.clone()
    if scenario == "valid_pgd":
        if not bundle.meta["feature_set"].startswith("ciciot"):
            raise ValueError("valid_pgd uses the CICIoT feature editor; choose linf_m for this bundle")
        new, _ = pgd_feature_attack(model, x, clean_edges, attack_rows, bundle.preprocessor, epsilon, steps)
        fixed = [i for i, name in enumerate(bundle.columns) if name not in EDITABLE]
        new[:, fixed] = x[:, fixed]  # preserve non-edited fields bit-for-bit, including scaler round trips
    else:
        cols = bundle.meta["editable_columns"]
        new = pgd_columns(model, x, clean_edges, attack_rows, cols, epsilon, steps,
                          "explain" if scenario == "explain_m" else "evade")
    return new, None  # graph is rebuilt by the caller in the model's feature space


def evaluate_bundle(bundle_path: Path, out: Path, models=None, scenarios=("clean", "edge_cross", "valid_pgd", "linf_m"),
                    defenses=("none", "q99"), epsilon=1.0, linf_epsilon=0.25, steps=50,
                    edge_budget=0.05, attack_seed=11, threshold=0.5, csv=None) -> dict:
    if not 0 < threshold < 1 or steps < 1 or epsilon < 0 or linf_epsilon < 0:
        raise ValueError("Threshold must be in (0,1), steps positive, and epsilon non-negative")
    if not 0 <= edge_budget <= 1:
        raise ValueError("Edge budget must be between 0 and 1")
    if not scenarios or len(set(scenarios)) != len(scenarios) or any(s not in SCENARIOS for s in scenarios):
        raise ValueError("Choose unique supported scenarios")
    if not defenses or len(set(defenses)) != len(defenses) or any(d not in DEFENSES for d in defenses):
        raise ValueError("Choose unique defenses: none, q99")
    bundle = ThesisBundle(bundle_path)
    models = list(bundle.meta["models"]) if models is None else list(models)
    if not models or len(set(models)) != len(models) or any(m not in bundle.meta["models"] for m in models):
        raise ValueError("Choose unique models included in this bundle")
    x, y, families, batch_kind = _batch(bundle, Path(csv) if csv else None)
    if len(x) < 2:
        raise ValueError("Provide at least two flows for a graph window")
    if y is None and any(s != "clean" for s in scenarios):
        raise ValueError("Attack evaluation requires ground-truth labels; use --scenarios clean for unlabeled CSV")
    _fresh_dir(out)
    manifest = {
        "schema_version": VERSION, "status": "running", "started_at": cli._now(),
        "bundle": str(Path(bundle_path).resolve()), "bundle_sha256": sha256(Path(bundle_path) / "bundle.json"),
        "models": models, "scenarios": list(scenarios), "defenses": list(defenses),
        "model_training": {name: {"adversarial_training": bundle.meta["models"][name]["spec"].get("at", 0) > 0,
                                  "radius_scaled_linf": bundle.meta["models"][name]["spec"].get("at", 0),
                                  "protocol": bundle.meta["models"][name].get("training_protocol")}
                           for name in models},
        "batch_kind": batch_kind, "n_flows": len(x), "ground_truth_available": y is not None,
        "batch_fingerprint": fingerprint(x.numpy(), families),
        "parameters": {"epsilon_valid": epsilon, "epsilon_scaled_linf": linf_epsilon, "steps": steps,
                       "edge_budget": edge_budget, "attack_seed": attack_seed, "threshold": threshold},
        "attack_details": {},
        "protocol": {
            "mode": "offline_feature_replay", "device": "cpu", "training_during_evaluation": False,
            "clean_reference": "same model and same purification setting as the attacked state",
            "attack_optimization": "fixed clean effective graph, rebuilt and optionally purified after feature edits",
            "edge_attack_assumption": "stress test requiring direct graph-write access; cross uses oracle labels",
            "adaptive_edge_attack": "model-query batched greedy evasion; oracle labels, candidate-limited, defence-aware; no gradient-through-topology claim",
            "partition_assumption": "keys held fixed for feature edits on existing flows; no injected flows/packets",
            "primary_explanation_change": "top-3 neighbour-ID set differs; ties by exact weight then node index",
            "tie_warning": "rank-3/4 ties within 1e-6 are flagged; changed tied IDs need not mean different keys",
            "js": "base-2 distance, last layer, mean heads, exclude self, normalise over neighbour union",
            "empty_attention": "JS null when either neighbour distribution has no positive mass",
            "prediction_rule": "attack_probability > threshold; neighbour predicted labels are unprotected context",
            "families": "true family labels are evaluation-only, never classifier inputs",
        },
        "environment": cli._environment(torch.device("cpu")),
        "runtime_source_files": _source_files(),
    }
    if csv:
        manifest["input_csv_sha256"] = sha256(Path(csv))
    write_json(out / "manifest.json", manifest)
    summaries, n_records = [], 0
    ids = [f"flow-{i:06d}" for i in range(len(x))]
    try:
        with (out / "per_flow.jsonl").open("w", encoding="utf-8") as stream:
            for name in models:
                model = bundle.load_model(name)
                space = bundle.meta["models"][name]["spec"]["graph"]
                original = torch.from_numpy(bundle.reference[f"edges_{space}"]) if csv is None else bundle.graph(x, name)
                for defense in defenses:
                    clean_edges = bundle.effective_graph(x, original, name, defense)
                    with torch.no_grad():
                        lc, ac = model(x, clean_edges, return_attention=True)
                    pc = torch.softmax(lc, -1)[:, 1].cpu().numpy()
                    pred_c = (pc > threshold).astype(int)
                    profiles_c = attention_profiles(ac, len(x))
                    for scenario in scenarios:
                        print(f"[evaluate] {name} / {defense} / {scenario}", flush=True)
                        torch.manual_seed(attack_seed)
                        eps = epsilon if scenario == "valid_pgd" else linf_epsilon
                        start = time.perf_counter()
                        attack_audit = {}
                        new, edges = _attack(bundle, model, x, clean_edges, original, y, scenario,
                                             eps, steps, edge_budget, attack_seed, model_name=name,
                                             defense=defense, threshold=threshold, audit=attack_audit)
                        if attack_audit:
                            manifest["attack_details"][f"{name}/{scenario}/{defense}"] = attack_audit
                        edges = bundle.graph(new, name) if edges is None else edges
                        edges = bundle.effective_graph(new, edges, name, defense)
                        with torch.no_grad():
                            la, aa = model(new, edges, return_attention=True)
                        pa = torch.softmax(la, -1)[:, 1].cpu().numpy()
                        pred_a = (pa > threshold).astype(int)
                        profiles_a = attention_profiles(aa, len(x))
                        count = {k: 0 for k in JOINT_GROUPS}
                        shifts, jaccards, changed_count, ties, unavailable = [], [], 0, 0, 0
                        for i in range(len(x)):
                            comp = compare_profiles(profiles_c[i], profiles_a[i])
                            group = joint_group(int(y[i]) if y is not None else None, int(pred_c[i]),
                                                int(pred_a[i]), comp["top3_changed"])
                            if group:
                                count[group] += 1
                            if comp["js"] is not None:
                                shifts.append(comp["js"])
                            jaccards.append(comp["top3_jaccard"])
                            changed_count += int(comp["top3_changed"])
                            ties += int(comp["clean_tie_at_3"] or comp["attacked_tie_at_3"])
                            unavailable += int(comp["js"] is None)

                            def state(p, pred, profile):
                                top = []
                                for j, w in profile["top"]:
                                    nb = {"flow_id": ids[j], "weight": w, "prediction": int(pred[j]),
                                          "attack_probability": float(p[j])}
                                    if y is not None:
                                        nb["true_family_offline"] = str(families[j])
                                    top.append(nb)
                                return {"prediction": int(pred[i]), "attack_probability": float(p[i]),
                                        "top3": top, "explanation_status": profile["status"]}

                            edited = []
                            for col in torch.nonzero(new[i] != x[i]).flatten().tolist():
                                scale = bundle.preprocessor["scaler_scale"][col]
                                mean = bundle.preprocessor["scaler_mean"][col]
                                edited.append({"feature": bundle.columns[col], "before": float(x[i, col]) * scale + mean,
                                               "after": float(new[i, col]) * scale + mean})
                            rec = {"schema_version": VERSION, "flow_id": ids[i], "model": name,
                                   "scenario": scenario, "defense": defense,
                                   "truth": {"binary": int(y[i]), "family": str(families[i]), "evaluation_only": True}
                                   if y is not None else None,
                                   "clean": state(pc, pred_c, profiles_c[i]),
                                   "attacked": state(pa, pred_a, profiles_a[i]),
                                   "explanation": comp, "joint_group": group, "feature_edits": edited}
                            stream.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                            n_records += 1
                        clean_pairs, attacked_pairs = edge_index_to_pairs(clean_edges), edge_index_to_pairs(edges)
                        row = {"model": name, "scenario": scenario, "defense": defense, "n_flows": len(x),
                               "n_clean_edge_pairs": len(clean_pairs), "n_attacked_edge_pairs": len(attacked_pairs),
                               "edge_pairs_changed_fraction": len(clean_pairs ^ attacked_pairs) / max(len(clean_pairs), 1),
                               "mean_js": float(np.mean(shifts)) if shifts else None,
                               "n_js_comparable": len(shifts), "n_no_comparable_explanation": unavailable,
                               "mean_top3_jaccard": float(np.mean(jaccards)), "n_top3_changed": changed_count,
                               "n_rank3_ties_either_state": ties, **{f"n_{k}": v for k, v in count.items()},
                               "elapsed_seconds": round(time.perf_counter() - start, 4)}
                        if attack_audit:
                            row.update(adaptive_candidate_pairs=attack_audit["candidate_pool_size"],
                                       adaptive_model_queries=attack_audit["n_model_queries"],
                                       adaptive_inserted_pairs=attack_audit["changed_pairs"],
                                       adaptive_objective_before=attack_audit["objective_start"],
                                       adaptive_objective_after=attack_audit["objective_end"])
                        if y is not None:
                            row.update({f"clean_{k}": v for k, v in classification_metrics(y, pred_c).items()})
                            row.update({f"attacked_{k}": v for k, v in classification_metrics(y, pred_a).items()})
                            detected = (y == 1) & (pred_c == 1)
                            correct_benign = (y == 0) & (pred_c == 0)
                            denominator = int(detected.sum())
                            n_evaded = int((detected & (pred_a == 0)).sum())
                            n_false = int((correct_benign & (pred_a == 1)).sum())
                            n_correct = int((pred_c == y).sum())
                            row.update({"n_detected_clean": denominator,
                                        "n_evaded": n_evaded,
                                        "evasion_rate": float(np.mean(pred_a[detected] == 0)) if denominator else None,
                                        "n_benign_correct_clean": int(correct_benign.sum()),
                                        "n_benign_turned_attack": n_false, "n_correct_clean": n_correct,
                                        "induced_error_rate": (n_evaded + n_false) / n_correct if n_correct else None,
                                        "clean_fpr": float(np.mean(pred_c[y == 0] == 1)) if np.any(y == 0) else None,
                                        "attacked_fpr": float(np.mean(pred_a[y == 0] == 1)) if np.any(y == 0) else None})
                            if sum(count.values()) != denominator:
                                raise RuntimeError("Joint outcome counts do not match the clean-detected attack denominator")
                        summaries.append(row)
        pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
        manifest.update(status="complete", finished_at=cli._now(), n_records=n_records,
                        n_comparisons=len(summaries),
                        files={p: sha256(out / p) for p in ("summary.csv", "per_flow.jsonl")})
        write_json(out / "manifest.json", manifest)
        return manifest
    except Exception as exc:
        manifest.update(status="failed", finished_at=cli._now(), error=str(exc), n_records=n_records)
        write_json(out / "manifest.json", manifest)
        raise
