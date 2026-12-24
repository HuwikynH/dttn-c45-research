from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split

from .attacks import align_attention, perturb_edges
from .data import FeaturePreprocessor, load_binary_sample
from .faithfulness import deletion_test, summarize_deletion
from .feature_attacks import perturb_features
from .feature_pgd import pgd_feature_attack, pgd_linf
from .graph import build_knn_edge_index, edge_index_to_pairs, edge_lengths, purify_edges
from .metrics import classification_metrics, explanation_stability, node_attention_stability
from .model import MODEL_KINDS, build_model, model_from_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[2]
VN_TZ = timezone(timedelta(hours=7), "Asia/Saigon")  # no DST; avoids needing tzdata
# YAML (section, key) -> argparse dest, where the names differ.
CONFIG_RENAMES = {
    ("dataset", "path"): "csv",
    ("attack", "seeds"): "attack_seeds",
    ("model", "kind"): "model",
    ("dataset", "test_path"): "test_csv",
    ("graph", "backend"): "knn_backend",
    ("feature_attack", "seeds"): "feature_seeds",
    ("faithfulness", "k"): "faith_k",
    ("faithfulness", "random_repeats"): "faith_repeats",
    ("faithfulness", "conditions"): "faith_conditions",
    ("faithfulness", "seeds"): "faith_seeds",
    ("feature_pgd", "steps"): "pgd_steps",
    ("feature_pgd", "epsilons"): "pgd_epsilons",
}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _now() -> str:
    return datetime.now(VN_TZ).isoformat(timespec="seconds")


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _environment(device: torch.device) -> dict[str, object]:
    import scipy
    import sklearn
    import torch_geometric

    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "timestamp": _now(),
        "host": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__, "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__, "torch_cuda": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "argv": sys.argv,
    }


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _device(args: argparse.Namespace) -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")


def _prepare(args: argparse.Namespace, seed: int):
    x, y, metadata, raw_labels = load_binary_sample(
        _as_list(args.csv), label_column=args.label_column, max_per_class=args.max_per_class,
        chunk_size=args.chunk_size, seed=seed, benign_tokens=tuple(args.benign_tokens),
        return_raw_labels=True, drop_columns=tuple(args.drop_columns), dedup=args.dedup,
    )
    if args.test_csv:
        # Official held-out partition: train/validation come only from --csv, test only from --test-csv.
        x_test_pool, y_test_pool, test_meta, raw_test = load_binary_sample(
            _as_list(args.test_csv), label_column=args.label_column,
            max_per_class=args.max_per_class_test or args.max_per_class, chunk_size=args.chunk_size,
            seed=seed, benign_tokens=tuple(args.benign_tokens), return_raw_labels=True,
            drop_columns=tuple(args.drop_columns), dedup=args.dedup,
        )
        if test_meta["raw_feature_columns"] != metadata["raw_feature_columns"]:
            raise ValueError("--test-csv has different feature columns from --csv")
        metadata["test_source"] = {k: test_meta[k] for k in ("source_csv", "binary_label_counts", "raw_label_counts", "n_rows")}
        trainval_idx = np.arange(len(y))
        test_idx = len(y) + np.arange(len(y_test_pool))
        x, y = np.vstack([x, x_test_pool]), np.concatenate([y, y_test_pool])
        raw_labels = np.concatenate([raw_labels, raw_test])
    else:
        indices = np.arange(len(y))
        trainval_idx, test_idx = train_test_split(
            indices, test_size=args.test_size, random_state=seed, stratify=y
        )
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=args.val_size, random_state=seed, stratify=y[trainval_idx]
    )
    # Column filtering, median imputation and scaling are fitted on train rows only.
    preprocessor = FeaturePreprocessor(args.scaler).fit(x[train_idx], metadata["raw_feature_columns"])
    metadata["feature_columns"] = preprocessor.columns
    metadata["n_features"] = len(preprocessor.columns)
    splits = {}
    # Separate graphs keep validation/test edges out of training. This is an
    # inductive pilot protocol; revisit if the approved deployment graph is temporal.
    for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        x_split = preprocessor.transform(x[idx])
        edges = build_knn_edge_index(x_split, neighbors=args.neighbors, metric=args.metric,
                                     symmetric=args.symmetric, backend=args.knn_backend,
                                     device="cpu" if args.cpu else None,
                                     stable_ties=getattr(args, "stable_knn_ties", False))
        splits[name] = (x_split, y[idx], edges)
    return splits, metadata, preprocessor, raw_labels[test_idx]


def _as_list(value) -> list:
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _seed_pair(args: argparse.Namespace, seed: int) -> tuple[int, int]:
    """(data_seed, init_seed): data seed drives sampling + split, init seed drives weights/dropout."""
    data_seed = args.data_seed if args.data_seed is not None else seed
    init_seed = args.init_seed if args.init_seed is not None else seed
    return data_seed, init_seed


def _train_one(args: argparse.Namespace, seed: int, device: torch.device, out: Path) -> dict[str, object]:
    data_seed, init_seed = _seed_pair(args, seed)
    # Sampling and splitting use explicit seeded RNGs, so the global seed only affects the model.
    _set_seed(init_seed)
    splits, metadata, preprocessor, raw_label_test = _prepare(args, data_seed)
    tensors = {
        name: (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), e.to(device))
        for name, (x, y, e) in splits.items()
    }
    xtr, ytr, etr = tensors["train"]
    xva, yva, eva = tensors["val"]
    xte, _, ete = tensors["test"]
    x_test, y_test, e_test = splits["test"]
    model = build_model(args.model, xtr.shape[1], args.hidden_channels, args.heads, args.dropout,
                        args.anchor_min, args.gate_gamma).to(device)
    if hasattr(model, "calibrate"):
        model.calibrate(xtr, etr)  # distance-gate scale from the training graph only
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    # Training-graph edge lengths: a purification threshold for test graphs must come from train only.
    lengths = edge_lengths(splits["train"][0], splits["train"][2])
    edge_quantiles = {f"q{q}": float(lengths.quantile(q / 100)) for q in (50, 90, 95, 99)}
    edge_quantiles["max"] = float(lengths.max())
    train_attack_rows = np.flatnonzero(splits["train"][1] == 1)
    best_state, best_loss, best_epoch, stale = None, float("inf"), 0, 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        edges_epoch = etr
        if args.adv_edge_budget > 0:
            # Structural adversarial training: fresh random cross-class edges in the training graph each epoch.
            injected, _ = perturb_edges(splits["train"][2], len(splits["train"][1]), args.adv_edge_budget, "cross",
                                        seed * 100003 + epoch, labels=splits["train"][1])
            edges_epoch = injected.to(device)
        x_adv = None
        if args.adv_feature_eps > 0:
            # Feature adversarial training (relaxed L-inf PGD on training attack flows, crafted in eval mode).
            model.eval()
            x_adv = pgd_linf(model, xtr, edges_epoch, train_attack_rows, args.adv_feature_eps, args.adv_feature_steps)
        model.train()
        optimizer.zero_grad()
        logits = model(xtr, edges_epoch)
        loss = torch.nn.functional.cross_entropy(logits, ytr)
        if x_adv is not None:
            loss = 0.5 * loss + 0.5 * torch.nn.functional.cross_entropy(model(x_adv, edges_epoch), ytr)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(torch.nn.functional.cross_entropy(model(xva, eva), yva).item())
        history.append({"epoch": epoch, "train_loss": float(loss.item()), "val_loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(f"data_seed={data_seed} init_seed={init_seed} epoch={epoch:03d} train_loss={loss.item():.4f} val_loss={val_loss:.4f}")
        if stale >= args.patience:
            break
    train_seconds = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits, attentions = model(xte, ete, return_attention=True)
        predictions = test_logits.argmax(dim=-1).cpu().numpy()
    result = {
        "metrics": classification_metrics(y_test, predictions),
        "metadata": metadata,
        "run": {
            "seed": seed, "data_seed": data_seed, "init_seed": init_seed, "device": str(device),
            "epochs_completed": epoch, "best_epoch": best_epoch, "best_val_loss": best_loss,
            "early_stopped": stale >= args.patience, "train_seconds": round(train_seconds, 3),
            "model": args.model, "anchor_min": args.anchor_min if args.model in ("sa-gat", "dgsa-gat") else None,
            "gate_gamma": args.gate_gamma if args.model in ("dg-gat", "dgsa-gat") else None,
            "gate_tau": float(model.tau) if hasattr(model, "tau") else None,
            "learned_beta": [float(layer.beta().item()) for layer in model.modules()
                             if getattr(layer, "beta_min", None) is not None],
            "neighbors": args.neighbors, "metric": args.metric, "symmetric": args.symmetric,
            "scaler": args.scaler,
            "adv_edge_budget": args.adv_edge_budget, "adv_feature_eps": args.adv_feature_eps,
            "adv_feature_steps": args.adv_feature_steps if args.adv_feature_eps > 0 else None,
            "train_edge_length_quantiles": edge_quantiles,
            "graph": "feature-kNN, built separately per split",
            "split": (f"official partition: test from {args.test_csv}; validation {args.val_size} of the training file sample"
                      if args.test_csv else f"stratified inductive; test {args.test_size}, validation {args.val_size} of the rest"),
            "n_edges": {name: int(e.shape[1]) for name, (_, _, e) in splits.items()},
        },
        "history": history,
    }
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": best_state, "model_kind": args.model,
                "anchor_min": args.anchor_min if args.model in ("sa-gat", "dgsa-gat") else None,
                "gate_gamma": args.gate_gamma if args.model in ("dg-gat", "dgsa-gat") else None,
                "in_channels": int(xtr.shape[1]),
                "hidden_channels": args.hidden_channels, "heads": args.heads,
                "dropout": args.dropout, "seed": seed, "data_seed": data_seed, "init_seed": init_seed,
                "neighbors": args.neighbors, "metric": args.metric, "symmetric": args.symmetric,
                "knn_backend": args.knn_backend,
                "preprocessor": preprocessor.state_dict(),
                "train_edge_length_quantiles": edge_quantiles,
                "adv_edge_budget": args.adv_edge_budget, "adv_feature_eps": args.adv_feature_eps,
                "feature_columns": preprocessor.columns}, out / "model.pt")
    np.savez_compressed(out / "pilot_split.npz", x_test=x_test, y_test=y_test,
                        edge_index_test=e_test.cpu().numpy(), raw_label_test=raw_label_test)
    torch.save(attentions, out / "attention_test.pt")
    _write_json(out / "metrics.json", result)
    print(f"data_seed={data_seed} init_seed={init_seed} best_epoch={best_epoch} " + json.dumps(result["metrics"]))
    return result


def _summarize(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    frame = pd.DataFrame(rows)
    return {
        column: {"mean": float(frame[column].mean()), "std": float(frame[column].std(ddof=1)) if len(frame) > 1 else 0.0,
                 "min": float(frame[column].min()), "max": float(frame[column].max()), "n": int(frame[column].count())}
        for column in frame.columns
    }


def run_baseline(args: argparse.Namespace) -> None:
    if not args.csv:
        raise SystemExit("baseline: --csv (or dataset.path in --config) is required")
    device = _device(args)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "run_config.json", {k: v for k, v in vars(args).items() if k != "func"})
    _write_json(out / "run_environment.json", _environment(device))
    per_seed = {}
    for seed in args.seeds:
        data_seed, init_seed = _seed_pair(args, seed)
        name = f"seed_{seed}" if data_seed == init_seed == seed else f"data{data_seed}_init{init_seed}"
        result = _train_one(args, seed, device, out / name)
        per_seed[name] = {"data_seed": data_seed, "init_seed": init_seed, **result["metrics"],
                          "best_epoch": result["run"]["best_epoch"], "best_val_loss": result["run"]["best_val_loss"]}
    summary = {"seeds": list(args.seeds), "per_seed": per_seed,
               "summary": _summarize(list(per_seed.values())), "finished": _now()}
    _write_json(out / "summary.json", summary)
    print(json.dumps(summary["summary"], indent=2))
    print(f"Saved baseline artifacts to {out.resolve()}")


def _discover_runs(args: argparse.Namespace) -> list[tuple[Path, Path]]:
    if args.run_dir:
        root = Path(args.run_dir)
        dirs = sorted(p.parent for p in root.glob("*/model.pt")) or [root]
        runs = [(d / "model.pt", d / "pilot_split.npz") for d in dirs]
    elif args.checkpoint:
        if args.split_file and len(args.checkpoint) > 1:
            raise SystemExit("--split-file can only be used with a single --checkpoint")
        runs = [(Path(c), Path(args.split_file) if args.split_file else Path(c).parent / "pilot_split.npz")
                for c in args.checkpoint]
    else:
        raise SystemExit("pass --run-dir or --checkpoint")
    for checkpoint, split in runs:
        for path in (checkpoint, split):
            if not path.exists():
                raise FileNotFoundError(path)
    return runs


def _attention_metrics(clean, attacked, args: argparse.Namespace) -> dict[str, object]:
    row = {}
    for layer, ((e0, a0), (e1, a1)) in enumerate(zip(clean, attacked), start=1):
        before, after = align_attention(e0, a0, e1, a1)
        glob = explanation_stability(before, after, top_k=args.global_top_k)
        row[f"l{layer}_global_js"] = glob["attention_js_distance"]
        row[f"l{layer}_global_topk_jaccard"] = glob["topk_jaccard"]
        for key, value in node_attention_stability(e0, a0, e1, a1, top_k=args.node_top_k).items():
            row[f"l{layer}_{key}"] = value
    return row


class _Run:
    """A trained model with its saved test graph and clean predictions/attention."""

    def __init__(self, checkpoint_path: Path, split_path: Path, device: torch.device,
                 purify_quantile: float | None = None) -> None:
        self.path = checkpoint_path.parent
        self.device = device
        self.checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        with np.load(split_path, allow_pickle=False) as data:
            # Copy arrays before leaving the context so Windows can remove the split file
            # immediately after a run finishes.
            x_test = data["x_test"].copy()
            y_test = data["y_test"].copy()
            edge_index_test = data["edge_index_test"].copy()
        self.x = torch.from_numpy(x_test).to(device)
        self.y = y_test
        self.edges = torch.from_numpy(edge_index_test).long()
        # Optional graph purification: drop test edges longer than a training-edge length quantile.
        self.purify_threshold = None
        self.purify_quantile = purify_quantile
        if purify_quantile is not None:
            quantiles = self.checkpoint.get("train_edge_length_quantiles")
            if not quantiles:
                raise SystemExit(f"{checkpoint_path}: no training edge lengths saved; retrain to use purification")
            self.purify_threshold = quantiles[f"q{round(purify_quantile * 100)}"]
            self.edges = self.purify(self.x, self.edges)
        self.model = model_from_checkpoint(self.checkpoint).to(device)
        self.model.eval()
        with torch.no_grad():
            logits, attention = self.model(self.x, self.edges.to(device), return_attention=True)
        self.pred = logits.argmax(-1).cpu().numpy()
        self.metrics = classification_metrics(self.y, self.pred)
        self.attention = [(e.cpu(), a.cpu()) for e, a in attention]
        self.detected = (self.y == 1) & (self.pred == 1)
        self.benign_ok = (self.y == 0) & (self.pred == 0)

    def ids(self) -> dict[str, object]:
        ck = self.checkpoint
        return {"run": str(self.path), "model": ck.get("model_kind", "gat"), "model_seed": ck.get("seed"),
                "purify_quantile": self.purify_quantile,
                "data_seed": ck.get("data_seed", ck.get("seed")), "init_seed": ck.get("init_seed", ck.get("seed"))}

    def purify(self, x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        if self.purify_threshold is None:
            return edges
        return purify_edges(x.detach().cpu(), edges.cpu(), self.purify_threshold)

    def outcome(self, x: torch.Tensor, edges: torch.Tensor, args: argparse.Namespace) -> dict[str, object]:
        """Detection and attention changes of a perturbed (x, edges) relative to the clean graph."""
        edges = self.purify(x, edges)
        with torch.no_grad():
            logits, attention = self.model(x, edges.to(self.device), return_attention=True)
        pred = logits.argmax(-1).cpu().numpy()
        detected, benign_ok = self.detected, self.benign_ok
        return {
            **{f"clean_{k}": v for k, v in self.metrics.items()},
            **{f"attacked_{k}": v for k, v in classification_metrics(self.y, pred).items()},
            "prediction_flip_rate": float(np.mean(self.pred != pred)),
            # Share of correctly detected attack flows that the perturbation turns benign.
            "evasion_rate": float(np.mean(pred[detected] == 0)) if detected.any() else None,
            "n_attack_test": int((self.y == 1).sum()),
            "n_detected_clean": int(detected.sum()),
            "n_evaded": int((detected & (pred == 0)).sum()),
            "n_benign_correct_clean": int(benign_ok.sum()),
            "n_benign_to_attack": int((benign_ok & (pred == 1)).sum()),
            **_attention_metrics(self.attention, [(e.cpu(), a.cpu()) for e, a in attention], args),
        }


def _save_records(args: argparse.Namespace, device: torch.device, records: list[dict], name: str,
                  group: list[str], key: list[str]) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "run_config.json", {k: v for k, v in vars(args).items() if k != "func"})
    _write_json(out / "run_environment.json", _environment(device))
    _write_json(out / f"{name}_metrics.json", records)
    frame = pd.DataFrame(records)
    ids = ["run", "model", "model_seed", "purify_quantile", "data_seed", "init_seed", "attack_seed", *group]
    numeric = [c for c in frame.columns if c not in ids
               and frame[c].map(lambda v: v is None or isinstance(v, (int, float, np.number))).all()]
    frame[numeric] = frame[numeric].apply(pd.to_numeric)  # None (empty node groups) -> NaN
    grouped = frame.groupby(group)[numeric].agg(["mean", "std"])
    grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
    grouped.insert(0, "n_runs", frame.groupby(group).size())
    grouped.reset_index().to_csv(out / f"{name}_summary.csv", index=False)
    print(frame.groupby(group)[[k for k in key if k in frame]].agg(["median", "min", "max"]).round(4).to_string())
    print(f"Saved {len(records)} records to {out.resolve()}")


def run_attacks(args: argparse.Namespace) -> None:
    device = _device(args)
    records = []
    for checkpoint_path, split_path in _discover_runs(args):
        run = _Run(checkpoint_path, split_path, device, getattr(args, "purify_quantile", None))
        for attack_seed in args.attack_seeds:
            for mode in args.modes:
                for budget in args.budgets:
                    attacked_edges, attack_meta = perturb_edges(run.edges, len(run.y), budget, mode, attack_seed,
                                                                labels=run.y, features=run.x.cpu().numpy())
                    records.append({**run.ids(), "attack_seed": attack_seed, "mode": mode,
                                    "budget_fraction": budget, **attack_meta,
                                    **run.outcome(run.x, attacked_edges, args)})
    _save_records(args, device, records, "attack", ["mode", "budget_fraction"],
                  ["attacked_accuracy", "evasion_rate", "prediction_flip_rate", "l1_global_js",
                   "l1_node_js_changed_mean", "l2_node_js_mean", "l1_node_topk_jaccard_changed_mean"])


def _feature_mask(run: _Run, scope: str) -> np.ndarray:
    if scope == "attack":
        return run.y == 1  # the attacker edits only its own (attack) flows
    if scope == "all":
        return np.ones(len(run.y), dtype=bool)  # natural-variation control on every flow
    raise ValueError(f"Unknown feature scope {scope!r}")


def _perturbed_features(run: _Run, scope: str, epsilon: float, seed: int):
    x_new, meta = perturb_features(run.x.cpu().numpy(), run.checkpoint["preprocessor"],
                                   _feature_mask(run, scope), epsilon, seed)
    return torch.from_numpy(x_new).to(run.device), meta


def run_feature_attacks(args: argparse.Namespace) -> None:
    device = _device(args)
    records = []
    for checkpoint_path, split_path in _discover_runs(args):
        run = _Run(checkpoint_path, split_path, device, getattr(args, "purify_quantile", None))
        for seed in args.feature_seeds:
            for scope in args.scopes:
                for epsilon in args.epsilons:
                    x_new, meta = _perturbed_features(run, scope, epsilon, seed)
                    # mode/budget_fraction mirror evaluate-attacks so the same tables apply.
                    records.append({**run.ids(), "attack_seed": seed, "mode": f"feature_{scope}",
                                    "budget_fraction": epsilon, "n_perturbed_nodes": meta["n_perturbed_nodes"],
                                    "mean_l2_shift_std": meta["mean_l2_shift_std"],
                                    **run.outcome(x_new, run.edges, args)})
    _save_records(args, device, records, "attack", ["mode", "budget_fraction"],
                  ["attacked_accuracy", "evasion_rate", "prediction_flip_rate", "mean_l2_shift_std",
                   "l1_node_js_mean", "l2_node_js_mean", "l1_node_topk_jaccard_mean"])


def run_feature_pgd(args: argparse.Namespace) -> None:
    """White-box PGD on the attack flows' valid features; evaluate on the fixed and the rebuilt kNN graph."""
    device = _device(args)
    records = []
    for checkpoint_path, split_path in _discover_runs(args):
        run = _Run(checkpoint_path, split_path, device, getattr(args, "purify_quantile", None))
        ck = run.checkpoint
        attack_rows = np.flatnonzero(run.y == 1)  # the attacker edits only its own flows
        for epsilon in args.pgd_epsilons:
            if args.attack_space == "valid":
                x_adv, meta = pgd_feature_attack(run.model, run.x, run.edges, attack_rows, ck["preprocessor"],
                                                 epsilon, steps=args.pgd_steps)
            else:  # relaxed worst case, no validity rules
                x_adv = pgd_linf(run.model, run.x, run.edges, attack_rows, epsilon, args.pgd_steps)
                meta = {"mean_l2_shift_std": float((x_adv - run.x)[attack_rows].norm(dim=1).mean())}
            for graph in args.graph_modes:
                if graph == "fixed":
                    edges = run.edges
                else:  # deployment re-derives the similarity graph from the (perturbed) features
                    edges = build_knn_edge_index(x_adv.cpu().numpy(), neighbors=ck["neighbors"],
                                                 metric=ck["metric"], symmetric=ck["symmetric"],
                                                 backend=ck.get("knn_backend", "sklearn"))
                before = edge_index_to_pairs(run.edges)
                after = edge_index_to_pairs(edges)
                prefix = "pgd" if args.attack_space == "valid" else "linf"
                records.append({**run.ids(), "attack_seed": 0, "mode": f"{prefix}_{graph}", "budget_fraction": epsilon,
                                 "pgd_steps": args.pgd_steps, **meta,
                                 "edges_changed_fraction": len(before ^ after) / max(len(before), 1),
                                 **run.outcome(x_adv, edges, args)})
    _save_records(args, device, records, "attack", ["mode", "budget_fraction"],
                  ["attacked_accuracy", "evasion_rate", "prediction_flip_rate", "mean_l2_shift_std",
                   "edges_changed_fraction", "l1_node_js_mean", "l2_node_js_mean"])


def _condition(run: _Run, condition: str, seed: int):
    """Parse 'clean', 'edge_<add|delete|cross|cross_near>:<budget>' or 'feature_<scope>:<epsilon>'."""
    name, _, value = condition.partition(":")
    if name == "clean":
        return run.x, run.edges
    if name in ("edge_add", "edge_delete", "edge_cross", "edge_cross_near"):
        edges, _ = perturb_edges(run.edges, len(run.y), float(value), name[len("edge_"):], seed,
                                 labels=run.y, features=run.x.cpu().numpy())
        return run.x, edges
    if name.startswith("feature_"):
        x_new, _ = _perturbed_features(run, name.split("_", 1)[1], float(value), seed)
        return x_new, run.edges
    raise ValueError(f"Unknown faithfulness condition {condition!r}")


def run_faithfulness(args: argparse.Namespace) -> None:
    device = _device(args)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    records, per_node_frames = [], []
    for checkpoint_path, split_path in _discover_runs(args):
        run = _Run(checkpoint_path, split_path, device, getattr(args, "purify_quantile", None))
        if not run.attention:
            print(f"Skipping {run.path.name}: model has no attention to test")
            continue
        for condition in args.faith_conditions:
            for seed in ([None] if condition == "clean" else args.faith_seeds):
                x_c, e_c = _condition(run, condition, seed)
                per_node = deletion_test(run.model, x_c, e_c, k_values=tuple(args.faith_k),
                                         random_repeats=args.faith_repeats, seed=seed or 0)
                with torch.no_grad():
                    pred_c = run.model(x_c, e_c.to(device)).argmax(-1).cpu().numpy()
                # Nodes whose prediction the perturbation changed; for them a flip after deletion
                # means the deletion restored the clean prediction.
                subsets = {"all": None, "attack_true": np.flatnonzero(run.y == 1),
                           "benign_true": np.flatnonzero(run.y == 0),
                           "changed_by_perturbation": np.flatnonzero(pred_c != run.pred)}
                base = {**run.ids(), "condition": condition, "attack_seed": seed}
                for subset, nodes in subsets.items():
                    if nodes is not None and len(nodes) == 0:
                        continue
                    records.append({**base, "subset": subset,
                                    "n_subset": len(run.y) if nodes is None else len(nodes),
                                    **summarize_deletion(per_node, nodes)})
                per_node_frames.append(per_node.assign(**{k: v for k, v in base.items() if k != "run"},
                                                       run=run.path.name, y=run.y[per_node["node"]],
                                                       clean_pred=run.pred[per_node["node"]]))
    pd.concat(per_node_frames).to_csv(out / "faithfulness_per_node.csv.gz", index=False)
    _save_records(args, device, records, "faithfulness", ["condition", "subset"],
                  [f"k{k}_{m}" for k in args.faith_k for m in ("delta_top_l2", "delta_random", "delta_bottom_l2",
                                                                "flip_top_l2", "flip_random")])


def _load_config(path: str) -> dict[str, object]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    flat = {}
    for section, values in raw.items():
        if not isinstance(values, dict):
            raise ValueError(f"Config section {section!r} must be a mapping")
        for key, value in values.items():
            flat[CONFIG_RENAMES.get((section, key), key)] = value
    return flat


def build_parser() -> tuple[argparse.ArgumentParser, list[argparse.ArgumentParser]]:
    parser = argparse.ArgumentParser(prog="xai-robustness")
    sub = parser.add_subparsers(dest="command", required=True)
    baseline = sub.add_parser("baseline", help="train pilot GAT (one or more seeds) and save attention")
    baseline.add_argument("--config", help="YAML config; explicit CLI flags override it")
    baseline.add_argument("--csv", nargs="+", help="one or more CSVs with identical columns")
    baseline.add_argument("--label-column")
    baseline.add_argument("--max-per-class", type=int, default=1000)
    baseline.add_argument("--chunk-size", type=int, default=50000)
    baseline.add_argument("--benign-tokens", nargs="+", default=["benign", "normal"])
    baseline.add_argument("--drop-columns", nargs="*", default=[],
                          help="columns never used as features, e.g. a second label column")
    baseline.add_argument("--scaler", choices=["standard", "minmax"], default="standard")
    baseline.add_argument("--dedup", action="store_true",
                          help="drop rows identical (apart from label/dropped columns) to an earlier row")
    baseline.add_argument("--test-size", type=float, default=0.25)
    baseline.add_argument("--test-csv", nargs="+", help="official test file(s); --csv then only feeds train/validation")
    baseline.add_argument("--max-per-class-test", type=int, help="rows per class sampled from --test-csv")
    baseline.add_argument("--val-size", type=float, default=0.20, help="fraction of the non-test rows")
    baseline.add_argument("--model", choices=MODEL_KINDS, default="gat")
    baseline.add_argument("--anchor-min", type=float, default=0.5, help="beta_min for sa-gat / dgsa-gat")
    baseline.add_argument("--gate-gamma", type=float, default=1.0, help="distance-gate strength for dg(sa)-gat")
    baseline.add_argument("--adv-edge-budget", type=float, default=0.0,
                          help="structural adversarial training: cross-class edges injected per epoch (fraction)")
    baseline.add_argument("--adv-feature-eps", type=float, default=0.0,
                          help="feature adversarial training: L-inf PGD radius on training attack flows")
    baseline.add_argument("--adv-feature-steps", type=int, default=10)
    baseline.add_argument("--neighbors", type=int, default=8)
    baseline.add_argument("--metric", default="cosine")
    baseline.add_argument("--symmetric", action=argparse.BooleanOptionalAction, default=True)
    baseline.add_argument("--knn-backend", choices=["sklearn", "torch"], default="sklearn",
                          help="torch: chunked GPU distances, same neighbours as sklearn, for large graphs")
    baseline.add_argument("--epochs", type=int, default=30)
    baseline.add_argument("--patience", type=int, default=7)
    baseline.add_argument("--hidden-channels", type=int, default=32)
    baseline.add_argument("--heads", type=int, default=2)
    baseline.add_argument("--dropout", type=float, default=0.3)
    baseline.add_argument("--learning-rate", type=float, default=0.003)
    baseline.add_argument("--weight-decay", type=float, default=0.0001)
    baseline.add_argument("--seeds", type=int, nargs="+", default=[7],
                          help="each seed controls sampling, split and model init")
    baseline.add_argument("--data-seed", type=int,
                          help="fix sampling + split to this seed for every run (then --seeds only varies init)")
    baseline.add_argument("--init-seed", type=int,
                          help="fix model init to this seed for every run (then --seeds only varies data)")
    baseline.add_argument("--output-dir", default="artifacts/pilot")
    baseline.add_argument("--cpu", action="store_true")
    baseline.set_defaults(func=run_baseline)
    attacks = sub.add_parser("evaluate-attacks", help="evaluate random topology controls")
    attacks.add_argument("--config", help="YAML config; explicit CLI flags override it")
    attacks.add_argument("--run-dir", help="baseline output dir; every seed_* subfolder is evaluated")
    attacks.add_argument("--checkpoint", nargs="+", help="model.pt files (split file read from the same folder)")
    attacks.add_argument("--split-file", help="override split file for a single legacy checkpoint")
    attacks.add_argument("--budgets", type=float, nargs="+", default=[0.01, 0.03])
    attacks.add_argument("--modes", nargs="+", default=["add", "delete"], choices=["add", "delete", "cross", "cross_near"])
    attacks.add_argument("--purify-quantile", type=float, help="drop test edges longer than this training-edge quantile")
    attacks.add_argument("--attack-seeds", type=int, nargs="+", default=[11])
    attacks.add_argument("--global-top-k", type=int, default=10)
    attacks.add_argument("--node-top-k", type=int, default=3)
    attacks.add_argument("--output-dir", default="artifacts/attacks")
    attacks.add_argument("--cpu", action="store_true")
    attacks.set_defaults(func=run_attacks)
    features = sub.add_parser("evaluate-features", help="random valid flow-feature edits, graph kept fixed")
    faith = sub.add_parser("evaluate-faithfulness", help="attention deletion test vs random edge deletion")
    for sp in (features, faith):
        sp.add_argument("--config", help="YAML config; explicit CLI flags override it")
        sp.add_argument("--purify-quantile", type=float, help="drop test edges longer than this training-edge quantile")
        sp.add_argument("--run-dir", help="baseline output dir; every subfolder with model.pt is evaluated")
        sp.add_argument("--checkpoint", nargs="+", help="model.pt files (split file read from the same folder)")
        sp.add_argument("--split-file", help="override split file for a single checkpoint")
        sp.add_argument("--cpu", action="store_true")
    features.add_argument("--epsilons", type=float, nargs="+", default=[0.1, 0.5, 1.0])
    features.add_argument("--scopes", nargs="+", default=["attack", "all"], choices=["attack", "all"])
    features.add_argument("--feature-seeds", type=int, nargs="+", default=[11, 12, 13])
    features.add_argument("--global-top-k", type=int, default=10)
    features.add_argument("--node-top-k", type=int, default=3)
    features.add_argument("--output-dir", default="artifacts/features")
    features.set_defaults(func=run_feature_attacks)
    faith.add_argument("--faith-k", type=int, nargs="+", default=[1, 2, 3])
    faith.add_argument("--faith-repeats", type=int, default=5, help="random deletions per node and k")
    faith.add_argument("--faith-conditions", nargs="+", default=["clean"],
                       help="clean | edge_add:<budget> | edge_delete:<budget> | feature_<scope>:<epsilon>")
    faith.add_argument("--faith-seeds", type=int, nargs="+", default=[11, 12, 13])
    faith.add_argument("--output-dir", default="artifacts/faithfulness")
    faith.set_defaults(func=run_faithfulness)
    pgd = sub.add_parser("evaluate-feature-pgd", help="white-box PGD on valid flow features (+ kNN rebuild)")
    pgd.add_argument("--config", help="YAML config; explicit CLI flags override it")
    pgd.add_argument("--run-dir", help="baseline output dir; every subfolder with model.pt is evaluated")
    pgd.add_argument("--checkpoint", nargs="+")
    pgd.add_argument("--split-file")
    pgd.add_argument("--cpu", action="store_true")
    pgd.add_argument("--purify-quantile", type=float, help="drop test edges longer than this training-edge quantile")
    pgd.add_argument("--pgd-epsilons", type=float, nargs="+", default=[0.1, 0.5, 1.0])
    pgd.add_argument("--pgd-steps", type=int, default=50)
    pgd.add_argument("--graph-modes", nargs="+", default=["fixed", "rebuild"], choices=["fixed", "rebuild"])
    pgd.add_argument("--attack-space", choices=["valid", "linf"], default="valid",
                     help="valid: flow-validity edits (T1); linf: relaxed L-inf PGD on all features")
    pgd.add_argument("--global-top-k", type=int, default=10)
    pgd.add_argument("--node-top-k", type=int, default=3)
    pgd.add_argument("--output-dir", default="artifacts/feature_pgd")
    pgd.set_defaults(func=run_feature_pgd)
    return parser, [baseline, attacks, features, faith, pgd]


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    parser, subparsers = build_parser()
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    config_path = pre.parse_known_args(argv)[0].config
    if config_path:
        config = _load_config(config_path)
        dests = {action.dest for sp in subparsers for action in sp._actions}
        unknown = sorted(set(config) - dests)
        if unknown:
            raise SystemExit(f"Unknown config keys: {unknown}")
        for sp in subparsers:
            own = {action.dest for action in sp._actions}
            sp.set_defaults(**{k: v for k, v in config.items() if k in own})
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
