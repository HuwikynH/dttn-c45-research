"""SEPARATE RESEARCH. Weakness 3: XG-RAID explains with feature attributions (SHAP, LIME, Grad-CAM) on GraphSAGE,
not with attention. Measure how stable such a feature-attribution explanation is under the same attacks.

Integrated Gradients (Sundararajan et al., ICML 2017) is used: it is the Aumann-Shapley value, i.e. the same
axiomatic family as SHAP, and it is gradient-based like Grad-CAM. Settings:
- 16 steps, zero baseline, attack-class logit, attribution of a flow's OWN features (other flows fixed).
- 200 attack flows per model and condition.
Explanation of a flow = its top-5 features by |attribution|. Stability = Jaccard of the top-5 sets and Spearman
rank correlation of |attribution|, clean vs attacked.
- CICIoT attack: valid PGD eps 1 + rebuilt kNN.
- UNSW attack: L-inf PGD on the attacker columns, eps 0.25 + rebuilt kNN.

Usage: CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python defence_lab/code/attrib.py --dataset ciciot --seed 1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import Lab, config_args, parse_variant, pgd_columns  # noqa: E402
from xai_robustness.feature_pgd import pgd_feature_attack  # noqa: E402

CONFIGS = {"ciciot": ("configs/thesis_t2.yaml", []), "unsw": ("configs/paper_unsw_v2.yaml", ["epochs=1000", "patience=50"])}
MODELS = {"sage (XG-RAID backbone)": "sage=model:sage", "mlp": "mlp=model:mlp", "gat": "gat=model:gat",
          "dgsa": "dgsa=model:dgsa-gat", "ia-dgsa": "ia-dgsa=model:dgsa-gat,graph:inv,att:inv",
          "ia-nz-skip (final)": "ia-nz-skip=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1"}


def two_hop_batches(edges: torch.Tensor, nodes: np.ndarray, n: int, seed: int) -> list[np.ndarray]:
    """Split `nodes` into groups whose members are > 2 hops apart, so one backward pass gives each member's
    own-feature gradient exactly (a 2-layer GNN output at j does not depend on x_i beyond 2 hops)."""
    import scipy.sparse as sp
    e = edges.cpu().numpy()
    a = sp.csr_matrix((np.ones(e.shape[1]), (e[0], e[1])), shape=(n, n))
    a = ((a + a.T + sp.eye(n)) > 0).astype(np.int8)
    reach = ((a @ a) > 0).tolil()  # within 2 hops (incl. self)
    left = list(np.random.default_rng(seed).permutation(nodes))
    batches = []
    while left:
        chosen, blocked, rest = [], set(), []
        for i in left:
            if i in blocked:
                rest.append(i)
                continue
            chosen.append(i)
            blocked.update(reach.rows[i])
        batches.append(np.array(chosen))
        left = rest
    return batches


def integrated_gradients(model, x, edges, nodes, steps: int = 16) -> np.ndarray:
    attributions = {}
    for group in two_hop_batches(edges, nodes, x.size(0), 0):
        idx = torch.as_tensor(group, device=x.device)
        total = torch.zeros(len(group), x.size(1), device=x.device)
        for a in (np.arange(steps) + 0.5) / steps:
            xs = (x[idx] * a).clone().requires_grad_(True)
            logit = model(x.index_copy(0, idx, xs), edges)[idx, 1].sum()
            grad, = torch.autograd.grad(logit, xs)
            total += grad
        for k, i in enumerate(group):
            attributions[int(i)] = (x[i] * total[k] / steps).detach().cpu().numpy()
    return np.abs(np.stack([attributions[int(i)] for i in nodes]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(CONFIGS), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--nodes", type=int, default=200)
    p.add_argument("--feature-set", help="e.g. ciciot_cons / unsw_cons (default: the dataset's standard set)")
    p.add_argument("--models", nargs="*", help="subset of MODELS keys")
    p.add_argument("--out", default="defence_lab/results/R8e_attrib")
    cmd = p.parse_args()
    config, overrides = CONFIGS[cmd.dataset]
    args = config_args(config, cmd.seed)
    args.feature_set = cmd.feature_set or cmd.dataset
    for item in overrides:
        key, value = item.split("=")
        setattr(args, key, type(getattr(args, key))(value))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lab = Lab(args, device)
    x, y = lab.data["test"]
    attack_rows = np.flatnonzero(y == 1)
    nodes = np.random.default_rng(cmd.seed).choice(attack_rows, size=min(cmd.nodes, len(attack_rows)), replace=False)
    rows = []
    for name, text in MODELS.items():
        if cmd.models and name not in cmd.models:
            continue
        spec = parse_variant(text)
        model, _ = lab.train(spec)
        model.eval()
        e0 = lab.edges("test", spec["graph"])
        if cmd.dataset == "ciciot":
            x_adv, _ = pgd_feature_attack(model, x, e0, attack_rows, lab.preprocessor, 1.0, steps=50)
            inv = torch.as_tensor(lab.inv_cols, device=x.device)
            x_adv[:, inv] = x[:, inv]
        else:
            x_adv = pgd_columns(model, x, e0, attack_rows, lab.edit_cols, 0.25, 50, "evade")
        e1 = lab.knn(x_adv, spec["graph"]).to(x.device)
        a0 = integrated_gradients(model, x, e0, nodes)
        a1 = integrated_gradients(model, x_adv, e1, nodes)
        top0, top1 = np.argsort(-a0, 1)[:, :5], np.argsort(-a1, 1)[:, :5]
        jac = [len(set(u) & set(v)) / len(set(u) | set(v)) for u, v in zip(top0, top1)]
        rho = [spearmanr(u, v).statistic for u, v in zip(a0, a1)]
        rows.append({"dataset": cmd.dataset, "feature_set": args.feature_set, "seed": cmd.seed, "model": name, "n_nodes": len(nodes),
                     "top5_jaccard_mean": float(np.mean(jac)), "top5_changed_frac": float(np.mean(np.array(jac) < 1)),
                     "spearman_mean": float(np.nanmean(rho))})
        print(json.dumps(rows[-1]), flush=True)
    out = Path(cmd.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"attrib_{cmd.dataset}_seed{cmd.seed}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
