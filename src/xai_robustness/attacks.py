from __future__ import annotations

import numpy as np
import torch

from .graph import edge_index_to_pairs, pairs_to_edge_index


def perturb_edges(
    edge_index: torch.Tensor,
    n_nodes: int,
    budget_fraction: float,
    mode: str,
    seed: int,
    labels: np.ndarray | None = None,
    features: np.ndarray | None = None,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Reproducible random undirected edge perturbations.

    add: random new pairs; delete: random existing pairs; cross: new pairs between a random
    attack node and a random benign node (needs `labels`; the attacker links its own flows
    to benign ones); cross_near: adaptive variant that links a random attack node to its
    nearest not-yet-linked benign nodes in feature space (needs `labels` and `features`), so
    injected edges look like ordinary kNN edges. Budget = fraction of existing undirected pairs.
    """
    if not 0 <= budget_fraction <= 1:
        raise ValueError("budget_fraction must be in [0, 1]")
    if mode not in {"add", "delete", "cross", "cross_near"}:
        raise ValueError("mode must be 'add', 'delete', 'cross' or 'cross_near'")
    if mode in ("cross", "cross_near"):
        if labels is None:
            raise ValueError(f"mode {mode!r} needs node labels")
        if mode == "cross":
            return _cross_class_edges(edge_index, np.asarray(labels), budget_fraction, seed)
        if features is None:
            raise ValueError("mode 'cross_near' needs node features")
        return _nearest_cross_edges(edge_index, np.asarray(labels), np.asarray(features), budget_fraction, seed)
    rng = np.random.default_rng(seed)
    pairs = edge_index_to_pairs(edge_index)
    budget = int(round(len(pairs) * budget_fraction))
    if budget == 0 or n_nodes < 2:
        return edge_index.clone(), {"budget_pairs": budget, "changed_pairs": 0}
    if mode == "delete":
        ordered = np.array(sorted(pairs), dtype=np.int64)
        count = min(budget, len(ordered))
        chosen = rng.choice(len(ordered), size=count, replace=False)
        for idx in chosen:
            pairs.discard(tuple(map(int, ordered[idx])))
        changed = count
    else:
        max_pairs = n_nodes * (n_nodes - 1) // 2
        candidate_count = max_pairs - len(pairs)
        count = min(budget, candidate_count)
        added = set()
        # Rejection sampling is efficient at the small pilot budgets used here.
        while len(added) < count:
            a, b = rng.integers(0, n_nodes, size=2)
            if a == b:
                continue
            pair = (min(int(a), int(b)), max(int(a), int(b)))
            if pair not in pairs:
                added.add(pair)
        pairs.update(added)
        changed = count
    return pairs_to_edge_index(pairs), {"budget_pairs": budget, "changed_pairs": changed}


def _cross_class_edges(edge_index: torch.Tensor, labels: np.ndarray, budget_fraction: float,
                       seed: int) -> tuple[torch.Tensor, dict[str, int]]:
    rng = np.random.default_rng(seed)
    pairs = edge_index_to_pairs(edge_index)
    budget = int(round(len(pairs) * budget_fraction))
    attack, benign = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    existing = {p for p in pairs if labels[p[0]] != labels[p[1]]}
    count = min(budget, len(attack) * len(benign) - len(existing))
    added: set[tuple[int, int]] = set()
    while len(added) < count:
        a, b = int(rng.choice(attack)), int(rng.choice(benign))
        pair = (min(a, b), max(a, b))
        if pair not in pairs:
            added.add(pair)
    pairs.update(added)
    return pairs_to_edge_index(pairs), {"budget_pairs": budget, "changed_pairs": len(added)}


def _nearest_cross_edges(edge_index: torch.Tensor, labels: np.ndarray, features: np.ndarray,
                         budget_fraction: float, seed: int) -> tuple[torch.Tensor, dict[str, int]]:
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(seed)
    pairs = edge_index_to_pairs(edge_index)
    budget = int(round(len(pairs) * budget_fraction))
    attack, benign = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    if budget == 0 or attack.size == 0 or benign.size == 0:
        return edge_index.clone(), {"budget_pairs": budget, "changed_pairs": 0}
    k = min(benign.size, 64)
    ranked = benign[NearestNeighbors(n_neighbors=k).fit(features[benign])
                    .kneighbors(features[attack], return_distance=False)]
    cursor = np.zeros(attack.size, dtype=np.int64)
    added: set[tuple[int, int]] = set()
    while len(added) < budget and (cursor < k).any():
        i = int(rng.choice(np.flatnonzero(cursor < k)))
        b = int(ranked[i, cursor[i]])
        cursor[i] += 1
        pair = (min(int(attack[i]), b), max(int(attack[i]), b))
        if pair not in pairs and pair not in added:
            added.add(pair)
    pairs.update(added)
    return pairs_to_edge_index(pairs), {"budget_pairs": budget, "changed_pairs": len(added)}


def align_attention(
    edge_index_a: torch.Tensor,
    alpha_a: torch.Tensor,
    edge_index_b: torch.Tensor,
    alpha_b: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Align mean-head edge scores over the union, assigning absent edges score 0."""
    def to_map(edge_index: torch.Tensor, alpha: torch.Tensor) -> dict[tuple[int, int], float]:
        weights = alpha.detach().float().mean(dim=-1).cpu().numpy()
        result: dict[tuple[int, int], float] = {}
        for (src, dst), weight in zip(edge_index.t().tolist(), weights):
            if int(src) == int(dst):
                continue
            key = (int(src), int(dst))
            result[key] = float(weight)
        return result

    left, right = to_map(edge_index_a, alpha_a), to_map(edge_index_b, alpha_b)
    keys = sorted(set(left) | set(right))
    return (
        np.asarray([left.get(key, 0.0) for key in keys], dtype=np.float64),
        np.asarray([right.get(key, 0.0) for key in keys], dtype=np.float64),
    )
