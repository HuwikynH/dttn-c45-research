from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.special import rel_entr
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def js_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon distance (base 2) of two non-negative weight vectors, normalised first.

    scipy's jensenshannon can return NaN for nearly identical distributions because rounding
    makes the divergence slightly negative before the square root; clip it at 0 instead.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    divergence = 0.5 * (rel_entr(p, m).sum() + rel_entr(q, m).sum()) / np.log(2.0)
    return float(np.sqrt(max(divergence, 0.0)))


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "attack_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "attack_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }


def explanation_stability(scores_a: np.ndarray, scores_b: np.ndarray, top_k: int = 10) -> dict[str, float]:
    if scores_a.shape != scores_b.shape:
        raise ValueError("Aligned explanation arrays must have the same shape")
    if scores_a.size == 0:
        return {"attention_js_distance": 0.0, "topk_jaccard": 1.0}
    p = np.clip(scores_a.astype(np.float64), 0, None)
    q = np.clip(scores_b.astype(np.float64), 0, None)
    p = p / p.sum() if p.sum() else np.full_like(p, 1 / p.size)
    q = q / q.sum() if q.sum() else np.full_like(q, 1 / q.size)
    k = min(max(1, int(top_k)), p.size)
    top_a = set(np.argpartition(p, -k)[-k:].tolist())
    top_b = set(np.argpartition(q, -k)[-k:].tolist())
    union = top_a | top_b
    jaccard = len(top_a & top_b) / len(union) if union else 1.0
    return {
        "attention_js_distance": js_distance(p, q),
        "topk_jaccard": float(jaccard),
    }


def _attention_by_target(edge_index, alpha) -> dict[int, dict[int, float]]:
    """Group mean-head attention by target node, dropping GAT self-loops."""
    weights = alpha.detach().float().mean(dim=-1).cpu().numpy()
    src, dst = edge_index.detach().cpu().numpy()
    groups: dict[int, dict[int, float]] = defaultdict(dict)
    for s, d, w in zip(src.tolist(), dst.tolist(), weights.tolist()):
        if s != d:
            groups[d][s] = w
    return groups


def _top_set(keys: list[int], values: np.ndarray, k: int) -> set[int]:
    order = np.lexsort((np.asarray(keys), -values))  # descending score, ties by node id
    return {keys[i] for i in order[:k]}


def node_attention_stability(edge_index_a, alpha_a, edge_index_b, alpha_b, top_k: int = 3) -> dict[str, float | int | None]:
    """Compare each target node's neighbour-attention distribution before/after a perturbation.

    GAT normalises attention per target node, so this is the per-node explanation a
    flow receives. Nodes are split by whether their neighbour set changed: for layer 1,
    unchanged nodes must have identical attention (a useful sanity check); for layer 2
    they can still shift through changed neighbour representations.
    """
    left, right = _attention_by_target(edge_index_a, alpha_a), _attention_by_target(edge_index_b, alpha_b)
    js = {"changed": [], "unchanged": []}
    jac = {"changed": [], "unchanged": []}
    isolated = self_only = 0
    for node in sorted(set(left) | set(right)):
        a, b = left.get(node, {}), right.get(node, {})
        if not a or not b:
            isolated += 1  # all neighbours removed (or newly connected): no distribution to compare
            continue
        group = "unchanged" if a.keys() == b.keys() else "changed"
        keys = sorted(set(a) | set(b))
        p = np.asarray([a.get(key, 0.0) for key in keys], dtype=np.float64)
        q = np.asarray([b.get(key, 0.0) for key in keys], dtype=np.float64)
        if p.sum() <= 0 or q.sum() <= 0:
            # All neighbour weights underflowed to 0 (node attends only to itself): no
            # neighbour distribution to compare, counted separately like isolated nodes.
            self_only += 1
            continue
        js[group].append(js_distance(p, q))
        k = min(max(1, int(top_k)), len(keys))
        top_a, top_b = _top_set(keys, p, k), _top_set(keys, q, k)
        jac[group].append(len(top_a & top_b) / len(top_a | top_b))

    def mean(values: list[float]) -> float | None:
        return float(np.mean(values)) if values else None

    return {
        "node_js_mean": mean(js["changed"] + js["unchanged"]),
        "node_js_changed_mean": mean(js["changed"]),
        "node_js_unchanged_mean": mean(js["unchanged"]),
        "node_topk_jaccard_mean": mean(jac["changed"] + jac["unchanged"]),
        "node_topk_jaccard_changed_mean": mean(jac["changed"]),
        "n_nodes_changed": len(js["changed"]),
        "n_nodes_unchanged": len(js["unchanged"]),
        "n_nodes_isolated": isolated,
        "n_nodes_self_only": self_only,
    }
