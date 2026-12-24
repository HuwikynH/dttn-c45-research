"""Deletion test for attention faithfulness.

For each target node, remove its k incoming edges ranked highest by attention and
compare the change in that node's prediction against removing k random incoming
edges (and the k lowest-attention edges). Each removal is evaluated on its own copy
of the graph, so removals for different targets never interact; copies are batched
as disjoint graphs for speed.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
import torch


def _incoming(edge_index: torch.Tensor) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """target -> (positions in edge_index, source ids), self-loops excluded."""
    src, dst = edge_index.cpu().numpy()
    positions: dict[int, list[int]] = defaultdict(list)
    for pos, (s, d) in enumerate(zip(src.tolist(), dst.tolist())):
        if s != d:
            positions[d].append(pos)
    return {d: (np.asarray(p), src[np.asarray(p)]) for d, p in positions.items()}


def _attention_lookup(edge_index: torch.Tensor, alpha: torch.Tensor) -> dict[tuple[int, int], float]:
    weights = alpha.detach().float().mean(dim=-1).cpu().numpy()
    return {(int(s), int(d)): float(w) for (s, d), w in zip(edge_index.t().tolist(), weights)}


def batched_target_logits(model, x: torch.Tensor, edge_index: torch.Tensor,
                          removals: list[tuple[int, np.ndarray]], batch_size: int = 512) -> np.ndarray:
    """Logits of each target after deleting the given edge positions, one graph copy per removal.

    A 2-layer GAT output at node i depends only on edges into i and into i's in-neighbours,
    so each copy keeps just that computation subgraph (GATConv re-adds self-loops).
    """
    edges_np = edge_index.cpu().numpy()
    incoming = _incoming(edge_index)
    empty = np.empty(0, dtype=np.int64)
    needed: dict[int, np.ndarray] = {}
    out = []
    for start in range(0, len(removals), batch_size):
        chunk = removals[start:start + batch_size]
        node_blocks, edge_blocks, targets, offset = [], [], [], 0
        for target, removed in chunk:
            if target not in needed:
                first = incoming.get(target, (empty, empty))
                needed[target] = np.concatenate(
                    [first[0], *(incoming.get(int(s), (empty, empty))[0] for s in first[1])])
            positions = np.setdiff1d(needed[target], removed, assume_unique=False)
            sub = edges_np[:, positions]
            nodes = np.union1d(sub.ravel(), [target])
            node_blocks.append(nodes)
            edge_blocks.append(np.searchsorted(nodes, sub) + offset)
            targets.append(int(np.searchsorted(nodes, target)) + offset)
            offset += len(nodes)
        xb = x[torch.as_tensor(np.concatenate(node_blocks), device=x.device)]
        eb = torch.as_tensor(np.concatenate(edge_blocks, axis=1), dtype=torch.long, device=x.device)
        with torch.no_grad():
            logits = model(xb, eb)
        out.append(logits[torch.as_tensor(targets, device=x.device)].cpu().numpy())
    return np.concatenate(out) if out else np.empty((0, 2))


def deletion_test(model, x: torch.Tensor, edge_index: torch.Tensor, k_values=(1, 2, 3),
                  random_repeats: int = 5, seed: int = 0, batch_size: int = 128) -> pd.DataFrame:
    """Per-node, per-k deltas for top-attention (layer 2 and layer 1), bottom-attention and random removals.

    delta = margin before - margin after, where margin = logit[pred] - logit[other] for the
    node's prediction on this graph; positive delta means the removal weakened the prediction.
    """
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        logits, ((e1, a1), (e2, a2)) = model(x, edge_index.to(x.device), return_attention=True)
    logits = logits.cpu().numpy()
    pred = logits.argmax(-1)
    margin = logits[np.arange(len(pred)), pred] - logits[np.arange(len(pred)), 1 - pred]
    att = {1: _attention_lookup(e1, a1), 2: _attention_lookup(e2, a2)}
    incoming = _incoming(edge_index)
    removals, meta = [], []
    for k in k_values:
        for node, (positions, sources) in sorted(incoming.items()):
            if len(positions) <= k:
                continue
            order_ids = np.argsort(sources, kind="stable")  # deterministic tie-break by source id
            scores = {layer: np.array([att[layer][(int(s), node)] for s in sources]) for layer in (1, 2)}
            rank2 = order_ids[np.argsort(-scores[2][order_ids], kind="stable")]
            rank1 = order_ids[np.argsort(-scores[1][order_ids], kind="stable")]
            picks = {"top_l2": rank2[:k], "top_l1": rank1[:k], "bottom_l2": rank2[::-1][:k]}
            for r in range(random_repeats):
                picks[f"random_{r}"] = rng.choice(len(positions), size=k, replace=False)
            for kind, chosen in picks.items():
                removals.append((node, positions[chosen]))
                meta.append((node, k, kind, float(scores[2][chosen].sum())))
    after = batched_target_logits(model, x, edge_index, removals, batch_size)
    frame = pd.DataFrame(meta, columns=["node", "k", "kind", "removed_l2_attention"])
    p = pred[frame["node"].to_numpy()]
    frame["delta"] = margin[frame["node"].to_numpy()] - (after[np.arange(len(p)), p] - after[np.arange(len(p)), 1 - p])
    frame["flip"] = after.argmax(-1) != p
    frame["pred"] = p
    frame["kind"] = frame["kind"].where(~frame["kind"].str.startswith("random_"), "random")
    return frame.groupby(["node", "k", "kind", "pred"], as_index=False).agg(
        delta=("delta", "mean"), flip=("flip", "mean"), removed_l2_attention=("removed_l2_attention", "mean"))


def summarize_deletion(per_node: pd.DataFrame, nodes: np.ndarray | None = None) -> dict[str, float]:
    """Aggregate per-node deletion results (optionally restricted to `nodes`) per k."""
    frame = per_node if nodes is None else per_node[per_node["node"].isin(nodes)]
    result: dict[str, float] = {}
    for k, group in frame.groupby("k"):
        wide = group.pivot_table(index="node", columns="kind", values=["delta", "flip"])
        if wide.empty:
            continue
        result[f"k{k}_n_nodes"] = int(len(wide))
        for kind in ("top_l2", "top_l1", "bottom_l2", "random"):
            result[f"k{k}_delta_{kind}"] = float(wide["delta"][kind].mean())
            result[f"k{k}_flip_{kind}"] = float(wide["flip"][kind].mean())
        result[f"k{k}_top_l2_minus_random"] = result[f"k{k}_delta_top_l2"] - result[f"k{k}_delta_random"]
        result[f"k{k}_share_top_l2_gt_random"] = float((wide["delta"]["top_l2"] > wide["delta"]["random"]).mean())
    return result
