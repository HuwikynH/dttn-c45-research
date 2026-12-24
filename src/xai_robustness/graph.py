from __future__ import annotations

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors


def build_knn_edge_index(
    x: np.ndarray,
    neighbors: int = 8,
    metric: str = "cosine",
    symmetric: bool = True,
    backend: str = "sklearn",
    device: str | torch.device | None = None,
    stable_ties: bool = False,
) -> torch.Tensor:
    """Feature-similarity graph: link each flow to its nearest neighbours (optionally symmetric).

    Note: sklearn's ``kneighbors()`` without a query excludes the point itself, so asking for
    ``neighbors + 1`` gives **neighbors + 1** neighbours per flow (11 for ``neighbors=10``). Every
    experiment so far used this behaviour; it is kept for comparability and documented in the
    project log. ``backend="torch"`` reproduces it with chunked GPU distances for large graphs.
    """
    n_nodes = int(x.shape[0])
    if n_nodes < 2:
        return torch.empty((2, 0), dtype=torch.long)
    k = min(max(1, int(neighbors)), n_nodes - 1)
    if backend == "torch":
        return _knn_torch(np.asarray(x, dtype=np.float32), min(k + 1, n_nodes - 1), metric, symmetric,
                          device=device, stable_ties=stable_ties)
    if stable_ties:
        raise ValueError("stable_ties requires the torch kNN backend")
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric, algorithm="brute")
    nn.fit(x)
    indices = nn.kneighbors(return_distance=False)
    edges: set[tuple[int, int]] = set()
    for src, row in enumerate(indices):
        for dst in row:
            dst = int(dst)
            if src == dst:
                continue
            edges.add((src, dst))
            if symmetric:
                edges.add((dst, src))
    ordered = sorted(edges)
    if not ordered:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(ordered, dtype=torch.long).t().contiguous()


def _knn_torch(x: np.ndarray, k: int, metric: str, symmetric: bool, chunk: int = 2048,
               device: str | torch.device | None = None, stable_ties: bool = False) -> torch.Tensor:
    """k nearest neighbours (self excluded) with chunked distances on GPU if available; sorted edge list."""
    device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    # The thesis runner opts into a canonical layout and node-index tie order. Without
    # this, numerically tied keys can choose different neighbours for C/F-strided views.
    # Default behaviour is retained for reproducing the archived experiments.
    data = torch.from_numpy(np.ascontiguousarray(x) if stable_ties else x).to(device)
    if metric == "cosine":
        data = torch.nn.functional.normalize(data, dim=1)
    elif metric != "euclidean":
        raise ValueError("torch kNN backend supports metric 'euclidean' or 'cosine'")
    n = data.shape[0]
    rows = []
    for start in range(0, n, chunk):
        block = data[start:start + chunk]
        if metric == "cosine":
            dist = 1.0 - block @ data.T
        else:
            # C45: ở cấu hình Euclid, tính khoảng cách giữa các vector đặc trưng.
            dist = torch.cdist(block, data)
        dist[torch.arange(block.shape[0], device=device), torch.arange(start, start + block.shape[0], device=device)] = float("inf")
        ranked = dist.argsort(dim=1, stable=True)[:, :k] if stable_ties else dist.topk(k, dim=1, largest=False).indices
        rows.append(ranked.cpu())
    dst = torch.cat(rows)
    src = torch.arange(n).repeat_interleave(k)
    dst = dst.reshape(-1)
    if symmetric:
        # C45: thêm chiều ngược lại cho mỗi cạnh đã chọn bằng kNN.
        src, dst = torch.cat([src, dst]), torch.cat([dst, src])
    keys = torch.unique(src * n + dst)  # sorted, de-duplicated (src, dst) pairs
    return torch.stack([keys // n, keys % n]).contiguous()


def edge_index_to_pairs(edge_index: torch.Tensor) -> set[tuple[int, int]]:
    pairs = set()
    for src, dst in edge_index.t().tolist():
        if int(src) != int(dst):
            pairs.add((min(int(src), int(dst)), max(int(src), int(dst))))
    return pairs


def pairs_to_edge_index(pairs: set[tuple[int, int]]) -> torch.Tensor:
    directed = sorted((a, b) for a, b in pairs for a, b in ((a, b), (b, a)))
    if not directed:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(directed, dtype=torch.long).t().contiguous()


def edge_lengths(x, edge_index: torch.Tensor) -> torch.Tensor:
    """Euclidean length of every edge in the given feature space."""
    x = torch.as_tensor(x)
    return (x[edge_index[0]] - x[edge_index[1]]).norm(dim=-1)


def purify_edges(x, edge_index: torch.Tensor, max_length: float) -> torch.Tensor:
    """Graph purification: drop edges longer than `max_length` (e.g. a high quantile of training edges)."""
    keep = edge_lengths(x, edge_index.cpu()).cpu() <= max_length
    return edge_index[:, keep]
