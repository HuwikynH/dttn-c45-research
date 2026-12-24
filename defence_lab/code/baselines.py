"""SEPARATE RESEARCH. Re-implementations of published GNN defences, for comparison with IA-DGSA-GAT.

Each model returns (logits, ((edges1, w1), (edges2, w2))) with return_attention=True, like GATClassifier,
so the same attacks (including the explanation attack) and the same stability metric apply to all of them.
These are faithful-in-spirit re-implementations on our flow graph, not the authors' code:

* GNNGuard (Zhang & Zitnik, NeurIPS 2020): neighbour weights = cosine similarity of the two endpoints'
  layer inputs, pruned below 0.1 and normalised per node; self weight 1 / (1 + kept degree).
  The weights stay differentiable so an adaptive attacker can target them (no gradient masking).
* LipschitzNorm GAT (Dasoulas et al., ICML 2021): GAT attention scores divided by
  ||a|| * (||W h_i|| + max_{j in N(i)} ||W h_j||), which bounds how fast attention can change with the input.
* Similarity purification (GCN-Jaccard, Wu et al., IJCAI 2019, cosine version for continuous features):
  drop every edge whose endpoint cosine similarity is below a threshold set on the training graph,
  in training and at test time (after the attack).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import softmax


def _split(edge_index: torch.Tensor):
    keep = edge_index[0] != edge_index[1]
    return edge_index[0][keep], edge_index[1][keep]


class GNNGuardConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, threshold: float = 0.1) -> None:
        super().__init__()
        self.lin = nn.Linear(in_channels, out_channels)
        self.threshold = threshold

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor):
        n = h.size(0)
        src, dst = _split(edge_index)
        sim = F.cosine_similarity(h[src], h[dst], dim=-1)
        sim = torch.where(sim < self.threshold, torch.zeros_like(sim), sim)
        denom = torch.zeros(n, device=h.device).index_add_(0, dst, sim)
        alpha = sim / denom[dst].clamp_min(1e-12)
        kept = torch.zeros(n, device=h.device).index_add_(0, dst, (sim > 0).float())
        self_w = 1.0 / (1.0 + kept)
        wh = self.lin(h)
        agg = torch.zeros_like(wh).index_add_(0, dst, wh[src] * alpha.unsqueeze(-1))
        out = self_w.unsqueeze(-1) * wh + (1.0 - self_w).unsqueeze(-1) * agg
        loops = torch.arange(n, device=h.device)
        edges = torch.cat([torch.stack([src, dst]), torch.stack([loops, loops])], dim=1)
        weights = torch.cat([alpha * (1.0 - self_w[dst]), self_w]).unsqueeze(-1)
        return out, (edges, weights)


class GNNGuardNet(nn.Module):
    def __init__(self, in_channels: int, hidden: int, dropout: float, threshold: float = 0.1) -> None:
        super().__init__()
        self.dropout = dropout
        self.conv1 = GNNGuardConv(in_channels, hidden, threshold)
        self.conv2 = GNNGuardConv(hidden, 2, threshold)

    def forward(self, x, edge_index, return_attention: bool = False):
        h = F.dropout(x, self.dropout, self.training)
        h, a1 = self.conv1(h, edge_index)
        h = F.dropout(F.elu(h), self.dropout, self.training)
        logits, a2 = self.conv2(h, edge_index)
        return (logits, (a1, a2)) if return_attention else logits


class LipschitzGATConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, heads: int, concat: bool = True,
                 dropout: float = 0.0, negative_slope: float = 0.2) -> None:
        super().__init__()
        self.heads, self.out_channels, self.concat = heads, out_channels, concat
        self.dropout, self.negative_slope = dropout, negative_slope
        self.lin = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, heads, out_channels))
        self.att_dst = nn.Parameter(torch.empty(1, heads, out_channels))
        self.bias = nn.Parameter(torch.zeros(heads * out_channels if concat else out_channels))
        for p in (self.lin.weight, self.att_src, self.att_dst):
            nn.init.xavier_uniform_(p)

    def forward(self, h, edge_index):
        n = h.size(0)
        wh = self.lin(h).view(n, self.heads, self.out_channels)
        src, dst = _split(edge_index)
        loops = torch.arange(n, device=h.device)
        src, dst = torch.cat([src, loops]), torch.cat([dst, loops])
        raw = (wh * self.att_src).sum(-1)[src] + (wh * self.att_dst).sum(-1)[dst]  # [E, heads]
        norm = wh.norm(dim=-1)  # [n, heads]
        neigh_max = torch.zeros(n, self.heads, device=h.device).scatter_reduce(
            0, dst.unsqueeze(-1).expand(-1, self.heads), norm[src], reduce="amax", include_self=True)
        a_norm = torch.cat([self.att_src, self.att_dst], dim=-1).norm(dim=-1)  # [1, heads]
        scale = a_norm * (norm[dst] + neigh_max[dst]) + 1e-6
        logits = F.leaky_relu(raw / scale, self.negative_slope)
        alpha = softmax(logits, dst, num_nodes=n)
        weights = F.dropout(alpha, self.dropout, self.training)
        out = torch.zeros_like(wh).index_add_(0, dst, wh[src] * weights.unsqueeze(-1))
        out = (out.reshape(n, -1) if self.concat else out.mean(dim=1)) + self.bias
        return out, (torch.stack([src, dst]), alpha)


class LipschitzGAT(nn.Module):
    def __init__(self, in_channels: int, hidden: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.dropout = dropout
        self.conv1 = LipschitzGATConv(in_channels, hidden, heads, True, dropout)
        self.conv2 = LipschitzGATConv(hidden * heads, 2, 1, False, dropout)

    def forward(self, x, edge_index, return_attention: bool = False):
        h = F.dropout(x, self.dropout, self.training)
        h, a1 = self.conv1(h, edge_index)
        h = F.dropout(F.elu(h), self.dropout, self.training)
        logits, a2 = self.conv2(h, edge_index)
        return (logits, (a1, a2)) if return_attention else logits


class Purified(nn.Module):
    """Wraps a model: edges with endpoint cosine similarity below `threshold` are dropped on every call."""

    def __init__(self, inner: nn.Module, threshold: float) -> None:
        super().__init__()
        self.inner = inner
        self.threshold = float(threshold)

    def prune(self, x, edge_index):
        sim = F.cosine_similarity(x[edge_index[0]], x[edge_index[1]], dim=-1)
        keep = (sim >= self.threshold) | (edge_index[0] == edge_index[1])
        return edge_index[:, keep]

    @torch.no_grad()
    def calibrate(self, x, edge_index) -> None:
        if hasattr(self.inner, "calibrate"):
            self.inner.calibrate(x, self.prune(x, edge_index))

    def forward(self, x, edge_index, return_attention: bool = False):
        return self.inner(x, self.prune(x, edge_index), return_attention=return_attention)


class WithSkip(nn.Module):
    """Adds a self-only MLP path to any graph model: logits = graph_model(x, G) + MLP(x_i).

    The explanation (attention of the graph model) is untouched, so an invariant-attention model stays exactly
    invariant; the prediction gains the per-flow evidence an MLP uses (the strongest model on UNSW-NB15).
    """

    def __init__(self, inner: nn.Module, in_channels: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.inner = inner
        self.dropout = dropout
        self.skip = nn.Sequential(nn.Linear(in_channels, hidden), nn.ELU(), nn.Dropout(dropout), nn.Linear(hidden, 2))

    @property
    def tau(self):
        return self.inner.tau

    @torch.no_grad()
    def calibrate(self, x, edge_index) -> None:
        if hasattr(self.inner, "calibrate"):
            self.inner.calibrate(x, edge_index)

    def forward(self, x, edge_index, return_attention: bool = False):
        own = self.skip(F.dropout(x, self.dropout, self.training))
        if return_attention:
            logits, att = self.inner(x, edge_index, return_attention=True)
            return logits + own, att
        return self.inner(x, edge_index) + own
