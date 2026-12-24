from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv, SAGEConv
from torch_geometric.utils import softmax

MODEL_KINDS = ("gat", "sa-gat", "dg-gat", "dgsa-gat", "sage", "mlp")


class AnchoredGATConv(nn.Module):
    """GAT layer whose self-loop weight is floored at beta_min (self-anchored attention).

    h_i' = beta * W h_i + (1 - beta) * sum_{j in N(i)} alpha_ij W h_j,
    beta = beta_min + (1 - beta_min) * sigmoid(b),
    where alpha_ij is the usual GAT softmax over neighbours only. In vanilla GAT the
    self-loop competes inside the softmax and can be driven to ~0, so neighbours (including
    injected ones) can take over a node; here they can never exceed 1 - beta_min of it.
    Nodes without neighbours keep their own message with weight 1.
    """

    def __init__(self, in_channels: int, out_channels: int, heads: int = 1, concat: bool = True,
                 dropout: float = 0.0, beta_min: float = 0.5) -> None:
        super().__init__()
        if not 0.0 <= beta_min < 1.0:
            raise ValueError("beta_min must be in [0, 1)")
        self.heads, self.out_channels, self.concat = heads, out_channels, concat
        self.beta_min = float(beta_min)
        self.conv = GATConv(in_channels, out_channels, heads=heads, concat=concat, dropout=dropout,
                            add_self_loops=False, bias=False)
        self.beta_logit = nn.Parameter(torch.zeros(1))
        self.bias = nn.Parameter(torch.zeros(heads * out_channels if concat else out_channels))

    def beta(self) -> torch.Tensor:
        return self.beta_min + (1.0 - self.beta_min) * torch.sigmoid(self.beta_logit)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, return_attention_weights: bool = False):
        n = x.size(0)
        neigh, (edges, alpha) = self.conv(x, edge_index, return_attention_weights=True)
        own = self.conv.lin(x).view(n, self.heads, self.out_channels)
        own = own.reshape(n, -1) if self.concat else own.mean(dim=1)
        has_neigh = torch.zeros(n, dtype=torch.bool, device=x.device)
        has_neigh[edge_index[1]] = True
        beta = torch.where(has_neigh, self.beta(), torch.ones((), device=x.device)).unsqueeze(-1)
        out = beta * own + (1.0 - beta) * neigh + self.bias
        if not return_attention_weights:
            return out
        # Effective weights in GATConv format: neighbours (1 - beta) * alpha, then one self-loop per node.
        loops = torch.arange(n, device=x.device)
        all_edges = torch.cat([edges, torch.stack([loops, loops])], dim=1)
        b = beta.squeeze(-1)
        all_alpha = torch.cat([alpha * (1.0 - b[edges[1]]).unsqueeze(-1),
                               b.unsqueeze(-1).expand(n, alpha.size(-1))], dim=0)
        return out, (all_edges, all_alpha)


class DistanceGatedGATConv(nn.Module):
    """GAT layer with distance-gated attention logits and optional self-anchoring.

    e_ij = LeakyReLU(a_src . W h_j + a_dst . W h_i) - gamma * d_ij^2 / tau^2,
    where d_ij is the distance between flows i and j in the (scaled) input feature space and
    tau the median edge length of the training graph, so an ordinary kNN edge is penalised by
    about gamma and a long (e.g. injected) edge gets an attention weight close to zero.
    Without anchoring the self-loop (d_ii = 0) competes in the softmax as in GAT; with
    `beta_min` set, h_i' = beta W h_i + (1 - beta) sum_{j in N(i)} alpha_ij W h_j.
    """

    def __init__(self, in_channels: int, out_channels: int, heads: int = 1, concat: bool = True,
                 dropout: float = 0.0, gamma: float = 1.0, beta_min: float | None = None,
                 negative_slope: float = 0.2) -> None:
        super().__init__()
        self.heads, self.out_channels, self.concat = heads, out_channels, concat
        self.dropout, self.gamma, self.negative_slope = float(dropout), float(gamma), negative_slope
        self.beta_min = beta_min
        self.lin = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, heads, out_channels))
        self.att_dst = nn.Parameter(torch.empty(1, heads, out_channels))
        self.bias = nn.Parameter(torch.zeros(heads * out_channels if concat else out_channels))
        if beta_min is not None:
            if not 0.0 <= beta_min < 1.0:
                raise ValueError("beta_min must be in [0, 1)")
            self.beta_logit = nn.Parameter(torch.zeros(1))
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def beta(self) -> torch.Tensor:
        return self.beta_min + (1.0 - self.beta_min) * torch.sigmoid(self.beta_logit)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, dist2: torch.Tensor | None = None,
                return_attention_weights: bool = False):
        n, heads, channels = h.size(0), self.heads, self.out_channels
        wh = self.lin(h).view(n, heads, channels)
        if dist2 is None:
            dist2 = torch.zeros(edge_index.size(1), device=h.device)
        keep = edge_index[0] != edge_index[1]
        src, dst, d2 = edge_index[0][keep], edge_index[1][keep], dist2[keep]
        anchored = self.beta_min is not None
        if not anchored:
            loops = torch.arange(n, device=h.device)
            src, dst = torch.cat([src, loops]), torch.cat([dst, loops])
            d2 = torch.cat([d2, torch.zeros(n, device=h.device)])
        logits = F.leaky_relu((wh * self.att_src).sum(-1)[src] + (wh * self.att_dst).sum(-1)[dst],
                              self.negative_slope) - self.gamma * d2.unsqueeze(-1)
        alpha = softmax(logits, dst, num_nodes=n)
        weights = F.dropout(alpha, p=self.dropout, training=self.training)
        agg = torch.zeros_like(wh).index_add_(0, dst, wh[src] * weights.unsqueeze(-1))
        if anchored:
            has_neigh = torch.zeros(n, dtype=torch.bool, device=h.device)
            has_neigh[dst] = True
            beta = torch.where(has_neigh, self.beta(), torch.ones((), device=h.device))
            out = beta.view(n, 1, 1) * wh + (1.0 - beta.view(n, 1, 1)) * agg
        else:
            out = agg
        out = (out.reshape(n, -1) if self.concat else out.mean(dim=1)) + self.bias
        if not return_attention_weights:
            return out
        edges = torch.stack([src, dst])
        if anchored:  # effective weights: neighbours (1 - beta) * alpha, then one self-loop per node
            loops = torch.arange(n, device=h.device)
            edges = torch.cat([edges, torch.stack([loops, loops])], dim=1)
            alpha = torch.cat([alpha * (1.0 - beta[dst]).unsqueeze(-1), beta.unsqueeze(-1).expand(n, heads)])
        return out, (edges, alpha)


class GATClassifier(nn.Module):
    """Two-layer GAT; `anchor_min` adds self-anchoring, `gate_gamma` adds distance-gated attention."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 32,
        heads: int = 2,
        dropout: float = 0.3,
        num_classes: int = 2,
        anchor_min: float | None = None,
        gate_gamma: float | None = None,
    ) -> None:
        super().__init__()
        self.dropout = float(dropout)
        self.gated = gate_gamma is not None
        # Median training-edge length in input space; set by calibrate() before training.
        self.register_buffer("tau", torch.ones(()))
        if self.gated:
            self.conv1 = DistanceGatedGATConv(in_channels, hidden_channels, heads=heads, dropout=dropout,
                                              gamma=gate_gamma, beta_min=anchor_min)
            self.conv2 = DistanceGatedGATConv(hidden_channels * heads, num_classes, heads=1, concat=False,
                                              dropout=dropout, gamma=gate_gamma, beta_min=anchor_min)
        elif anchor_min is None:
            self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
            self.conv2 = GATConv(hidden_channels * heads, num_classes, heads=1, concat=False, dropout=dropout)
        else:
            self.conv1 = AnchoredGATConv(in_channels, hidden_channels, heads=heads, dropout=dropout,
                                         beta_min=anchor_min)
            self.conv2 = AnchoredGATConv(hidden_channels * heads, num_classes, heads=1, concat=False,
                                         dropout=dropout, beta_min=anchor_min)

    @torch.no_grad()
    def calibrate(self, x: torch.Tensor, edge_index: torch.Tensor) -> None:
        """Set tau to the median edge length of the (training) graph; used by the distance gate."""
        src, dst = edge_index[:, edge_index[0] != edge_index[1]]
        if src.numel():
            self.tau.fill_(float((x[src] - x[dst]).norm(dim=-1).median().clamp_min(1e-8)))

    def _conv(self, conv, h, edge_index, dist2, return_attention):
        if self.gated:
            return conv(h, edge_index, dist2, return_attention_weights=return_attention)
        return conv(h, edge_index, return_attention_weights=True) if return_attention else conv(h, edge_index)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, return_attention: bool = False):
        # Gate distances are measured on the clean input features, before dropout.
        dist2 = ((x[edge_index[0]] - x[edge_index[1]]).pow(2).sum(-1) / self.tau ** 2) if self.gated else None
        h = F.dropout(x, p=self.dropout, training=self.training)
        if return_attention:
            h, (edge1, alpha1) = self._conv(self.conv1, h, edge_index, dist2, True)
        else:
            h = self._conv(self.conv1, h, edge_index, dist2, False)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        if return_attention:
            logits, (edge2, alpha2) = self._conv(self.conv2, h, edge_index, dist2, True)
            return logits, ((edge1, alpha1), (edge2, alpha2))
        return self._conv(self.conv2, h, edge_index, dist2, False)

    def embed(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Layer-1 output (eval mode), i.e. the input of the second attention layer."""
        dist2 = ((x[edge_index[0]] - x[edge_index[1]]).pow(2).sum(-1) / self.tau ** 2) if self.gated else None
        return F.elu(self._conv(self.conv1, x, edge_index, dist2, False))


class SAGEClassifier(nn.Module):
    """Two-layer GraphSAGE with mean aggregation (XG-RAID-style baseline); no attention to return."""

    def __init__(self, in_channels: int, hidden_channels: int = 128, dropout: float = 0.2, num_classes: int = 2) -> None:
        super().__init__()
        self.dropout = float(dropout)
        self.conv1 = SAGEConv(in_channels, hidden_channels, aggr="mean")
        self.conv2 = SAGEConv(hidden_channels, num_classes, aggr="mean")

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, return_attention: bool = False):
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.conv1(h, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        logits = self.conv2(h, edge_index)
        return (logits, ()) if return_attention else logits


class MLPClassifier(nn.Module):
    """Graph-free baseline: same two-layer depth, ignores edges."""

    def __init__(self, in_channels: int, hidden_channels: int = 128, dropout: float = 0.2, num_classes: int = 2) -> None:
        super().__init__()
        self.dropout = float(dropout)
        self.lin1 = nn.Linear(in_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, return_attention: bool = False):
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        logits = self.lin2(h)
        return (logits, ()) if return_attention else logits


def build_model(kind: str, in_channels: int, hidden_channels: int, heads: int, dropout: float,
                anchor_min: float | None = None, gate_gamma: float | None = None) -> nn.Module:
    anchor = 0.5 if anchor_min is None else anchor_min
    gamma = 1.0 if gate_gamma is None else gate_gamma
    if kind == "gat":
        return GATClassifier(in_channels, hidden_channels, heads, dropout)
    if kind == "sa-gat":
        return GATClassifier(in_channels, hidden_channels, heads, dropout, anchor_min=anchor)
    if kind == "dg-gat":
        return GATClassifier(in_channels, hidden_channels, heads, dropout, gate_gamma=gamma)
    if kind == "dgsa-gat":
        return GATClassifier(in_channels, hidden_channels, heads, dropout, anchor_min=anchor, gate_gamma=gamma)
    if kind == "sage":
        return SAGEClassifier(in_channels, hidden_channels, dropout)
    if kind == "mlp":
        return MLPClassifier(in_channels, hidden_channels, dropout)
    raise ValueError(f"Unknown model kind {kind!r}; choose from {MODEL_KINDS}")


def model_from_checkpoint(checkpoint: dict) -> nn.Module:
    """Rebuild a model from a checkpoint (older checkpoints without `model_kind` are vanilla GAT)."""
    model = build_model(checkpoint.get("model_kind", "gat"), checkpoint["in_channels"],
                        checkpoint["hidden_channels"], checkpoint["heads"], checkpoint["dropout"],
                        checkpoint.get("anchor_min"), checkpoint.get("gate_gamma"))
    state = dict(checkpoint["model_state"])
    if isinstance(model, GATClassifier):
        state.setdefault("tau", torch.ones(()))  # checkpoints from before the distance gate
    model.load_state_dict(state)
    return model
