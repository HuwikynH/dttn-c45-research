"""SEPARATE RESEARCH (not part of the reports/thesis until the team lead decides).

Defence lab: train candidate defences and evaluate them under every attack used in the thesis.

One process = one data seed: the data are prepared once (same protocol as T2: CICIoT2023 63-file
deduplicated pool, 5,000 flows per class, 70/15/15, kNN neighbors=10 -> 11, min-max, symmetric),
then every variant is trained and attacked on that split.

Variants are given as NAME=key:value,key:value,... with keys
  model     gat | dgsa-gat | mlp | sage
  graph     all | inv        kNN graph (and distance gate) on all features, or only on the
                             features an attacker cannot edit (inv = not in EDITABLE)
  at        float            relaxed L-inf PGD radius for feature adversarial training (0 = off)
  expl      float            weight of the attention-consistency loss (needs at > 0)
  att       all | inv        inv: attention scores computed only from the non-editable input
                             features (both layers), messages from all features (needs graph:inv)
Usage:
  PYTHONPATH=src python defence_lab/code/lab.py --config configs/thesis_t2.yaml --seed 1 \
      --variants gat=model:gat dgsa-inv=model:dgsa-gat,graph:inv --out defence_lab/results/R1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from xai_robustness import cli  # noqa: E402
from xai_robustness.attacks import perturb_edges  # noqa: E402
from baselines import GNNGuardNet, LipschitzGAT, Purified, WithSkip  # noqa: E402
from xai_robustness.faithfulness import deletion_test, summarize_deletion  # noqa: E402
from xai_robustness.feature_pgd import pgd_feature_attack, pgd_linf  # noqa: E402
from xai_robustness.graph import build_knn_edge_index, edge_index_to_pairs  # noqa: E402
from xai_robustness.metrics import classification_metrics, node_attention_stability  # noqa: E402
from xai_robustness.model import DistanceGatedGATConv, GATClassifier, build_model  # noqa: E402
from torch import nn  # noqa: E402
from torch_geometric.utils import softmax  # noqa: E402

# Columns the valid-feature attacker (FlowEditor, thesis T1) can change: pacing, padding, TTL,
# header length and the fields derived from them. Everything else (flags, flag counts, protocol
# indicators, Number, Protocol Type) must stay as it is for the attack to keep working.
EDITABLE = ["Header_Length", "Time_To_Live", "Rate", "IAT", "Min", "Max", "AVG", "Std", "Variance",
            "Tot size", "Tot sum"]

# Threat-model misspecification check: counters a stronger attacker might also change (e.g. by adding
# packets), although the defence treats them as fixed.
EXTRA = ["Number", "ack_count", "syn_count", "fin_count", "rst_count"]

# UNSW-NB15 (pre-registered 16/10/2026, see 04_experiments.md R5): the attacker controls its own
# (source-side) packets and timing, and the fields derived from them; destination-side response
# fields are the misspecification check; connection counters (ct_*), destination TCP state and
# application fields are treated as fixed.
FEATURE_SETS = {
    "ciciot": (EDITABLE, EXTRA),
    "unsw": (["dur", "spkts", "sbytes", "rate", "sttl", "sload", "sloss", "sinpkt", "sjit", "swin", "stcpb",
              "smean", "tcprtt", "synack", "ackdat", "ct_state_ttl"],
             ["dpkts", "dbytes", "dttl", "dload", "dinpkt", "djit", "dmean"]),
}
# Conservative variants (R8): the "misspecification" columns are also treated as attacker-controlled.
FEATURE_SETS["ciciot_cons"] = (FEATURE_SETS["ciciot"][0] + FEATURE_SETS["ciciot"][1], [])
FEATURE_SETS["unsw_cons"] = (FEATURE_SETS["unsw"][0] + FEATURE_SETS["unsw"][1], [])
# R16 (review of 22/10/2026): key columns of unsw_cons that an attacker may still push. Connection counters ct_*
# count the last 100 connections (more connections move them), dloss depends on the sending rate, dtcpb is a
# random sequence number, application fields (trans_depth, response_body_len, is_ftp_login, ct_ftp_cmd,
# ct_flw_http_mthd) follow the requests the attacker sends. The strict set moves all of them to M; the keys left
# are dwin (set by the destination) and is_sm_ips_ports.
UNSW_DOUBT = ["dloss", "dtcpb", "trans_depth", "response_body_len", "is_ftp_login", "ct_srv_src", "ct_dst_ltm",
              "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm", "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm",
              "ct_srv_dst"]
FEATURE_SETS["unsw_strict"] = (FEATURE_SETS["unsw_cons"][0] + UNSW_DOUBT, [])
# Conservative model, attacker that can also edit the doubtful keys (explX / linfX columns).
FEATURE_SETS["unsw_cons_doubt"] = (FEATURE_SETS["unsw_cons"][0], UNSW_DOUBT)


def set_tau_nonzero(model, z: torch.Tensor, edge_index: torch.Tensor) -> None:
    """tau = median of the NON-ZERO training-edge lengths. In the invariant space many flows share identical
    key features, so the plain median can be 0 (clamped to 1e-8), which turns the distance gate into a hard
    'identical keys only' filter with near-uniform weights."""
    src, dst = edge_index[:, edge_index[0] != edge_index[1]]
    lengths = (z[src] - z[dst]).norm(dim=-1)
    lengths = lengths[lengths > 1e-6]
    model.tau.fill_(float(lengths.median().clamp_min(1e-8)) if lengths.numel() else 1.0)


class SubspaceGAT(GATClassifier):
    """GATClassifier whose distance gate is measured on a column subset (all columns if None)."""

    def __init__(self, *args, gate_cols: torch.Tensor | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.register_buffer("gate_cols", gate_cols if gate_cols is not None else torch.empty(0, dtype=torch.long))

    def _space(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, self.gate_cols] if self.gate_cols.numel() else x

    @torch.no_grad()
    def calibrate(self, x: torch.Tensor, edge_index: torch.Tensor) -> None:
        if getattr(self, "tau_nonzero", False):
            set_tau_nonzero(self, self._space(x), edge_index)
        else:
            super().calibrate(self._space(x), edge_index)

    def _dist2(self, x, edge_index):
        if not self.gated:
            return None
        z = self._space(x)
        return (z[edge_index[0]] - z[edge_index[1]]).pow(2).sum(-1) / self.tau ** 2

    def forward(self, x, edge_index, return_attention: bool = False):
        dist2 = self._dist2(x, edge_index)
        h = F.dropout(x, p=self.dropout, training=self.training)
        if return_attention:
            h, (edge1, alpha1) = self._conv(self.conv1, h, edge_index, dist2, True)
        else:
            h = self._conv(self.conv1, h, edge_index, dist2, False)
        h = F.dropout(F.elu(h), p=self.dropout, training=self.training)
        if return_attention:
            logits, (edge2, alpha2) = self._conv(self.conv2, h, edge_index, dist2, True)
            return logits, ((edge1, alpha1), (edge2, alpha2))
        return self._conv(self.conv2, h, edge_index, dist2, False)


class InvariantAttentionConv(DistanceGatedGATConv):
    """Attention layer whose scores see only the key features z (the non-editable input columns).

    e_ij = LeakyReLU(a_src . K z_j + a_dst . K z_i) - gamma * d_ij^2 / tau^2 with d_ij = ||z_i - z_j||,
    alpha_ij = softmax_j(e_ij); the message is still W h_j, so prediction uses every feature while
    the explanation (alpha, and beta when anchored) is a function of z and the graph only.
    """

    def __init__(self, in_channels: int, out_channels: int, key_channels: int, heads: int = 1,
                 concat: bool = True, dropout: float = 0.0, gamma: float = 0.0, beta_min: float | None = None,
                 key_mlp: bool = False) -> None:
        super().__init__(in_channels, out_channels, heads, concat, dropout, gamma, beta_min)
        if key_mlp:  # nonlinear key encoder of z (still a function of z only)
            self.key = nn.Sequential(nn.Linear(key_channels, 64), nn.ELU(), nn.Linear(64, heads * out_channels, bias=False))
        else:
            self.key = nn.Linear(key_channels, heads * out_channels, bias=False)
            nn.init.xavier_uniform_(self.key.weight)

    def forward(self, h, edge_index, dist2, z, return_attention_weights: bool = False):
        n, heads, channels = h.size(0), self.heads, self.out_channels
        wh = self.lin(h).view(n, heads, channels)
        kz = self.key(z).view(n, heads, channels)
        keep = edge_index[0] != edge_index[1]
        src, dst, d2 = edge_index[0][keep], edge_index[1][keep], dist2[keep]
        anchored = self.beta_min is not None
        if not anchored:
            loops = torch.arange(n, device=h.device)
            src, dst = torch.cat([src, loops]), torch.cat([dst, loops])
            d2 = torch.cat([d2, torch.zeros(n, device=h.device)])
        # C45: GNN chấm điểm mỗi cạnh đã dựng từ khóa z và cổng khoảng cách.
        logits = F.leaky_relu((kz * self.att_src).sum(-1)[src] + (kz * self.att_dst).sum(-1)[dst],
                              self.negative_slope) - self.gamma * d2.unsqueeze(-1)
        # Chuẩn hóa theo nút nhận, rồi dùng trọng số để tổng hợp thông điệp.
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
        if anchored:
            loops = torch.arange(n, device=h.device)
            edges = torch.cat([edges, torch.stack([loops, loops])], dim=1)
            alpha = torch.cat([alpha * (1.0 - beta[dst]).unsqueeze(-1), beta.unsqueeze(-1).expand(n, heads)])
        return out, (edges, alpha)


class InvariantAttentionGAT(nn.Module):
    """Two-layer GAT whose attention (explanation) depends only on the key columns and the graph."""

    def __init__(self, in_channels: int, key_cols: torch.Tensor, hidden: int, heads: int, dropout: float,
                 anchor_min: float | None, gate_gamma: float | None, key_mlp: bool = False) -> None:
        super().__init__()
        self.dropout = float(dropout)
        self.register_buffer("key_cols", key_cols)
        self.register_buffer("tau", torch.ones(()))
        k, g = key_cols.numel(), gate_gamma or 0.0
        self.conv1 = InvariantAttentionConv(in_channels, hidden, k, heads, True, dropout, g, anchor_min, key_mlp)
        self.conv2 = InvariantAttentionConv(hidden * heads, 2, k, 1, False, dropout, g, anchor_min, key_mlp)

    @torch.no_grad()
    def calibrate(self, x, edge_index) -> None:
        z = x[:, self.key_cols]
        if getattr(self, "tau_nonzero", False):
            set_tau_nonzero(self, z, edge_index)
            return
        src, dst = edge_index[:, edge_index[0] != edge_index[1]]
        self.tau.fill_(float((z[src] - z[dst]).norm(dim=-1).median().clamp_min(1e-8)))

    def forward(self, x, edge_index, return_attention: bool = False):
        # C45: IA tính attention từ z, còn thông điệp h lấy toàn bộ x, gồm cả M.
        z = x[:, self.key_cols]
        dist2 = (z[edge_index[0]] - z[edge_index[1]]).pow(2).sum(-1) / self.tau ** 2
        h = F.dropout(x, p=self.dropout, training=self.training)
        h, (e1, a1) = self.conv1(h, edge_index, dist2, z, True)
        h = F.dropout(F.elu(h), p=self.dropout, training=self.training)
        logits, (e2, a2) = self.conv2(h, edge_index, dist2, z, True)
        return (logits, ((e1, a1), (e2, a2))) if return_attention else logits


class KnnZMLP(nn.Module):
    """Baseline 'MLP + kNN on z' (R16): the prediction is a plain MLP on all features; the explanation is
    example-based, the key-space neighbours weighted by the distance gate only, w_ij = softmax_j(-d_ij^2 / tau^2).
    Like IA-DGSA-GAT the explanation is a function of z and the graph, but it does not enter the prediction."""

    def __init__(self, in_channels: int, key_cols: torch.Tensor, hidden: int, dropout: float) -> None:
        super().__init__()
        self.mlp = build_model("mlp", in_channels, hidden, 1, dropout)  # created first: same init as the mlp variant
        self.register_buffer("key_cols", key_cols)
        self.register_buffer("tau", torch.ones(()))

    @torch.no_grad()
    def calibrate(self, x, edge_index) -> None:
        set_tau_nonzero(self, x[:, self.key_cols], edge_index)

    def forward(self, x, edge_index, return_attention: bool = False):
        logits = self.mlp(x, edge_index)
        if not return_attention:
            return logits
        z = x[:, self.key_cols]
        keep = edge_index[0] != edge_index[1]
        src, dst = edge_index[0][keep], edge_index[1][keep]
        w = softmax(-(z[src] - z[dst]).pow(2).sum(-1) / self.tau ** 2, dst, num_nodes=x.size(0)).unsqueeze(-1)
        edges = torch.stack([src, dst])
        return logits, ((edges, w), (edges, w))


def top3_sets(edges: torch.Tensor, alpha: torch.Tensor, tol: float = 1e-6):
    """Per target node: the three most-attended neighbours (ties broken by node id, as in the stability metric),
    the tie-inclusive set {j: w_j >= w_(3) - tol} and whether rank 3 and 4 are tied. Self weight excluded."""
    src, dst = edges.cpu().numpy()
    w = alpha.detach().float().mean(-1).cpu().numpy()
    keep = src != dst
    src, dst, w = src[keep], dst[keep], w[keep]
    order = np.lexsort((src, -w, dst))
    src, dst, w = src[order], dst[order], w[order]
    starts = np.flatnonzero(np.r_[True, dst[1:] != dst[:-1]])
    ends = np.r_[starts[1:], len(dst)]
    top, wide, tie = {}, {}, {}
    for a, b in zip(starts, ends):
        node = int(dst[a])
        top[node] = src[a:min(a + 3, b)]
        if b - a >= 3:
            ws = w[a:b] / max(w[a:b].sum(), 1e-12)
            wide[node] = src[a:b][ws >= ws[2] - tol]
            tie[node] = bool(b - a >= 4 and abs(ws[2] - ws[3]) <= tol)
    return top, wide, tie


def parse_variant(text: str) -> dict:
    name, _, body = text.partition("=")
    spec = {"name": name, "model": "gat", "graph": "all", "att": "all", "key": "linear", "at": 0.0, "expl": 0.0,
            "purify": 0.0, "thr": 0.1, "tau": "median", "skip": 0.0, "bmin": -1.0, "car": 0.0}
    for item in filter(None, body.split(",")):
        key, _, value = item.partition(":")
        spec[key] = value if key in ("model", "graph", "att", "key", "tau") else float(value)
    if spec["att"] == "inv" and spec["graph"] != "inv":
        raise SystemExit(f"{name}: att:inv needs graph:inv")
    return spec


def config_args(config: str, seed: int) -> argparse.Namespace:
    parser, subparsers = cli.build_parser()
    values = cli._load_config(config)
    for sp in subparsers:
        own = {action.dest for action in sp._actions}
        sp.set_defaults(**{k: v for k, v in values.items() if k in own})
    return parser.parse_args(["baseline", "--config", config, "--seeds", str(seed)])


def attention_js_loss(model, x_clean, x_adv, edge_index) -> torch.Tensor:
    """Mean per-node Jensen-Shannon divergence between clean and adversarial attention (both layers).

    Both forwards run without dropout (eval mode) so the loss compares the attention the analyst sees.
    """
    was_training = model.training
    model.eval()
    _, att_clean = model(x_clean, edge_index, return_attention=True)
    _, att_adv = model(x_adv, edge_index, return_attention=True)
    model.train(was_training)
    total = x_clean.new_zeros(())
    for (edges, p), (_, q) in zip(att_clean, att_adv):
        dst = edges[1]
        p, q = p.clamp_min(1e-12), q.clamp_min(1e-12)
        m = 0.5 * (p + q)
        per_edge = 0.5 * (p * (p / m).log() + q * (q / m).log())  # [E, heads]
        per_node = torch.zeros(x_clean.size(0), p.size(1), device=p.device).index_add_(0, dst, per_edge)
        total = total + per_node.mean()
    return total / max(len(att_clean), 1)


def attention_divergence(att_ref, att_new, n: int) -> torch.Tensor:
    """Mean per-node JS divergence between two attention lists (differentiable in att_new).

    Edge sets may differ (e.g. a purification step drops different edges after the attack); the weights
    are aligned on the union of edges, a missing edge counting as weight 0.
    """
    total = None
    for (e_ref, p), (e_new, q) in zip(att_ref, att_new):
        k_ref, k_new = e_ref[0] * n + e_ref[1], e_new[0] * n + e_new[1]
        union = torch.unique(torch.cat([k_ref, k_new]))
        heads = p.size(1)
        pf = torch.zeros(union.numel(), heads, device=p.device).index_copy(0, torch.searchsorted(union, k_ref), p.detach())
        qf = torch.zeros(union.numel(), heads, device=q.device).index_copy(0, torch.searchsorted(union, k_new), q)
        pf, qf = pf.clamp_min(1e-12), qf.clamp_min(1e-12)
        m = 0.5 * (pf + qf)
        per_edge = 0.5 * (pf * (pf / m).log() + qf * (qf / m).log())
        dst = union % n
        term = torch.zeros(n, heads, device=p.device).index_add_(0, dst, per_edge).mean()
        total = term if total is None else total + term
    return total


def pgd_columns(model, x, edge_index, rows, cols, epsilon: float, steps: int, objective: str,
                progress=None) -> torch.Tensor:
    """L-inf PGD on the given columns of `rows` only (all other columns fixed).

    objective "evade": push the rows towards "benign"; "explain": maximise the change of the attention
    (mean per-node JS divergence, both layers) on the current graph, i.e. an explanation-manipulation attack.
    """
    rows = torch.as_tensor(rows, dtype=torch.long, device=x.device)
    cols = torch.as_tensor(cols, dtype=torch.long, device=x.device)
    base = x.detach()
    mask = torch.zeros(1, x.size(1), device=x.device)
    mask[0, cols] = 1.0
    delta = torch.zeros_like(base[rows], requires_grad=True)
    step = 2.5 * epsilon / steps
    model.eval()
    if objective == "explain":
        with torch.no_grad():
            _, att_ref = model(base, edge_index, return_attention=True)
    target = torch.zeros(rows.numel(), dtype=torch.long, device=x.device)
    for iteration in range(steps):
        x_new = base.index_copy(0, rows, base[rows] + delta * mask)
        if objective == "explain":
            _, att = model(x_new, edge_index, return_attention=True)
            loss = -attention_divergence(att_ref, att, x.size(0))  # descend the negative = ascend JS
        else:
            loss = F.cross_entropy(model(x_new, edge_index)[rows], target)
        grad, = torch.autograd.grad(loss, delta, allow_unused=True)
        if grad is None:  # the objective does not depend on these columns at all
            break
        with torch.no_grad():
            delta -= step * grad.sign()
            delta.clamp_(-epsilon, epsilon)
        if progress is not None:
            progress(iteration + 1, base.index_copy(0, rows, base[rows] + delta.detach() * mask))
    return base.index_copy(0, rows, base[rows] + delta.detach() * mask)


def car_loss(model, x, y, edges, logits_full) -> torch.Tensor:
    """CAR-style attention regulariser (Wu et al., TMLR 2023), training only.

    For every node, one random incoming edge (j -> i) is deleted (all at once). The relative loss change
    rho_i = CE_without / CE_with sets a target c_ij = sigmoid(rho_i^deg_i - 1), and the final-layer neighbour
    attention alpha_ij is pulled towards it with BCE: attention should be high where deleting the neighbour hurts.
    The attention is still a function of z only, so the invariance of IA models is untouched.
    """
    n = x.size(0)
    nonself = (edges[0] != edges[1]).nonzero().squeeze(1)
    src, dst = edges[0][nonself], edges[1][nonself]
    order = torch.argsort(dst.double() + 0.5 * torch.rand(dst.numel(), device=x.device, dtype=torch.float64))
    first = torch.ones_like(order, dtype=torch.bool)
    first[1:] = dst[order][1:] != dst[order][:-1]
    chosen = order[first]
    keep = torch.ones(edges.size(1), dtype=torch.bool, device=x.device)
    keep[nonself[chosen]] = False
    ce_full = F.cross_entropy(logits_full, y, reduction="none").detach()
    ce_del = F.cross_entropy(model(x, edges[:, keep]), y, reduction="none").detach()
    deg = torch.zeros(n, device=x.device).index_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
    cdst, csrc = dst[chosen], src[chosen]
    rho = (ce_del[cdst] / ce_full[cdst].clamp_min(1e-8)).clamp(0, 10)
    target = torch.sigmoid((rho ** deg[cdst]).clamp(max=1e4) - 1)
    _, att = model(x, edges, return_attention=True)
    e2, a2 = att[-1]
    w = a2.float().mean(-1)
    neigh = e2[0] != e2[1]
    denom = torch.zeros(n, device=x.device).index_add_(0, e2[1][neigh], w[neigh])
    keys = e2[0] * n + e2[1]
    sorted_keys, idx = keys.sort()
    pos = idx[torch.searchsorted(sorted_keys, csrc * n + cdst).clamp(max=keys.numel() - 1)]
    alpha = (w[pos] / denom[cdst].clamp_min(1e-12)).clamp(1e-6, 1 - 1e-6)
    return F.binary_cross_entropy(alpha, target)


def build_lab_model(spec: dict, args, n_in: int, inv_cols: list[int]) -> torch.nn.Module:
    """Shared architecture factory for training and restoring thesis checkpoints."""
    a = args
    if spec["model"] == "mlp-knnz":
        if spec["graph"] != "inv":
            raise ValueError("mlp-knnz needs graph:inv")
        return KnnZMLP(n_in, torch.tensor(inv_cols), a.hidden_channels, a.dropout)
    if spec["model"] in ("gat", "dgsa-gat"):
        gated = spec["model"] == "dgsa-gat"
        anchor = spec["bmin"] if spec["bmin"] >= 0 else a.anchor_min
        if spec["att"] == "inv":
            return InvariantAttentionGAT(n_in, torch.tensor(inv_cols), a.hidden_channels, a.heads, a.dropout,
                                         anchor if gated else None, a.gate_gamma if gated else None,
                                         key_mlp=spec["key"] == "mlp")
        cols = torch.tensor(inv_cols) if spec["graph"] == "inv" else None
        return SubspaceGAT(n_in, a.hidden_channels, a.heads, a.dropout,
                           anchor_min=a.anchor_min if gated else None,
                           gate_gamma=a.gate_gamma if gated else None, gate_cols=cols)
    if spec["model"] == "gnnguard":
        return GNNGuardNet(n_in, a.hidden_channels * a.heads, a.dropout, spec["thr"])
    if spec["model"] == "lipgat":
        return LipschitzGAT(n_in, a.hidden_channels, a.heads, a.dropout)
    return build_model(spec["model"], n_in, a.hidden_channels, a.heads, a.dropout, a.anchor_min, a.gate_gamma)


def assemble_lab_model(spec: dict, args, n_in: int, inv_cols: list[int]) -> torch.nn.Module:
    """Apply the same calibration option and self path for training and checkpoint loading.

    Similarity-purification wrappers need training-edge statistics and are added by Lab.train.
    """
    model = build_lab_model(spec, args, n_in, inv_cols)
    if spec["tau"] == "nz":
        model.tau_nonzero = True
    if spec["skip"] > 0:
        model = WithSkip(model, n_in, 128, args.dropout)
    return model


class Lab:
    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        self.args, self.device = args, device
        splits, metadata, preprocessor, self.raw_test = cli._prepare(args, args.seeds[0])
        self.columns = preprocessor.columns
        self.preprocessor = preprocessor.state_dict()
        drop = list(getattr(args, "drop_after", []))
        if drop:
            # Ablation (R16, M8): remove columns AFTER sampling and scaling, so the flows and the split are exactly
            # those of the main runs; the full-feature kNN graph is rebuilt without them. The valid-feature editor
            # round-trips every original column, so it cannot be used together with this option.
            keep = [i for i, c in enumerate(self.columns) if c not in drop]
            if len(keep) != len(self.columns) - len(drop):
                raise SystemExit(f"--drop-after: unknown column in {drop}")
            self.columns = [self.columns[i] for i in keep]
            self.preprocessor = None
            splits = {name: (x[:, keep], y, build_knn_edge_index(x[:, keep], neighbors=args.neighbors, metric=args.metric,
                                                                  symmetric=args.symmetric, backend=args.knn_backend))
                      for name, (x, y, _) in splits.items()}
        editable, extra = FEATURE_SETS[getattr(args, "feature_set", "ciciot")]
        editable, extra = [c for c in editable if c not in drop], [c for c in extra if c not in drop]
        missing = sorted(set(editable + extra) - set(self.columns))
        if missing:
            raise SystemExit(f"feature set columns not in the data: {missing}")
        self.inv_cols = [i for i, c in enumerate(self.columns) if c not in editable]
        self.edit_cols = [i for i, c in enumerate(self.columns) if c in editable]
        self.extra_cols = self.edit_cols + [i for i, c in enumerate(self.columns) if c in extra]
        print(f"features: {len(self.columns)} total, {len(self.edit_cols)} editable, {len(self.inv_cols)} invariant", flush=True)
        self.data = {name: (torch.from_numpy(x).to(device), y) for name, (x, y, _) in splits.items()}
        self.edges_all = {name: e for name, (_, _, e) in splits.items()}
        self.edges_inv = {name: self.knn(x, "inv") for name, (x, _, _) in splits.items()}

    def knn(self, x, space: str) -> torch.Tensor:
        x = x.detach().cpu().numpy() if torch.is_tensor(x) else x
        z = x[:, self.inv_cols] if space == "inv" else x
        a = self.args
        return build_knn_edge_index(z, neighbors=a.neighbors, metric=a.metric, symmetric=a.symmetric,
                                    backend="torch", device=self.device,
                                    stable_ties=getattr(a, "stable_knn_ties", False))

    def boundary_ties(self, z: np.ndarray) -> float | None:
        """Share of test nodes whose L-th and (L+1)-th nearest key distances are equal (L = list size). For these
        nodes the graph condition of the certificate fails for any perturbation > 0 (R16, C3)."""
        if not hasattr(self, "_boundary"):
            self._boundary = None
            if len(z) <= 6000:
                d = torch.cdist(torch.from_numpy(z).double(), torch.from_numpy(z).double())
                d.fill_diagonal_(float("inf"))
                srt = d.sort(dim=1).values
                size = self.args.neighbors + 1
                self._boundary = float(((srt[:, size] - srt[:, size - 1]).abs() < 1e-9).double().mean())
        return self._boundary

    @staticmethod
    def misleading(top0, wide0, att_new, kept, y, family) -> dict:
        """R16 (M1): does the attack change WHAT the explanation says, for alerts the model still raises?
        Over attack flows detected before and after the attack: share of top-3 neighbours that are benign and that
        share the flow's own attack family, before and after; 'flip to benign': majority of the top-3 was attack
        and becomes benign; 'family lost': majority had the flow's family and no longer has; 'misleading': either.
        Also the tie-inclusive top-3 overlap over all nodes (C3)."""
        top1, wide1, _ = top3_sets(*att_new)
        rows = []
        for node in np.flatnonzero(kept):
            t0, t1 = top0.get(int(node)), top1.get(int(node))
            if t0 is None or t1 is None or not len(t0) or not len(t1):
                continue
            b0, b1 = float(np.mean(y[t0] == 0)), float(np.mean(y[t1] == 0))
            f0, f1 = float(np.mean(family[t0] == family[node])), float(np.mean(family[t1] == family[node]))
            flip, lost = b0 < 0.5 and b1 > 0.5, f0 > 0.5 and f1 <= 0.5
            rows.append((b0, b1, f0, f1, flip, lost, flip or lost))
        jac = [len(set(wide0[n]) & set(wide1[n])) / max(len(set(wide0[n]) | set(wide1[n])), 1)
               for n in wide0 if n in wide1]
        out = {"top3_tieaware_jaccard": float(np.mean(jac)) if jac else None, "m1_n": len(rows)}
        if rows:
            arr = np.array(rows, dtype=float).mean(axis=0)
            for name, v in zip(("benign_share_before", "benign_share_after", "family_share_before", "family_share_after",
                                "flip_to_benign", "family_lost", "misleading"), arr):
                out[f"m1_{name}"] = float(v)
        return out

    def edges(self, split: str, space: str) -> torch.Tensor:
        return (self.edges_inv if space == "inv" else self.edges_all)[split].to(self.device)

    def build(self, spec: dict) -> torch.nn.Module:
        return build_lab_model(spec, self.args, len(self.columns), self.inv_cols)

    def train(self, spec: dict) -> tuple[torch.nn.Module, dict]:
        a, dev = self.args, self.device
        torch.manual_seed(a.seeds[0])
        np.random.seed(a.seeds[0])
        xtr, ytr_np = self.data["train"]
        xva, yva_np = self.data["val"]
        ytr, yva = torch.from_numpy(ytr_np).to(dev), torch.from_numpy(yva_np).to(dev)
        etr, eva = self.edges("train", spec["graph"]), self.edges("val", spec["graph"])
        # C45: tạo GNN để huấn luyện trên đồ thị. Nhãn ytr dùng để tính loss.
        model = assemble_lab_model(spec, a, len(self.columns), self.inv_cols).to(dev)
        if spec["purify"] > 0:
            # Similarity purification: threshold = this quantile of training-edge cosine similarities.
            src, dst = etr[:, etr[0] != etr[1]]
            sims = F.cosine_similarity(xtr[src], xtr[dst], dim=-1)
            model = Purified(model, float(sims.quantile(spec["purify"]))).to(dev)
        if hasattr(model, "calibrate"):
            model.calibrate(xtr, etr)
        opt = torch.optim.Adam(model.parameters(), lr=a.learning_rate, weight_decay=a.weight_decay)
        attack_rows = np.flatnonzero(ytr_np == 1)
        best, best_loss, best_epoch, stale = None, float("inf"), 0, 0
        self.last_curve = []  # (epoch, train loss, validation loss), saved by --save-curves
        started = time.perf_counter()
        for epoch in range(1, a.epochs + 1):
            x_adv = None
            if spec["at"] > 0:
                model.eval()
                x_adv = pgd_linf(model, xtr, etr, attack_rows, spec["at"], 10)
            model.train()
            opt.zero_grad()
            logits_tr = model(xtr, etr)
            loss = F.cross_entropy(logits_tr, ytr)
            if spec["car"] > 0:
                loss = loss + spec["car"] * car_loss(model, xtr, ytr, etr, logits_tr)
            if x_adv is not None:
                loss = 0.5 * loss + 0.5 * F.cross_entropy(model(x_adv, etr), ytr)
                if spec["expl"] > 0:
                    loss = loss + spec["expl"] * attention_js_loss(model, xtr, x_adv, etr)
            loss.backward()
            opt.step()
            model.eval()
            with torch.no_grad():
                val = float(F.cross_entropy(model(xva, eva), yva))
            self.last_curve.append((epoch, float(loss.item()), val))
            if val < best_loss:
                best_loss, best_epoch, stale = val, epoch, 0
                best = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            if stale >= a.patience:
                break
        model.load_state_dict(best)
        model.eval()
        return model, {"best_epoch": best_epoch, "epochs": epoch, "train_seconds": round(time.perf_counter() - started, 2)}

    def evaluate(self, spec: dict, model) -> list[dict]:
        x, y = self.data["test"]
        space = spec["graph"]
        e0 = self.edges("test", space)
        has_att = spec["model"] in ("gat", "dgsa-gat", "gnnguard", "lipgat", "mlp-knnz")
        with torch.no_grad():
            out = model(x, e0, return_attention=True) if has_att else (model(x, e0), ())
        logits0, att0 = out
        pred0 = logits0.argmax(-1).cpu().numpy()
        clean = classification_metrics(y, pred0)
        detected, benign_ok = (y == 1) & (pred0 == 1), (y == 0) & (pred0 == 0)
        att0 = [(e.cpu(), w.cpu()) for e, w in att0]
        family = np.asarray(self.raw_test).astype(str)
        extra = {}
        if has_att:
            # R16 diagnostics (C3): ties in the explanation and how many distinct key values a neighbourhood has.
            top0, wide0, tie0 = top3_sets(*att0[-1])
            extra["top3_tie_share"] = float(np.mean(list(tie0.values()))) if tie0 else None
            z_np = x[:, self.inv_cols].cpu().numpy()
            key_id = np.unique(z_np.round(9), axis=0, return_inverse=True)[1].reshape(-1)
            s_, d_ = e0.cpu().numpy()
            nb = pd.DataFrame({"dst": d_[s_ != d_], "key": key_id[s_[s_ != d_]]})
            per = nb.groupby("dst")["key"].agg(["nunique", "size"])
            extra["key_classes_mean"] = float(per["nunique"].mean())
            extra["key_class_ratio"] = float((per["nunique"] / per["size"]).mean())
            extra["neighbours_mean"] = float(per["size"].mean())
            extra["zero_key_edge_share"] = float((np.linalg.norm(z_np[s_[s_ != d_]] - z_np[d_[s_ != d_]], axis=1) < 1e-9).mean())
            extra["key_boundary_tie_share"] = self.boundary_ties(z_np)
        if has_att:
            # How informative is the explanation? Normalised entropy of each node's neighbour attention
            # (1 = all neighbours weighted equally), layer 2, nodes with >= 2 neighbours.
            edges2, alpha2 = att0[-1]
            src2, dst2 = edges2.numpy()
            w2 = alpha2.float().mean(-1).numpy()
            keep = src2 != dst2
            frame = pd.DataFrame({"dst": dst2[keep], "w": w2[keep]})
            frame["w"] = frame["w"] / frame.groupby("dst")["w"].transform("sum").clip(lower=1e-12)
            ent = frame.assign(h=-frame["w"] * np.log(frame["w"].clip(lower=1e-12))).groupby("dst").agg(h=("h", "sum"), n=("w", "size"))
            ent = ent[ent["n"] >= 2]
            extra["att_norm_entropy"] = float((ent["h"] / np.log(ent["n"])).mean())
        extra["tau_value"] = float(model.tau) if hasattr(model, "tau") else None
        rows = [{"attack": "clean", "eps": 0.0, **{f"clean_{k}": v for k, v in clean.items()}, **extra}]

        def outcome(x_new, e_new, attack: str, eps: float, extra: dict | None = None) -> dict:
            with torch.no_grad():
                out = model(x_new, e_new.to(self.device), return_attention=True) if has_att else (model(x_new, e_new.to(self.device)), ())
            pred = out[0].argmax(-1).cpu().numpy()
            n_ev, n_fa = int((detected & (pred == 0)).sum()), int((benign_ok & (pred == 1)).sum())
            rec = {"attack": attack, "eps": eps, "evasion": n_ev / max(int(detected.sum()), 1),
                   "false_alarm": n_fa / max(int(benign_ok.sum()), 1),
                   "induced_error": (n_ev + n_fa) / max(int(detected.sum() + benign_ok.sum()), 1),
                   "accuracy": classification_metrics(y, pred)["accuracy"], **(extra or {})}
            if has_att:
                for layer, ((ea, wa), (eb, wb)) in enumerate(zip(att0, out[1]), start=1):
                    s = node_attention_stability(ea, wa, eb.cpu(), wb.cpu(), top_k=3)
                    rec[f"l{layer}_js"] = s["node_js_mean"]
                    rec[f"l{layer}_js_changed"] = s["node_js_changed_mean"]
                    rec[f"l{layer}_js_unchanged"] = s["node_js_unchanged_mean"]
                    rec[f"l{layer}_top3_jaccard"] = s["node_topk_jaccard_mean"]
                rec.update(self.misleading(top0, wide0, out[1][-1], detected & (pred == 1), y, family))
            return rec

        if has_att and self.faith:
            # Deletion test (clean graph): removing the top-attention neighbour vs a random one.
            # A purified model is tested on the graph it actually uses (pruned edges have no attention).
            m, e = (model.inner, model.prune(x, e0)) if isinstance(model, Purified) else (model, e0)
            ks = tuple(getattr(self, "faith_k", (1,)))
            summary = summarize_deletion(deletion_test(m, x, e, k_values=ks, random_repeats=5, seed=11))
            rows.append({"attack": "faith", "eps": 0.0, **{f"k{k}_{key}": summary.get(f"k{k}_{key}") for k in ks for key in (
                "delta_top_l2", "delta_random", "delta_bottom_l2", "top_l2_minus_random", "share_top_l2_gt_random",
                "flip_top_l2", "flip_random", "n_nodes")}})
        z = x[:, self.inv_cols].cpu().numpy() if space == "inv" else x.cpu().numpy()
        for budget in getattr(self, "edge_budgets", (0.05,)):
            for mode in ("cross", "cross_near"):
                e_att, _ = perturb_edges(e0.cpu(), len(y), budget, mode, 11, labels=y, features=z)
                rows.append(outcome(x, e_att, f"edge_{mode}", budget))
        attack_rows = np.flatnonzero(y == 1)
        before = edge_index_to_pairs(e0.cpu())
        for kind, eps in self.attacks:
            if kind == "none":
                continue
            if kind == "valid":
                x_adv, _ = pgd_feature_attack(model, x, e0, attack_rows, self.preprocessor, eps, steps=50)
                # FlowEditor round-trips every column through the scaler; copy the columns it does not
                # edit back exactly so float32 round-off (~1e-8) cannot flip kNN ties.
                inv = torch.as_tensor(self.inv_cols, device=x.device)
                x_adv[:, inv] = x[:, inv]
            elif kind == "linf":
                x_adv = pgd_linf(model, x, e0, attack_rows, eps, 50)
            elif kind == "linfM":  # relaxed, but only on the attacker-controlled columns
                x_adv = pgd_columns(model, x, e0, attack_rows, self.edit_cols, eps, 50, "evade")
            elif kind == "linfX":  # misspecified threat model: also the EXTRA counters
                x_adv = pgd_columns(model, x, e0, attack_rows, self.extra_cols, eps, 50, "evade")
            elif kind in ("explM", "explX"):  # explanation manipulation on the attacker-controlled columns
                if not has_att:
                    continue
                cols = self.edit_cols if kind == "explM" else self.extra_cols
                x_adv = pgd_columns(model, x, e0, attack_rows, cols, eps, 50, "explain")
            else:
                raise ValueError(kind)
            for graph in ("fixed", "rebuild"):
                e_new = e0 if graph == "fixed" else self.knn(x_adv, space)
                changed = len(before ^ edge_index_to_pairs(e_new.cpu())) / max(len(before), 1)
                rows.append(outcome(x_adv, e_new, f"{kind}_{graph}", eps, {"edges_changed": changed}))
        return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/thesis_t2.yaml")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override training settings, e.g. epochs=1000 patience=50")
    p.add_argument("--feature-set", default="ciciot", choices=sorted(FEATURE_SETS),
                   help="which columns the attacker controls (valid attack only exists for ciciot)")
    p.add_argument("--faith", action="store_true", help="also run the attention deletion test on the clean graph")
    p.add_argument("--attacks", nargs="+", default=["valid:1.0", "linf:0.1", "linf:0.25"],
                   help="kind:eps with kind in valid | linf | linfM | explM | none")
    p.add_argument("--edge-budgets", type=float, nargs="+", default=[0.05], help="edge-injection budgets")
    p.add_argument("--faith-k", type=int, nargs="+", default=[1], help="neighbours deleted in the deletion test")
    p.add_argument("--save-curves", action="store_true", help="write per-epoch train/validation loss")
    p.add_argument("--drop-after", nargs="*", default=[], help="columns removed after sampling/scaling (ablation)")
    cmd = p.parse_args()
    if cmd.drop_after and any(a.startswith("valid") for a in cmd.attacks):
        raise SystemExit("--drop-after cannot be combined with the valid-feature attack")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = config_args(cmd.config, cmd.seed)
    args.feature_set = cmd.feature_set
    args.drop_after = cmd.drop_after
    for item in cmd.set:
        key, value = item.split("=", 1)
        setattr(args, key, type(getattr(args, key))(value))
    lab = Lab(args, device)
    lab.faith = cmd.faith
    lab.attacks = [(a.split(":")[0], float(a.split(":")[1]) if ":" in a else 0.0) for a in cmd.attacks]
    lab.edge_budgets = tuple(cmd.edge_budgets)
    lab.faith_k = tuple(cmd.faith_k)
    curves = {}
    out = Path(cmd.out)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for text in cmd.variants:
        spec = parse_variant(text)
        model, info = lab.train(spec)
        curves[spec["name"]] = lab.last_curve
        for row in lab.evaluate(spec, model):
            records.append({"variant": spec["name"], "seed": cmd.seed, **{k: spec[k] for k in ("model", "graph", "att", "key", "at", "expl", "purify", "thr", "tau", "skip", "bmin", "car")},
                            **info, **row})
        print(f"seed {cmd.seed} {spec['name']}: done ({info})", flush=True)
    (out / f"records_seed{cmd.seed}.json").write_text(json.dumps(records, indent=1))
    if cmd.save_curves:
        (out / f"curves_seed{cmd.seed}.json").write_text(json.dumps(curves))


if __name__ == "__main__":
    main()
