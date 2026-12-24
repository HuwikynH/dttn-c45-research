"""SEPARATE RESEARCH. Proposition 2: certified explanation stability of IA-DGSA-GAT when the threat model is
misspecified, i.e. the attacker can also change some "key" columns X (columns the defence assumed fixed).

Setting:
- Attack flows A move their key vector z by delta_i, supported on X, with ||delta_i||_2 <= eps2;
  every other flow is unchanged.
- Per layer and head, the IA logit is e_ij = LeakyReLU(u_s . z_j + u_d . z_i) - gamma ||z_i - z_j||^2 / tau^2,
  with u_s = K^T a_src and u_d = K^T a_dst.

(a) Logit bound. LeakyReLU is 1-Lipschitz and delta lives on X, so
    |e'_ij - e_ij| <= ||u_s|X|| eps_j + ||u_d|X|| eps_i + (gamma / tau^2) (2 ||(z_i - z_j)|X|| v_ij + v_ij^2),
    where v_ij = eps_i + eps_j and eps_i = eps2 if i is in A, else 0.
(b) Softmax lemma. If every logit of node i changes by at most D_i, every attention ratio changes by at most
    exp(2 D_i), so KL(alpha || alpha') <= 2 D_i in both directions. Hence JSD <= (KL + KL') / 4 <= D_i
    (Lin 1991). The same holds for the head-average used by the metric, with D_i = max over heads.
    So JS distance (base 2) <= sqrt(min(D_i, ln 2) / ln 2).
(c) Graph certificate (rebuilt kNN). Each pairwise distance moves by at most eps_j + eps_l, and order
    statistics are 1-Lipschitz. So node i keeps exactly the same neighbours if:
    - its own top-L list is stable: gap(L, L+1) > 2 m_i;
    - every other node j keeps i in, or keeps i out of, its list with margin m_j = eps_j + eps2.
    If so, (a)+(b) apply to the rebuilt graph as well.

The script trains IA-DGSA-GAT, computes the certificate per node, then runs the strongest attack we have
(the explanation attack, restricted to the X columns, L-inf eps -> ||delta||_2 <= eps sqrt(|X|)). It checks
that no certified node exceeds its bound, and records how DGSA-GAT behaves under the same attack.

Usage: PYTHONPATH=src python defence_lab/code/certify.py --dataset ciciot --seed 1 [--cpu]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import Lab, config_args, parse_variant, pgd_columns, FEATURE_SETS  # noqa: E402
from xai_robustness.metrics import _attention_by_target, js_distance  # noqa: E402

# Residual misspecification for the conservative sets (R13c, fixed before running): columns the defence still
# treats as invariant but that an attacker could plausibly push by opening extra connections or setting flags.
CERT_X = {"ciciot_cons": ["fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number"],
          "unsw_cons": ["ct_srv_src", "ct_dst_ltm", "ct_src_ltm", "ct_srv_dst", "ct_dst_src_ltm"]}
CONFIGS = {"ciciot": ("configs/thesis_t2.yaml", []), "unsw": ("configs/paper_unsw_v2.yaml", ["epochs=1000", "patience=50"])}
EPS = [0.00001, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.02, 0.05]


def per_node_js(att_a, att_b) -> list[dict[int, float]]:
    out = []
    for (ea, wa), (eb, wb) in zip(att_a, att_b):
        left, right = _attention_by_target(ea, wa), _attention_by_target(eb, wb)
        layer = {}
        for node in set(left) & set(right):
            keys = sorted(set(left[node]) | set(right[node]))
            p = np.array([left[node].get(k, 0.0) for k in keys])
            q = np.array([right[node].get(k, 0.0) for k in keys])
            if p.sum() > 0 and q.sum() > 0:
                layer[node] = js_distance(p, q)
        out.append(layer)
    return out


def logit_bounds(model, z: torch.Tensor, edges: torch.Tensor, eps_node: torch.Tensor, xpos: torch.Tensor):
    """Per layer: per-node bound D_i on the change of any incoming logit (max over neighbours and heads)."""
    src, dst = edges[:, edges[0] != edges[1]]
    diff_x = (z[dst] - z[src])[:, xpos].norm(dim=-1)
    v = eps_node[src] + eps_node[dst]
    bounds = []
    model = getattr(model, "inner", model)  # WithSkip: the attention lives in the wrapped IA model
    for conv in (model.conv1, model.conv2):
        heads, ch = conv.heads, conv.out_channels
        k = conv.key.weight.view(heads, ch, -1)  # [heads, C, key_dim]
        u_s = torch.einsum("hc,hck->hk", conv.att_src[0], k)[:, xpos].norm(dim=-1)  # [heads]
        u_d = torch.einsum("hc,hck->hk", conv.att_dst[0], k)[:, xpos].norm(dim=-1)
        gate = conv.gamma / float(model.tau) ** 2 * (2 * diff_x * v + v ** 2)  # [E]
        per_edge = (u_s.unsqueeze(0) * eps_node[src].unsqueeze(-1) + u_d.unsqueeze(0) * eps_node[dst].unsqueeze(-1)
                    + gate.unsqueeze(-1)).max(dim=-1).values
        node = torch.zeros(z.size(0), device=z.device).scatter_reduce(0, dst, per_edge, reduce="amax", include_self=True)
        bounds.append(node)
    return bounds


def graph_certificate(z: torch.Tensor, eps_node: torch.Tensor, list_size: int) -> torch.Tensor:
    """True for nodes whose rebuilt-kNN neighbourhood provably cannot change."""
    d = torch.cdist(z, z)
    d.fill_diagonal_(float("inf"))
    srt = d.sort(dim=1).values
    lo, hi = srt[:, list_size - 1], srt[:, list_size]
    emax = eps_node.max()
    m = eps_node + emax  # largest possible move of any distance from j
    own_ok = (hi - lo) > 2 * m
    # Membership of i in list(j), for every pair: rows j, columns i.
    move = eps_node.unsqueeze(1) + eps_node.unsqueeze(0)
    inside = d <= lo.unsqueeze(1)
    keep_in = d + move < (hi - m).unsqueeze(1)
    keep_out = d - move > (lo + m).unsqueeze(1)
    pair_ok = torch.where(inside, keep_in, keep_out)
    pair_ok.fill_diagonal_(True)
    return own_ok & pair_ok.all(dim=0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(CONFIGS), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--tau", choices=["median", "nz"], default="median", help="IA tau mode (see lab.set_tau_nonzero)")
    p.add_argument("--skip", action="store_true", help="final configuration: IA model with the self-only MLP path")
    p.add_argument("--feature-set", help="e.g. ciciot_cons / unsw_cons (default: the dataset's standard set)")
    p.add_argument("--out", default="defence_lab/results/R8c_certify")
    p.add_argument("--x-cols", nargs="*", help="override the misspecified columns X (R16: the doubtful UNSW keys)")
    cmd = p.parse_args()
    device = torch.device("cpu" if cmd.cpu or not torch.cuda.is_available() else "cuda")
    config, overrides = CONFIGS[cmd.dataset]
    args = config_args(config, cmd.seed)
    args.feature_set = cmd.feature_set or cmd.dataset
    for item in overrides:
        key, value = item.split("=")
        setattr(args, key, type(getattr(args, key))(value))
    lab = Lab(args, device)
    extra = CERT_X[args.feature_set] if args.feature_set in CERT_X else FEATURE_SETS[cmd.dataset][1]
    if cmd.x_cols:
        extra = cmd.x_cols
    x_cols = [i for i, c in enumerate(lab.columns) if c in extra]          # misspecified columns (feature index)
    xpos = torch.tensor([lab.inv_cols.index(i) for i in x_cols], device=device)  # their position inside z
    x, y = lab.data["test"]
    attack_rows = np.flatnonzero(y == 1)
    skip = ",skip:1" if cmd.skip else ""
    models = {"ia-dgsa": lab.train(parse_variant(f"ia-dgsa=model:dgsa-gat,graph:inv,att:inv,tau:{cmd.tau}{skip}"))[0],
              "dgsa": lab.train(parse_variant("dgsa=model:dgsa-gat"))[0]}
    ia = models["ia-dgsa"]
    z = x[:, lab.inv_cols]
    e0 = lab.edges("test", "inv")
    with torch.no_grad():
        _, att0 = ia(x, e0, return_attention=True)
        dg_e0 = lab.edges("test", "all")
        _, dg_att0 = models["dgsa"](x, dg_e0, return_attention=True)
    rows = []
    for eps_inf in EPS:
        eps2 = eps_inf * math.sqrt(len(x_cols))
        eps_node = torch.zeros(len(y), device=device)
        eps_node[torch.as_tensor(attack_rows, device=device)] = eps2
        with torch.no_grad():
            bounds = logit_bounds(ia, z, e0, eps_node, xpos)
            cert_graph = graph_certificate(z, eps_node, args.neighbors + 1).cpu().numpy()
        js_bound = [np.sqrt(np.minimum(b.cpu().numpy(), math.log(2)) / math.log(2)) for b in bounds]
        x_adv = pgd_columns(ia, x, e0, attack_rows, x_cols, eps_inf, 50, "explain")
        e1 = lab.knn(x_adv, "inv").to(device)
        rec = {"dataset": cmd.dataset, "seed": cmd.seed, "tau_mode": cmd.tau, "eps_inf": eps_inf, "eps2": eps2, "n_x_cols": len(x_cols),
               "feature_set": args.feature_set, "skip": cmd.skip, "tau": float(ia.tau), "eps2_over_tau": eps2 / float(ia.tau),
               "frac_nodes_untouched": float((bounds[1] == 0).float().mean()),
               "graph_certified_frac": float(cert_graph.mean())}
        for graph, edges in (("fixed", e0), ("rebuild", e1)):
            with torch.no_grad():
                _, att1 = ia(x_adv, edges, return_attention=True)
            measured = per_node_js(att0, att1)
            for layer in (0, 1):
                nodes = [n for n in measured[layer] if graph == "fixed" or cert_graph[n]]
                b = np.array([js_bound[layer][n] for n in nodes])
                m = np.array([measured[layer][n] for n in nodes])
                tag = f"{graph}_l{layer + 1}"
                rec[f"{tag}_n_cert"] = len(nodes)
                rec[f"{tag}_bound_mean"] = float(b.mean()) if len(b) else None
                rec[f"{tag}_frac_bound_le_0.1"] = float((b <= 0.1).mean()) if len(b) else None
                rec[f"{tag}_measured_mean"] = float(m.mean()) if len(m) else None
                rec[f"{tag}_violations"] = int((m > b + 1e-6).sum())
                rec[f"{tag}_measured_all_mean"] = float(np.mean(list(measured[layer].values())))
        # Same attack budget against DGSA-GAT (no certificate), for comparison.
        dg = models["dgsa"]
        dx = pgd_columns(dg, x, dg_e0, attack_rows, x_cols, eps_inf, 50, "explain")
        with torch.no_grad():
            _, dg_att1 = dg(dx, lab.knn(dx, "all").to(device), return_attention=True)
        rec["dgsa_rebuild_l2_measured_mean"] = float(np.mean(list(per_node_js(dg_att0, dg_att1)[1].values())))
        rows.append(rec)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    out = Path(cmd.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"certify_{args.feature_set}_{cmd.tau}{'_skip' if cmd.skip else ''}{'_x' + str(len(extra)) if cmd.x_cols else ''}_seed{cmd.seed}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
