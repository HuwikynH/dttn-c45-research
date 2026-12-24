"""White-box PGD evasion on flow features, restricted to the valid edits of feature_attacks.py.

The attacker controls only its own (attack) flows and wants them classified as benign. Each attack
flow gets four edit parameters with box constraints set by epsilon:
  pace     log f in [-log(1+eps), log(1+eps)]  -> IAT * f, Rate / f
  padding  g in [1, 1+eps]                     -> Min, AVG, Max, Std * g (sizes only grow)
  TTL      u in [-1, 1]                        -> TTL * (1 + eps*u), clipped to [0, 255]
  header   v in [0, 1]                         -> Header_Length * (1 + eps*v), clipped to <= 60
Derived fields are recomputed (Variance = Std^2, Tot size = AVG, Tot sum = AVG * Number) and every
other field stays fixed. Gradients go through the whole model, including the distance gate of
DGSA-GAT, on the current graph; the kNN graph can then be rebuilt from the perturbed features.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as F

from .feature_attacks import HEADER, HEADER_MAX, SIZES, TTL, TTL_MAX


class FlowEditor:
    """Differentiable map (standardized features, edit parameters) -> edited standardized features."""

    def __init__(self, preprocessor: dict, device: torch.device) -> None:
        self.col = {name: i for i, name in enumerate(preprocessor["kept_columns"])}
        self.mean = torch.tensor(preprocessor["scaler_mean"], dtype=torch.float32, device=device)
        self.scale = torch.tensor(preprocessor["scaler_scale"], dtype=torch.float32, device=device)

    def has(self, *names: str) -> bool:
        return all(name in self.col for name in names)

    def apply(self, x_std: torch.Tensor, rows: torch.Tensor, params: dict[str, torch.Tensor], epsilon: float) -> torch.Tensor:
        raw = x_std[rows] * self.scale + self.mean
        cols = list(raw.unbind(dim=1))  # built out-of-place so autograd can trace every edit
        c = self.col
        if self.has("IAT"):
            cols[c["IAT"]] = cols[c["IAT"]].clamp_min(0) * torch.exp(params["log_f"])
        if self.has("Rate"):
            cols[c["Rate"]] = cols[c["Rate"]].clamp_min(0) / torch.exp(params["log_f"])
        for name in SIZES:
            if self.has(name):
                cols[c[name]] = cols[c[name]].clamp_min(0) * params["g"]
        if self.has(TTL):
            cols[c[TTL]] = (cols[c[TTL]] * (1 + epsilon * params["u_ttl"])).clamp(0, TTL_MAX)
        if self.has(HEADER):
            cols[c[HEADER]] = (cols[c[HEADER]] * (1 + epsilon * params["v_hdr"])).clamp(0, HEADER_MAX)
        if self.has("Variance", "Std"):
            cols[c["Variance"]] = cols[c["Std"]] ** 2
        if self.has("Tot size", "AVG"):
            cols[c["Tot size"]] = cols[c["AVG"]]
        if self.has("Tot sum", "AVG", "Number"):
            cols[c["Tot sum"]] = cols[c["AVG"]] * cols[c["Number"]]
        edited_rows = (torch.stack(cols, dim=1) - self.mean) / self.scale
        return x_std.index_copy(0, rows, edited_rows)


def _bounds(epsilon: float) -> dict[str, tuple[float, float]]:
    return {"log_f": (-math.log1p(epsilon), math.log1p(epsilon)), "g": (1.0, 1.0 + epsilon),
            "u_ttl": (-1.0, 1.0), "v_hdr": (0.0, 1.0)}


def pgd_feature_attack(model, x_std: torch.Tensor, edge_index: torch.Tensor, attack_rows: np.ndarray,
                       preprocessor: dict, epsilon: float, steps: int = 50,
                       progress=None) -> tuple[torch.Tensor, dict[str, float]]:
    """Projected gradient ascent on the attack flows' benign margin; returns edited standardized features.

    Starts from "no edit" and takes signed-gradient steps of 2.5 * (box width) / steps, projecting
    each parameter back into its box (Madry et al.'s step rule). The graph is held fixed during the
    optimisation; rebuilding kNN from the result is left to the caller.
    """
    device = x_std.device
    rows = torch.as_tensor(attack_rows, dtype=torch.long, device=device)
    if rows.numel() == 0 or epsilon <= 0:
        return x_std.clone(), {"pgd_final_benign_margin": float("nan")}
    editor = FlowEditor(preprocessor, device)
    bounds = _bounds(epsilon)
    params = {name: torch.full((rows.numel(),), 1.0 if name == "g" else 0.0, device=device, requires_grad=True)
              for name in bounds}
    target = torch.zeros(rows.numel(), dtype=torch.long, device=device)  # benign
    edges = edge_index.to(device)
    model.eval()
    for iteration in range(steps):
        x_adv = editor.apply(x_std, rows, params, epsilon)
        loss = F.cross_entropy(model(x_adv, edges)[rows], target)
        # allow_unused: a parameter has no effect when its columns were dropped as constant.
        grads = torch.autograd.grad(loss, list(params.values()), allow_unused=True)
        with torch.no_grad():
            for (name, value), grad in zip(params.items(), grads):
                if grad is None:
                    continue
                low, high = bounds[name]
                value -= 2.5 * (high - low) / steps * grad.sign()  # descend CE towards "benign"
                value.clamp_(low, high)
        if progress is not None:
            with torch.no_grad():
                progress(iteration + 1, editor.apply(x_std, rows, params, epsilon).detach())
    with torch.no_grad():
        x_adv = editor.apply(x_std, rows, params, epsilon)
        logits = model(x_adv, edges)[rows]
        margin = (logits[:, 0] - logits[:, 1]).mean().item()
    return x_adv.detach(), {"pgd_final_benign_margin": margin,
                            "mean_l2_shift_std": float((x_adv[rows] - x_std[rows]).norm(dim=1).mean())}


def pgd_linf(model, x_std: torch.Tensor, edge_index: torch.Tensor, rows, epsilon: float, steps: int = 20,
             target: int = 0) -> torch.Tensor:
    """Relaxed (worst-case) attacker: L-infinity PGD on *all* scaled features of `rows`, no validity rules.

    Used as a stress test and for feature adversarial training; it ignores the flow-validity
    constraints, so it is stronger than any attacker who must keep the attack type intact.
    """
    device = x_std.device
    rows = torch.as_tensor(rows, dtype=torch.long, device=device)
    if rows.numel() == 0 or epsilon <= 0:
        return x_std.detach().clone()
    edges = edge_index.to(device)
    labels = torch.full((rows.numel(),), target, dtype=torch.long, device=device)
    base = x_std.detach()
    delta = torch.zeros_like(base[rows], requires_grad=True)
    step = 2.5 * epsilon / steps
    for _ in range(steps):
        logits = model(base.index_copy(0, rows, base[rows] + delta), edges)[rows]
        grad, = torch.autograd.grad(F.cross_entropy(logits, labels), delta)
        with torch.no_grad():
            delta -= step * grad.sign()
            delta.clamp_(-epsilon, epsilon)
    return base.index_copy(0, rows, base[rows] + delta.detach())
