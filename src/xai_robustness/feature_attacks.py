"""Random, semantics-preserving perturbations of CICIoT2023 flow features (graph kept fixed).

Edits are applied in raw feature space and mapped back through the train-fitted
scaler. Only fields a sender can plausibly change without changing the attack type
are edited; protocol mix, TCP flags/counts, `Protocol Type` and `Number` (window
size) are kept. Identities verified on Merged01 (100% of rows): Variance = Std^2,
Tot size = AVG, Tot sum = AVG * Number, Min <= AVG <= Max.
"""
from __future__ import annotations

import numpy as np

TIMING = ("IAT", "Rate")                   # pace: IAT * f, Rate / f
SIZES = ("Min", "AVG", "Max", "Std")       # padding: all packet sizes * g, g >= 1
TTL, HEADER = "Time_To_Live", "Header_Length"
TTL_MAX, HEADER_MAX = 255.0, 60.0
EDITABLE = (*TIMING, *SIZES, TTL, HEADER)
DERIVED = ("Variance", "Tot size", "Tot sum")


def perturb_features(
    x_std: np.ndarray,
    preprocessor: dict[str, object],
    node_mask: np.ndarray,
    epsilon: float,
    seed: int,
) -> tuple[np.ndarray, dict[str, object]]:
    """Return standardized features with random valid edits on `node_mask` rows.

    epsilon bounds each edit: pace factor f in [1/(1+eps), 1+eps] (log-uniform),
    size factor g in [1, 1+eps], TTL * (1 + eps*u) with u in [-1, 1], header length
    increased by up to eps * value. Rows outside `node_mask` are returned unchanged.
    """
    if epsilon < 0:
        raise ValueError("epsilon must be >= 0")
    columns = list(preprocessor["kept_columns"])
    col = {name: i for i, name in enumerate(columns)}
    mean = np.asarray(preprocessor["scaler_mean"], dtype=np.float64)
    scale = np.asarray(preprocessor["scaler_scale"], dtype=np.float64)
    rows = np.flatnonzero(node_mask)
    rng = np.random.default_rng(seed)
    out = np.array(x_std, dtype=np.float32, copy=True)
    if rows.size == 0 or epsilon == 0:
        return out, {"n_perturbed_nodes": int(rows.size), "edited_columns": [], "mean_l2_shift_std": 0.0}
    raw = x_std[rows].astype(np.float64) * scale + mean
    n = rows.size

    def has(*names: str) -> bool:
        return all(name in col for name in names)

    edited = []
    log_f = rng.uniform(-np.log1p(epsilon), np.log1p(epsilon), size=n)
    f = np.exp(log_f)
    if has("IAT"):
        raw[:, col["IAT"]] = np.clip(raw[:, col["IAT"]], 0, None) * f
        edited.append("IAT")
    if has("Rate"):
        raw[:, col["Rate"]] = np.clip(raw[:, col["Rate"]], 0, None) / f
        edited.append("Rate")
    g = rng.uniform(1.0, 1.0 + epsilon, size=n)
    for name in SIZES:
        if has(name):
            raw[:, col[name]] = np.clip(raw[:, col[name]], 0, None) * g
            edited.append(name)
    if has(TTL):
        u = rng.uniform(-1.0, 1.0, size=n)
        raw[:, col[TTL]] = np.clip(raw[:, col[TTL]] * (1 + epsilon * u), 0, TTL_MAX)
        edited.append(TTL)
    if has(HEADER):
        u = rng.uniform(0.0, 1.0, size=n)
        raw[:, col[HEADER]] = np.clip(raw[:, col[HEADER]] * (1 + epsilon * u), 0, HEADER_MAX)
        edited.append(HEADER)
    # Recompute derived fields so the edited flow stays internally consistent.
    if has("Variance", "Std"):
        raw[:, col["Variance"]] = raw[:, col["Std"]] ** 2
    if has("Tot size", "AVG"):
        raw[:, col["Tot size"]] = raw[:, col["AVG"]]
    if has("Tot sum", "AVG", "Number"):
        raw[:, col["Tot sum"]] = raw[:, col["AVG"]] * raw[:, col["Number"]]
    new_std = ((raw - mean) / scale).astype(np.float32)
    shift = np.linalg.norm(new_std - out[rows], axis=1)
    out[rows] = new_std
    return out, {
        "n_perturbed_nodes": int(n),
        "edited_columns": edited,
        "mean_l2_shift_std": float(shift.mean()),
    }
