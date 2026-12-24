from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


LABEL_CANDIDATES = ("label", "attack_type", "attack type", "class", "category")
ID_COLUMNS = {"id", "row_id", "flow_id", "flow id", "unnamed: 0"}


def find_label_column(columns: Iterable[str], requested: str | None = None) -> str:
    actual = list(columns)
    lookup = {name.strip().lower(): name for name in actual}
    if requested:
        if requested in actual:
            return requested
        match = lookup.get(requested.strip().lower())
        if match:
            return match
        raise ValueError(f"Label column {requested!r} not found. Columns: {actual}")
    for candidate in LABEL_CANDIDATES:
        if candidate in lookup:
            return lookup[candidate]
    raise ValueError(f"Could not infer label column. Pass --label-column. Columns: {actual}")


def _reservoir_sample_csv(
    paths: list[Path],
    label_column: str,
    max_per_class: int,
    chunk_size: int,
    seed: int,
    benign_tokens: tuple[str, ...],
    dedup_exclude: tuple[str, ...] | None = None,
    stats: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Bound memory using a vectorized reservoir sample per binary class over one or more CSVs.

    With `dedup_exclude` set, rows whose values (ignoring those columns) already appeared
    earlier in the stream are dropped before sampling, so identical flows cannot end up in
    both the training and the test split.
    """
    rng = np.random.default_rng(seed)
    reservoirs: dict[int, pd.DataFrame] = {}
    seen: dict[int, int] = defaultdict(int)
    seen_rows: set[int] = set()
    tokens = tuple(token.casefold() for token in benign_tokens)
    # utf-8-sig strips a byte-order mark (UNSW-NB15 files start with one, which would rename "id").
    chunks = (chunk for path in paths
              for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False, encoding="utf-8-sig"))
    for chunk in chunks:
        if label_column not in chunk.columns:
            raise ValueError(f"Label column {label_column!r} not found in CSV")
        if dedup_exclude is not None:
            columns = [c for c in chunk.columns if c != label_column and c.strip().lower() not in dedup_exclude]
            keys = pd.util.hash_pandas_object(chunk[columns], index=False).to_numpy()
            fresh = ~pd.Series(keys).duplicated().to_numpy() & ~np.isin(keys, list(seen_rows))
            seen_rows.update(keys[fresh].tolist())
            if stats is not None:
                stats["rows_read"] = stats.get("rows_read", 0) + len(chunk)
                stats["duplicates_dropped"] = stats.get("duplicates_dropped", 0) + int((~fresh).sum())
            chunk = chunk.loc[fresh]
        raw = chunk[label_column].astype(str).str.strip()
        binary = raw.map(lambda value: int(not any(token in value.casefold() for token in tokens)))
        for class_id in (0, 1):
            batch = chunk.loc[binary == class_id]
            if batch.empty:
                continue
            old_seen = seen[class_id]
            total_seen = old_seen + len(batch)
            keep = min(max_per_class, total_seen)
            if old_seen == 0:
                chosen = batch.sample(n=keep, random_state=int(rng.integers(0, 2**32 - 1)))
            else:
                from_batch = int(rng.hypergeometric(len(batch), old_seen, keep))
                from_old = keep - from_batch
                old = reservoirs[class_id].sample(
                    n=from_old, random_state=int(rng.integers(0, 2**32 - 1))
                ) if from_old else batch.iloc[:0]
                new = batch.sample(
                    n=from_batch, random_state=int(rng.integers(0, 2**32 - 1))
                ) if from_batch else batch.iloc[:0]
                chosen = pd.concat([old, new], ignore_index=True)
            reservoirs[class_id] = chosen.reset_index(drop=True)
            seen[class_id] = total_seen
    if not reservoirs:
        raise ValueError("CSV contains no data rows")
    if len(reservoirs) < 2:
        raise ValueError("The CSV sample must contain both benign and attack rows")
    return pd.concat(list(reservoirs.values()), ignore_index=True)


def load_binary_sample(
    csv_path: str | Path | list[str | Path],
    label_column: str | None = None,
    max_per_class: int = 1000,
    chunk_size: int = 50000,
    seed: int = 7,
    benign_tokens: tuple[str, ...] = ("benign", "normal"),
    return_raw_labels: bool = False,
    drop_columns: tuple[str, ...] = (),
    dedup: bool = False,
):
    """Read a bounded sample, keep raw numeric flow fields, and encode benign=0/attack=1.

    Column filtering, imputation and scaling are deliberately left to
    `FeaturePreprocessor` so they are fitted on the training partition only.
    Returns (x, y, metadata), plus the original label strings if `return_raw_labels`.
    Several CSVs with the same columns (e.g. UNSW-NB15 train + test files) are sampled
    as one stream. `drop_columns` removes fields that must not be features, such as a
    second label column (UNSW-NB15 `label` next to `attack_cat`).
    """
    paths = [Path(p) for p in (csv_path if isinstance(csv_path, (list, tuple)) else [csv_path])]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
    header = pd.read_csv(paths[0], nrows=0, encoding="utf-8-sig").columns.tolist()
    label_name = find_label_column(header, label_column)
    for path in paths[1:]:
        if pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns.tolist() != header:
            raise ValueError(f"{path} has different columns from {paths[0]}")
    drop = {c.strip().lower() for c in drop_columns}
    dedup_stats: dict[str, int] = {}
    sample = _reservoir_sample_csv(
        paths, label_name, max_per_class, chunk_size, seed, benign_tokens,
        dedup_exclude=tuple(drop) if dedup else None, stats=dedup_stats,
    )
    raw_labels = sample[label_name].astype(str).str.strip()
    tokens = tuple(token.casefold() for token in benign_tokens)
    y = raw_labels.map(lambda value: int(not any(token in value.casefold() for token in tokens))).to_numpy(dtype=np.int64)
    features = sample.drop(columns=[label_name, *[c for c in sample.columns if c.strip().lower() in drop]])
    numeric = features.select_dtypes(include=[np.number]).copy()
    numeric = numeric.drop(columns=[c for c in numeric.columns if c.strip().lower() in ID_COLUMNS], errors="ignore")
    if numeric.shape[1] == 0:
        raise ValueError("No numeric feature columns found after excluding the label")
    # Missing values stay NaN here; filtering and imputation are fitted on train only.
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    metadata = {
        "source_csv": [str(p) for p in paths] if len(paths) > 1 else str(paths[0]),
        "dropped_columns": [c for c in sample.columns if c.strip().lower() in drop],
        "label_column": label_name,
        "raw_feature_columns": list(numeric.columns),
        "raw_label_counts": raw_labels.value_counts().to_dict(),
        "binary_label_counts": {str(int(k)): int(v) for k, v in pd.Series(y).value_counts().items()},
        "n_rows": int(len(numeric)),
        "n_raw_features": int(numeric.shape[1]),
        "missing_cells_in_sample": int(numeric.isna().sum().sum()),
        "dedup": {"enabled": True, **dedup_stats} if dedup else {"enabled": False},
        "label_rule": f"benign if label contains any of {tokens}; all others attack",
    }
    x = numeric.to_numpy(dtype=np.float64)
    if return_raw_labels:
        return x, y, metadata, raw_labels.to_numpy(dtype=str)
    return x, y, metadata


class FeaturePreprocessor:
    """Train-only feature pipeline: drop empty/constant columns, median-impute, then scale.

    scaler="standard" (z-score) or "minmax" ([0, 1] on the training range, as in XG-RAID).
    """

    def __init__(self, scaler: str = "standard") -> None:
        if scaler not in ("standard", "minmax"):
            raise ValueError("scaler must be 'standard' or 'minmax'")
        self.kind = scaler
        self.keep: np.ndarray | None = None
        self.columns: list[str] = []
        self.medians: np.ndarray | None = None
        self.scaler: StandardScaler | MinMaxScaler | None = None

    def fit(self, x_train: np.ndarray, columns: list[str]) -> "FeaturePreprocessor":
        x_train = np.asarray(x_train, dtype=np.float64)
        varying = np.array(
            [np.unique(col[~np.isnan(col)]).size > 1 for col in x_train.T], dtype=bool
        )
        keep = np.flatnonzero(varying)
        if keep.size == 0:
            raise ValueError("No usable varying numeric features in the training split")
        self.keep = keep
        self.columns = [columns[i] for i in keep]
        self.medians = np.nanmedian(x_train[:, keep], axis=0)
        self.scaler = (StandardScaler() if self.kind == "standard" else MinMaxScaler()).fit(self._impute(x_train))
        return self

    def _impute(self, x: np.ndarray) -> np.ndarray:
        if self.keep is None or self.medians is None:
            raise RuntimeError("FeaturePreprocessor is not fitted")
        selected = np.asarray(x, dtype=np.float64)[:, self.keep].copy()
        rows, cols = np.nonzero(np.isnan(selected))
        selected[rows, cols] = self.medians[cols]
        return selected

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self.scaler.transform(self._impute(x)).astype(np.float32)

    def state_dict(self) -> dict[str, object]:
        # Stored as an affine map x_scaled = (raw - scaler_mean) / scaler_scale for both kinds.
        if self.kind == "standard":
            shift, scale = self.scaler.mean_, self.scaler.scale_
        else:
            shift, scale = self.scaler.data_min_, np.where(self.scaler.data_range_ == 0, 1.0, self.scaler.data_range_)
        return {
            "scaler": self.kind,
            "kept_columns": self.columns,
            "medians": self.medians.tolist(),
            "scaler_mean": shift.tolist(),
            "scaler_scale": scale.tolist(),
        }
