"""One pass over all CICIoT2023 merged CSVs: dataset statistics + a deduplicated, class-balanced pool.

Each row gets a pseudo-random key derived from its content hash and the seed; keeping the k
smallest keys per binary class among distinct rows is a uniform sample of the *unique* rows
(duplicates share a key, so they never get extra chances). Experiments then sample from the pool
instead of re-reading ~9 GB per run.

Usage:
  python scripts/build_ciciot_pool.py --input-dir data/raw/MERGED_CSV/MERGED_CSV \
      --output data/processed/ciciot2023_pool_50k.csv --per-class 50000 --seed 0
Writes the pool CSV and <output>.json (row counts, duplicates, label distribution, sha256).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

LABEL = "Label"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-class", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=200000)
    args = parser.parse_args()
    files = sorted(Path(args.input_dir).glob("Merged*.csv"))
    if not files:
        raise SystemExit("no Merged*.csv files found")
    header = pd.read_csv(files[0], nrows=0, encoding="utf-8-sig").columns.tolist()
    features = [c for c in header if c != LABEL]
    salt = np.uint64(np.random.default_rng(args.seed).integers(1, 2**63 - 1))
    pools = {0: pd.DataFrame(), 1: pd.DataFrame()}
    raw_counts: Counter = Counter()
    hashes, label_codes, label_index = [], [], {}
    started = time.time()
    for n, path in enumerate(files, 1):
        if pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns.tolist() != header:
            raise SystemExit(f"{path} has different columns")
        for chunk in pd.read_csv(path, chunksize=args.chunk_size, low_memory=False, encoding="utf-8-sig"):
            labels = chunk[LABEL].astype(str).str.strip()
            raw_counts.update(labels.value_counts().to_dict())
            h = pd.util.hash_pandas_object(chunk[features], index=False).to_numpy(dtype=np.uint64)
            hashes.append(h)
            label_codes.append(labels.map(lambda v: label_index.setdefault(v, len(label_index))).to_numpy(np.int16))
            binary = (~labels.str.casefold().str.contains("benign")).astype(int).to_numpy()
            key = pd.util.hash_array(h ^ salt)  # content-derived pseudo-random key
            chunk = chunk.assign(_hash=h, _key=key)
            for cls in (0, 1):
                part = chunk[binary == cls]
                if part.empty:
                    continue
                merged = pd.concat([pools[cls], part]).drop_duplicates("_hash")
                pools[cls] = merged.nsmallest(args.per_class, "_key")
        print(f"[{n}/{len(files)}] {path.name} done, {time.time() - started:.0f}s", flush=True)

    all_hashes = np.concatenate(hashes)
    all_labels = np.concatenate(label_codes)
    names = {v: k for k, v in label_index.items()}
    unique_hashes, first = np.unique(all_hashes, return_index=True)
    unique_label_counts = Counter(names[c] for c in all_labels[first])
    frame = pd.DataFrame({"h": all_hashes, "label": all_labels})
    conflicting = int((frame.groupby("h")["label"].nunique() > 1).sum())

    pool = pd.concat([pools[0], pools[1]]).sort_values("_key")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pool.drop(columns=["_hash", "_key"]).to_csv(out, index=False)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    summary = {
        "input_files": len(files), "input_dir": args.input_dir,
        "rows_total": int(all_hashes.size), "rows_unique_features": int(unique_hashes.size),
        "duplicate_rows": int(all_hashes.size - unique_hashes.size),
        "feature_vectors_with_conflicting_labels": conflicting,
        "label_counts_all_rows": dict(raw_counts.most_common()),
        "label_counts_unique_rows": dict(unique_label_counts.most_common()),
        "pool_per_class_requested": args.per_class, "seed": args.seed,
        "pool_binary_counts": {"benign": int(len(pools[0])), "attack": int(len(pools[1]))},
        "pool_label_counts": pool[LABEL].astype(str).str.strip().value_counts().to_dict(),
        "pool_file": str(out), "pool_sha256": digest, "seconds": round(time.time() - started, 1),
    }
    Path(str(out) + ".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("label_counts")}, indent=2))


if __name__ == "__main__":
    main()
