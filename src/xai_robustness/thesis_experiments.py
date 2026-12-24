"""Prepare exactly the saved thesis data split for explicitly scoped extra experiments."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .thesis_runtime import Lab, ThesisBundle, sha256


def array_hash(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def fixed_lab(path: Path, data_path: Path | None = None):
    """Recreate data once with its original seed; callers may then vary training seeds."""
    bundle = ThesisBundle(path)
    args = argparse.Namespace(**copy.deepcopy(bundle.meta["args"]))
    args.seeds = [bundle.meta["seed"]]
    args.cpu = True
    if data_path is not None:
        if len(args.csv) != 1:
            raise ValueError("Data override supports one CSV only")
        expected = next(iter(bundle.meta["dataset_files"].values()))
        if sha256(data_path) != expected:
            raise ValueError("Dataset override differs from original bundle source")
        args.csv = [str(data_path.resolve())]
    else:
        for filename, expected in bundle.meta["dataset_files"].items():
            if sha256(Path(filename)) != expected:
                raise ValueError(f"Source dataset changed: {filename}")
    lab = Lab(args, torch.device("cpu"))
    x, y = lab.data["test"]
    if (not np.array_equal(x.numpy(), bundle.reference["x"])
            or not np.array_equal(y, bundle.reference["y"])
            or not np.array_equal(lab.raw_test, bundle.reference["family"])
            or lab.preprocessor != bundle.preprocessor):
        raise ValueError("Recreated split/preprocessing does not match saved demo")
    for space in ("all", "inv"):
        if not np.array_equal(lab.edges("test", space).numpy(), bundle.reference["edges_"+space]):
            raise ValueError("Recreated graph differs from saved graph")
    identity = {name: {"x": array_hash(v[0].numpy()), "y": array_hash(v[1]),
                       "edges_all": array_hash(lab.edges(name,"all").numpy()),
                       "edges_inv": array_hash(lab.edges(name,"inv").numpy())}
                for name,v in lab.data.items()}
    identity["preprocessor"] = hashlib.sha256(json.dumps(lab.preprocessor,sort_keys=True).encode()).hexdigest()
    return bundle, lab, identity
