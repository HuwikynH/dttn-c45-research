#!/usr/bin/env python3
"""Prepare reusable thesis checkpoints and evaluate offline robustness without retraining."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    parsers = {name: sub.add_parser(name) for name in ("prepare", "evaluate", "run")}
    for sp in parsers.values():
        sp.add_argument("--out", required=True, type=Path, help="new output directory; existing directories are rejected")
        sp.add_argument("--models", nargs="+", help="presets: gat dgsa ia gat-at dgsa-at ia-at")
        sp.add_argument("--threads", type=int, default=2)
        sp.add_argument("--cpu", action="store_true", help="CPU is the default and currently the supported runtime")
        sp.add_argument("--debug", action="store_true", help="print full traceback on error")
    for name in ("prepare", "run"):
        sp = parsers[name]
        sp.add_argument("--config", type=Path, default=ROOT / "configs/thesis_demo.yaml")
        sp.add_argument("--seed", type=int, default=6)
        sp.add_argument("--max-per-class", type=int)
        sp.add_argument("--epochs", type=int)
        sp.add_argument("--feature-set", choices=["ciciot_cons", "unsw_cons"], default="ciciot_cons")
    for name in ("evaluate", "run"):
        sp = parsers[name]
        if name == "evaluate":
            sp.add_argument("--bundle", type=Path, required=True)
        sp.add_argument("--scenarios", nargs="+", default=["clean", "edge_cross", "valid_pgd", "linf_m"])
        sp.add_argument("--defenses", nargs="+", default=["none", "q99"])
        sp.add_argument("--epsilon", type=float, default=1.0, help="valid feature-editor radius")
        sp.add_argument("--linf-epsilon", type=float, default=0.25, help="scaled-feature L-inf radius for M columns")
        sp.add_argument("--steps", type=int, default=50)
        sp.add_argument("--edge-budget", type=float, default=0.05)
        sp.add_argument("--attack-seed", type=int, default=11)
        sp.add_argument("--threshold", type=float, default=0.5)
        sp.add_argument("--csv", type=Path, help="optional external batch; omit to use saved held-out batch")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.threads < 1:
            raise ValueError("--threads must be positive")
        import torch
        from xai_robustness.thesis_runtime import evaluate_bundle, prepare_bundle
        torch.set_num_threads(args.threads)
        if args.command in ("prepare", "run"):
            prepare_bundle(args.config, args.out if args.command == "prepare" else args.out / "bundle",
                           models=args.models or ["gat", "dgsa", "ia"], seed=args.seed,
                           max_per_class=args.max_per_class, epochs=args.epochs, feature_set=args.feature_set)
        if args.command in ("evaluate", "run"):
            evaluate_bundle(args.bundle if args.command == "evaluate" else args.out / "bundle",
                            args.out if args.command == "evaluate" else args.out / "evaluation",
                            models=args.models, scenarios=args.scenarios, defenses=args.defenses,
                            epsilon=args.epsilon, linf_epsilon=args.linf_epsilon, steps=args.steps,
                            edge_budget=args.edge_budget, attack_seed=args.attack_seed,
                            threshold=args.threshold, csv=args.csv)
        print(f"Complete: {args.out.resolve()}")
        return 0
    except (ValueError, FileNotFoundError, KeyError) as exc:
        if args.debug:
            raise
        print(f"Input error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        if args.debug:
            raise
        print(f"Run failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
