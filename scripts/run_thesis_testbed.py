#!/usr/bin/env python3
"""One CPU command: evaluate a saved bundle, independently verify, then export a report."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(args) -> int:
    if args.out.exists():
        raise ValueError(f"Output exists: {args.out}; select a new directory")
    if not (args.bundle / "bundle.json").is_file():
        raise ValueError(f"Missing bundle.json: {args.bundle}")
    if args.threads < 1 or args.steps < 1:
        raise ValueError("threads and steps must be positive")
    args.out.mkdir(parents=True)
    (args.out / "logs").mkdir()
    state = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
             "purpose": "thesis_offline_robustness_testbed", "stages": []}
    status = args.out / "testbed.json"

    def save():
        status.write_text(json.dumps(state, indent=2) + "\n")

    evaluate = [sys.executable, str(ROOT / "scripts/run_thesis_demo.py"), "evaluate",
                "--bundle", str(args.bundle.resolve()), "--out", str((args.out / "evaluation").resolve()),
                "--models", *args.models, "--scenarios", *args.scenarios, "--defenses", *args.defenses,
                "--threads", str(args.threads), "--steps", str(args.steps), "--cpu"]
    verify = [sys.executable, str(ROOT / "scripts/verify_thesis_demo.py"),
              "--bundle", str(args.bundle.resolve()), "--run", str((args.out / "evaluation").resolve())]
    summarize = [sys.executable, str(ROOT / "scripts/summarize_thesis_demo.py"),
                 "--run", str((args.out / "evaluation").resolve()), "--out", str((args.out / "report").resolve())]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(args.threads),
               MKL_NUM_THREADS=str(args.threads), PYTHONUNBUFFERED="1")
    commands=[("evaluate",evaluate),("verify",verify),("summarize",summarize)]
    if getattr(args,"edge_bundle",None):
        commands += [
            ("edge_relations",[sys.executable,str(ROOT/"scripts/run_thesis_edge_relations.py"),"evaluate",
                               "--bundle",str(args.edge_bundle.resolve()),"--out",str((args.out/"edge_relations").resolve())]),
            ("verify_edge_relations",[sys.executable,str(ROOT/"scripts/verify_thesis_edge_relations.py"),
                                     "--bundle",str(args.edge_bundle.resolve()),"--run",str((args.out/"edge_relations").resolve()),
                                     "--reference-bundle",str(args.bundle.resolve())]),
        ]
    save()
    try:
        for stage, command in commands:
            item = {"stage": stage, "status": "running", "command": command}
            state["stages"].append(item)
            save()
            print(f"[{stage}] running; log: {args.out / 'logs' / (stage + '.log')}", flush=True)
            with (args.out / "logs" / (stage + ".log")).open("w") as stream:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            item.update(status="passed" if result.returncode == 0 else "failed", returncode=result.returncode)
            if result.returncode:
                raise RuntimeError(f"{stage} failed; inspect logs/{stage}.log")
            save()
        state["status"] = "complete"
        print(f"Complete: {args.out.resolve()}; report/report.md", flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        state.update(status="failed", error=str(exc))
        for stage in state["stages"]:
            if stage["status"] == "running":
                stage["status"] = "failed"
        print(f"Testbed failed: {exc}", file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1
    finally:
        state["finished_at"] = datetime.now(timezone.utc).isoformat()
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--edge-bundle",type=Path,help="optional supplementary relation-aware checkpoints, evaluated without retraining")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--models", nargs="+", default=["gat", "dgsa", "ia"])
    parser.add_argument("--scenarios", nargs="+", default=["clean", "edge_cross", "edge_delete", "valid_pgd", "linf_m", "explain_m"])
    parser.add_argument("--defenses", nargs="+", default=["none", "q99"])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    try:
        return run(args)
    except (ValueError, OSError) as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
