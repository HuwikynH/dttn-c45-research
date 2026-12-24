"""Independent check of a paper run folder against its summary table.

Re-reads the raw per-seed files with plain Python (no reuse of paper_table.py), recomputes the
headline numbers, and checks run hygiene. Exit code 1 if any check fails.

Usage:
  python scripts/verify_paper_run.py artifacts/<run> [--main dgsa-gat-0.5]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

import yaml


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else float("nan")


def _table_value(table: str, section: str, model: str, column: str) -> float | None:
    """Mean part of 'mean ± std' for (section, model, column) in paper_tables.md."""
    lines = table.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == section)
    except StopIteration:
        return None
    header = None
    for line in lines[start + 1:]:
        if line.startswith("## "):
            break
        if line.startswith("| model"):
            header = [c.strip() for c in line.strip("|").split("|")]
        elif header and line.startswith(f"| {model} |"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            match = re.match(r"(-?[0-9.]+)", cells[header.index(column)])
            return float(match.group(1)) if match else None
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--main", default="dgsa-gat-0.5")
    args = parser.parse_args()
    root = Path(args.root)
    config = yaml.safe_load((root / "config.yaml").read_text())
    expected_seeds = sorted(config["training"]["seeds"])
    table = (root / "paper_tables.md").read_text(encoding="utf-8")
    failures, notes = [], []

    for log in sorted(root.glob("*.log")):
        if "Traceback" in log.read_text(errors="replace"):
            failures.append(f"traceback in {log.name}")

    commits = set()
    for model_dir in sorted(p for p in root.iterdir() if (p / "baseline").is_dir()):
        model = model_dir.name
        env = json.loads((model_dir / "baseline" / "run_environment.json").read_text())
        commits.add(env["git_commit"])
        if env["git_dirty"]:
            failures.append(f"{model}: baseline ran with uncommitted changes")
        seeds, f1 = [], []
        for metrics_file in sorted((model_dir / "baseline").glob("*/metrics.json")):
            metrics = json.loads(metrics_file.read_text())
            seeds.append(metrics["run"]["seed"])
            f1.append(metrics["metrics"]["macro_f1"])
        if sorted(seeds) != expected_seeds:
            failures.append(f"{model}: seeds {sorted(seeds)} != config {expected_seeds}")
        reported = _table_value(table, "## Clean test performance", model, "macro_f1")
        if reported is None or abs(reported - _mean(f1)) > 1e-4:
            failures.append(f"{model}: clean macro-F1 recomputed {_mean(f1):.4f} vs table {reported}")
        notes.append(f"{model}: clean macro-F1 {_mean(f1):.4f} over seeds {sorted(seeds)}")

        records = json.loads((model_dir / "attacks" / "attack_metrics.json").read_text())
        nan_js = sum(1 for r in records for k, v in r.items()
                     if "js" in k and isinstance(v, float) and math.isnan(v))
        if nan_js:
            failures.append(f"{model}: {nan_js} NaN attention values")
        expected = len(expected_seeds) * len(config["attack"]["seeds"]) * len(config["attack"]["modes"]) * len(config["attack"]["budgets"])
        if len(records) != expected:
            failures.append(f"{model}: {len(records)} attack records, expected {expected}")
        for mode in config["attack"]["modes"]:
            # Mean over model seeds of the mean over attack seeds, as in the paper tables.
            per_seed: dict[int, list[dict]] = {}
            for r in records:
                if r["mode"] == mode and math.isclose(r["budget_fraction"], 0.05):
                    per_seed.setdefault(r["model_seed"], []).append(r)
            acc = _mean([_mean([r["attacked_accuracy"] for r in rows]) for rows in per_seed.values()])
            err = _mean([_mean([(r["n_evaded"] + r["n_benign_to_attack"]) /
                                (r["n_detected_clean"] + r["n_benign_correct_clean"]) for r in rows])
                         for rows in per_seed.values()])
            section = f"## Attack: {mode}, budget 0.05"
            for column, value in (("attacked_accuracy", acc), ("induced_error_rate", err)):
                reported = _table_value(table, section, model, column)
                if reported is None or abs(reported - value) > 1e-4:
                    failures.append(f"{model} {mode} 5% {column}: recomputed {value:.4f} vs table {reported}")
            notes.append(f"{model}: {mode} 5% attacked accuracy {acc:.4f}, induced error {err:.4f}")

    if len(commits) != 1:
        failures.append(f"runs used several commits: {sorted(commits)}")
    print("\n".join(notes))
    print(f"code commit: {', '.join(sorted(c[:7] for c in commits))}")
    if failures:
        print("FAILED:\n- " + "\n- ".join(failures))
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
