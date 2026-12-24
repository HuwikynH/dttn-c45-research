"""Dataset (Table 1) and hyper-parameter (Table 2) tables for the paper, from saved statistics and configs.

Usage:
  python scripts/make_setup_tables.py [--out artifacts/paper_figures]
Writes setup_tables.tex (two table floats, captions left to the authors) and setup_tables.md.
Numbers come from docs/results/all_ciciot_20261015_1426/ciciot2023_pool_stats.json, the run configs,
and the UNSW-NB15 duplicate check logged in docs/PROJECT_MEMORY.md (section 10e).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

POOL = "docs/results/all_ciciot_20261015_1426/ciciot2023_pool_stats.json"
CONFIGS = {"CICIoT2023": "docs/results/all_ciciot_20261015_1426/config.yaml",
           "UNSW-NB15": "docs/results/v2_unsw_20261015_1433/config.yaml"}
# Read-only checks of the official UNSW-NB15 files (PROJECT_MEMORY.md, sections 3 and 10e).
UNSW = {"train_rows": 175341, "train_normal": 56000, "test_rows": 82332, "test_normal": 37000,
        "dup_train": 42.6, "dup_test": 34.6, "test_in_train": 10.5, "categories": 10}


def fmt(n: int) -> str:
    return f"{n:,}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="artifacts/paper_figures")
    out = Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    pool = json.loads(Path(POOL).read_text())
    benign_all = pool["label_counts_all_rows"]["BENIGN"]
    cfg = {k: yaml.safe_load(Path(v).read_text()) for k, v in CONFIGS.items()}

    t1 = [  # (row label, CICIoT2023, UNSW-NB15)
        ("Source files", "63 merged CSVs", "official training + testing CSVs"),
        ("Records (benign / attack)", f"{fmt(pool['rows_total'])} ({fmt(benign_all)} / {fmt(pool['rows_total'] - benign_all)})",
         f"{fmt(UNSW['train_rows'] + UNSW['test_rows'])} ({fmt(UNSW['train_normal'] + UNSW['test_normal'])} / "
         f"{fmt(UNSW['train_rows'] + UNSW['test_rows'] - UNSW['train_normal'] - UNSW['test_normal'])})"),
        ("Distinct feature vectors", f"{fmt(pool['rows_unique_features'])} ({100 * pool['duplicate_rows'] / pool['rows_total']:.1f}% duplicates)",
         f"duplicates: {UNSW['dup_train']}% (train), {UNSW['dup_test']}% (test); {UNSW['test_in_train']}% of test vectors also in train"),
        ("Labels", f"{len(pool['label_counts_all_rows'])} (benign + 33 attacks)", f"{UNSW['categories']} (Normal + 9 attack categories)"),
        ("Numeric features used", "39", "39 (id, label dropped; proto/service/state not used)"),
        ("Sampling per seed", "5,000 per class from a 100,000-row deduplicated pool",
         "4,250 per class from training file, 750 per class from testing file"),
        ("Train / validation / test per seed", "7,000 / 1,500 / 1,500 (random, stratified)",
         "7,000 / 1,500 (from training file) / 1,500 (testing file)"),
        ("Seeds", ", ".join(map(str, cfg["CICIoT2023"]["training"]["seeds"])), ", ".join(map(str, cfg["UNSW-NB15"]["training"]["seeds"]))),
    ]
    c = cfg["CICIoT2023"]
    t2 = [
        ("Graph", f"each flow linked to its {c['graph']['neighbors'] + 1} nearest neighbours (config neighbors = {c['graph']['neighbors']}; "
                  f"sklearn excludes the query point), {c['graph']['metric']} distance on min-max scaled features (fit on train); "
                  "symmetrised; built per split"),
        ("Width", f"128 for MLP and GraphSAGE; GAT variants {c['model']['hidden_channels']} x {c['model']['heads']} heads"),
        ("Training", f"Adam, lr {c['training']['learning_rate']}, weight decay {c['training']['weight_decay']}, dropout {c['model']['dropout']}, "
                     f"full batch, max {c['training']['epochs']} epochs, early stopping patience {c['training']['patience']} on validation loss"),
        ("DGSA-GAT", "gamma = 1, beta_min = 0.5 (fixed a priori); tau = median training-edge length"),
        ("Attacks", f"edge injection on the test graph: add, cross, cross_near; budgets {', '.join(f'{100 * b:g}%' for b in c['attack']['budgets'])} "
                    f"of edges; attack seeds {', '.join(map(str, c['attack']['seeds']))}"),
    ]

    md = ["# Table 1 (datasets)", "", "| | CICIoT2023 | UNSW-NB15 |", "|---|---|---|"]
    md += [f"| {a} | {b} | {c_} |" for a, b, c_ in t1]
    md += ["", "# Table 2 (setup)", "", "| | Value |", "|---|---|"] + [f"| {a} | {b} |" for a, b in t2]
    (out / "setup_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    def tex(text: str) -> str:
        text = text.replace("%", r"\%").replace("_", r"\_").replace(" x ", r" $\times$ ")
        return text.replace("gamma", r"$\gamma$").replace("beta\\_min", r"$\beta_{\min}$").replace("tau", r"$\tau$")

    lines = [r"% Requires in the preamble: \usepackage{booktabs} \usepackage{graphicx}",
             r"\begin{table}[t]", r"\centering", r"\caption{TODO: caption written by the authors.}",
             r"\label{tab:datasets}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lll}", r"\toprule",
             r" & CICIoT2023 & UNSW-NB15 \\", r"\midrule"]
    lines += [f"{tex(a)} & {tex(b)} & {tex(c_)} \\\\" for a, b, c_ in t1]
    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}", "",
              r"\begin{table}[t]", r"\centering", r"\caption{TODO: caption written by the authors.}",
              r"\label{tab:setup}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{ll}", r"\toprule"]
    lines += [f"{tex(a)} & {tex(b)} \\\\" for a, b in t2]
    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"]
    (out / "setup_tables.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((out / "setup_tables.md").read_text())


if __name__ == "__main__":
    main()
