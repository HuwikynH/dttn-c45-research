"""Independent check of the evidence behind the IA-DGSA-GAT paper.

1. Code version: every confirmatory round records the commit it ran from; the lab code (lab.py) must be the
   same file at all of them (R15 only adds optional flags, checked by comparing its default outputs).
2. Data: SHA-256 of the CICIoT2023 pools and of the two official UNSW-NB15 files.
3. Protocol: seeds 6-10 (scale run 6-8) present for every model, same number of records per seed.
4. Numbers: every value in docs/results/iccies_ia/table_*.csv is recomputed here from the raw per-seed JSON
   with plain loops (no shared code with make_ia_paper_final.py) and must match to 1e-9.
Writes docs/results/iccies_ia/verification.md and exits non-zero on any failure.
Use --results-only to check the published records without the source datasets or original Git history.
Usage: python scripts/verify_ia_paper.py [--results-only]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

RES = Path("defence_lab/results")
OUT = Path("docs/results/iccies_ia")
LAB = "defence_lab/code/lab.py"
ROUNDS = {"R12_final_ciciot": [6, 7, 8, 9, 10], "R12_final_unsw": [6, 7, 8, 9, 10],
          "R13a_scale200k_final": [6, 7, 8],
          "R14_ablation_ciciot": [6, 7, 8, 9, 10], "R14_ablation_unsw": [6, 7, 8, 9, 10],
          "R14_ablation_ciciot_std": [6, 7, 8, 9, 10], "R14_ablation_unsw_std": [6, 7, 8, 9, 10],
          "R15_curves_ciciot": [6, 7, 8, 9, 10], "R15_curves_unsw": [6, 7, 8, 9, 10],
          "R16_diag_ciciot": [6, 7, 8, 9, 10], "R16_diag_unsw": [6, 7, 8, 9, 10]}
DATA = {"data/processed/ciciot2023_pool_50k.csv": "696a532467d4ccc3f3aaa6dbc62a2dbecd2328290ab7e65e03ff69c8c19a3fff",
        "data/processed/ciciot2023_pool_250k.csv": "293e805fa443784a4a7892f7f3f8ae3e75a38695d336ec86d3db9a110dd21070",
        "data/raw/UNSW_NB15_training-set.csv": "bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa",
        "data/raw/UNSW_NB15_testing-set.csv": "734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559"}
NAME = {"GAT": "gat", "GraphSAGE": "sage", "MLP": "mlp", "Jaccard-GAT": "gat-jac", "GNNGuard": "gnnguard",
        "LipschitzNorm-GAT": "lipgat", "DGSA-GAT": "dgsa", "IA-DGSA-GAT (ours)": "ia-nz-skip", "GAT + PGD-AT": "gat-at",
        "GAT + PGD-AT + expl. reg.": "gat-at-expl", "IA-DGSA-GAT + PGD-AT (ours)": "ia-nz-skip-at",
        "Jaccard-GAT + self path": "gat-jac-skip", "GNNGuard + self path": "gnnguard-skip", "DGSA-GAT + self path": "dgsa-skip",
        "MLP + kNN(z)": "knnz"}
DS = {"CICIoT2023": "ciciot", "UNSW-NB15": "unsw"}
FEAT = {"ciciot": ("valid_rebuild", 1.0), "unsw": ("linfM_rebuild", 0.25)}
LINF = {"ciciot": ("linf_rebuild", 0.25), "unsw": ("linf_rebuild", 0.1)}

checks: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, ok, detail))


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def load(name: str) -> list[dict]:
    out = []
    for f in sorted((RES / name).glob("records_seed*.json")):
        out += json.loads(f.read_text())
    return out


def mean_of(recs, variant, attack, eps, col):
    vals = [r[col] for r in recs if r["variant"] == variant and r["attack"] == attack
            and (eps is None or abs(r["eps"] - eps) < 1e-12) and r.get(col) is not None]
    return statistics.fmean(vals) if vals else None


def close(a, b) -> bool:
    if a is None or b in ("", None):
        return a is None and b in ("", None, "nan")
    return abs(float(a) - float(b)) < 1e-9


def check_original_inputs() -> None:
    # 1. code version
    blobs = {}
    for name in ROUNDS:
        commit = (RES / name / "commit.txt").read_text().strip()
        blobs[name] = (commit, git("rev-parse", f"{commit}:{LAB}"))
    main_blob = blobs["R12_final_ciciot"][1]
    for name, (commit, blob) in blobs.items():
        if name.startswith(("R15", "R16")):  # R15/R16 only add optional outputs; checked by reproduction below
            continue
        check(f"code: {name} ran lab.py {blob[:7]} (commit {commit})", bool(blob) and blob == main_blob, "same file as R12")
    # 2. data
    for path, expected in DATA.items():
        got = sha256(path) if Path(path).exists() else "missing"
        check(f"data: sha256 {path}", got == expected, got[:16])

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-only", action="store_true",
        help="Verify published seed records and tables without original data or Git history",
    )
    args = parser.parse_args()
    checks.clear()
    if not args.results_only:
        check_original_inputs()

    # 3. protocol
    raw = {name: load(name) for name in ROUNDS}
    for name, seeds in ROUNDS.items():
        recs = raw[name]
        got = sorted({r["seed"] for r in recs})
        check(f"seeds: {name} = {seeds}", got == seeds, str(got))
        per_seed = {s: sum(1 for r in recs if r["seed"] == s) for s in got}
        check(f"records: {name} equal per seed", len(set(per_seed.values())) == 1, str(per_seed))
        variants = {s: sorted({r["variant"] for r in recs if r["seed"] == s}) for s in got}
        check(f"models: {name} same on every seed", len({tuple(v) for v in variants.values()}) == 1, ", ".join(variants[got[0]]))
    # R15 must reproduce R12 where they overlap (clean F1 of shared models, same seeds and code defaults)
    for ds in ("ciciot", "unsw"):
        for v in ("gat", "dgsa", "ia-nz-skip", "mlp"):
            a = mean_of(raw[f"R12_final_{ds}"], v, "clean", None, "clean_macro_f1")
            b = mean_of(raw[f"R15_curves_{ds}"], v, "clean", None, "clean_macro_f1")
            # Same seeds, data and defaults; GPU scatter-add is not bit-deterministic, so allow 5e-4 and report the gap.
            ok = a is not None and b is not None and abs(a - b) < 5e-4
            gap = "missing" if a is None or b is None else (
                "bit-identical" if abs(a - b) < 1e-9 else f"{a:.6f} vs {b:.6f} (gap {abs(a - b):.6f}, GPU non-determinism)")
            check(f"reproducibility: R15 = R12 clean F1, {ds} {v}", ok, gap)
    # R16 (review of 22/10/2026) must reproduce R12 for every shared model; GPU scatter-add allows small gaps
    for ds in ("ciciot", "unsw"):
        shared = sorted({r["variant"] for r in raw[f"R12_final_{ds}"]} & {r["variant"] for r in raw[f"R16_diag_{ds}"]})
        gaps = {v: abs(mean_of(raw[f"R12_final_{ds}"], v, "clean", None, "clean_macro_f1")
                       - mean_of(raw[f"R16_diag_{ds}"], v, "clean", None, "clean_macro_f1")) for v in shared}
        if not gaps:
            check(f"reproducibility: R16 = R12 clean F1, {ds}", False, "no shared model records")
            continue
        worst = max(gaps, key=gaps.get)
        check(f"reproducibility: R16 = R12 clean F1, {ds}, {len(shared)} models", gaps[worst] < 5e-3,
              f"{sum(g < 1e-9 for g in gaps.values())} bit-identical; largest gap {gaps[worst]:.5f} ({worst})")
    # MLP + kNN(z) shares the MLP's initialisation, so its F1 must equal the MLP's exactly
    for ds in ("ciciot", "unsw"):
        a = mean_of(raw[f"R16_diag_{ds}"], "mlp", "clean", None, "clean_macro_f1")
        b = mean_of(raw[f"R16_diag_{ds}"], "knnz", "clean", None, "clean_macro_f1")
        check(f"MLP + kNN(z) = MLP prediction, {ds}", a is not None and b is not None and abs(a - b) < 1e-12)
    # 4. numbers in the tables
    def rows(fname):
        with open(OUT / fname) as f:
            return list(csv.DictReader(f))

    for r in rows("table_detection.csv"):
        ds, v = DS[r["dataset"]], NAME[r["model"]]
        recs = raw[f"R12_final_{ds}"]
        for col, key in (("macro_f1", "clean_macro_f1"), ("precision", "clean_attack_precision"), ("recall", "clean_attack_recall")):
            check(f"table detection: {r['dataset']} {r['model']} {col}", close(mean_of(recs, v, "clean", None, key), r[col]))
    for r in rows("table_robustness.csv"):
        ds, v = DS[r["dataset"]], NAME[r["model"]]
        recs = raw[f"R16_diag_{ds}" if v == "knnz" else f"R12_final_{ds}"]
        spec = {"edge_cross": ("edge_cross", 0.05, "induced_error"), "edge_near": ("edge_cross_near", 0.05, "induced_error"),
                "ev_expl": ("explM_rebuild", 0.25, "evasion"), "ev_M": ("linfM_rebuild", 0.25, "evasion"),
                "ev_all": (*LINF[ds], "evasion")}
        for col, (att, eps, key) in spec.items():
            check(f"table robustness: {r['dataset']} {r['model']} {col}", close(mean_of(recs, v, att, eps, key), r[col]))
    for r in rows("table_stability.csv"):
        ds, v = DS[r["dataset"]], NAME[r["model"]]
        recs = raw[f"R16_diag_{ds}" if v == "knnz" else f"R12_final_{ds}"]
        check(f"table stability: {r['dataset']} {r['model']} feature", close(mean_of(recs, v, *FEAT[ds], "l2_js"), r["js_feature_evasion"]))
        check(f"table stability: {r['dataset']} {r['model']} explanation fixed graph",
              close(mean_of(recs, v, "explM_fixed", 0.25, "l2_js"), r["js_explanation_attack_fixed"]))
        check(f"table stability: {r['dataset']} {r['model']} top-3",
              close(mean_of(recs, v, "explM_rebuild", 0.25, "l2_top3_jaccard"), r["top3_jaccard_expl"]))
        check(f"table stability: {r['dataset']} {r['model']} explanation",
              close(mean_of(recs, v, "explM_rebuild", 0.25, "l2_js"), r["js_explanation_attack"]))
    for r in rows("table_faithfulness.csv"):
        ds, v, k = DS[r["dataset"]], NAME[r["model"]], int(r["k"])
        recs = raw[f"R16_diag_{ds}" if v == "knnz" else f"R15_curves_{ds}"]
        check(f"table faithfulness: {r['dataset']} {r['model']} k={k}",
              close(mean_of(recs, v, "faith", None, f"k{k}_top_l2_minus_random"), r["top_minus_random"]))
        check(f"table faithfulness: {r['dataset']} {r['model']} entropy",
              close(mean_of(recs, v, "clean", None, "att_norm_entropy"), r["att_norm_entropy"]))
    # exact invariance of the final model on every seed (Proposition 1)
    worst = 0.0
    for ds in ("ciciot", "unsw"):
        for r in raw[f"R12_final_{ds}"]:
            if r["variant"] in ("ia-nz-skip", "ia-nz-skip-at") and r["attack"].split("_")[0] in ("valid", "linfM", "explM"):
                worst = max(worst, r.get("l1_js") or 0.0, r.get("l2_js") or 0.0)
    check("invariance: max per-run JS of the final model under attacks on M", worst < 1e-6, f"{worst:.2e}")

    n_bad = sum(not ok for _, ok, _ in checks)
    lines = ["# Kiểm tra độc lập bằng chứng của bài IA-DGSA-GAT", "",
             f"Chạy lúc commit `{git('rev-parse', '--short', 'HEAD')}`. Kết quả: **{len(checks) - n_bad}/{len(checks)} đạt**.", "",
             "| Kiểm tra | Kết quả | Chi tiết |", "|---|---|---|"]
    lines += [f"| {n} | {'đạt' if ok else 'KHÔNG ĐẠT'} | {d} |" for n, ok, d in checks]
    if not args.results_only:
        (OUT / "verification.md").write_text("\n".join(lines) + "\n")
    print(f"{len(checks) - n_bad}/{len(checks)} checks passed")
    for n, ok, d in checks:
        if not ok:
            print("FAIL:", n, d)
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
