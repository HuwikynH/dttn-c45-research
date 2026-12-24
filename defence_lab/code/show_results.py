"""SEPARATE RESEARCH. Print the defence-lab results straight from the raw per-seed records (for the demo).

  python defence_lab/code/show_results.py runs              # every lab round: dataset, seeds, models, records
  python defence_lab/code/show_results.py compare ciciot    # FINAL table (R12) vs tuned published defences, seeds 6-10
  python defence_lab/code/show_results.py compare unsw
  python defence_lab/code/show_results.py compare ciciot R7  # the earlier R7 table
`compare` also writes defence_lab/results/<round>_comparison_<dataset>.csv (for drawing charts).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
NAMES = {  # variant -> (display name, source)
    "gat": ("GAT", "Veličković 2018"), "sage": ("GraphSAGE", "Hamilton 2017, nền của XG-RAID"), "mlp": ("MLP", "không đồ thị"),
    "gat-jac": ("GCN-Jaccard", "Wu 2019"), "gnnguard": ("GNNGuard", "Zhang & Zitnik 2020"),
    "lipgat": ("LipschitzNorm", "Dasoulas 2021"), "gat-at": ("GAT + AT", "Madry 2018"),
    "gat-at-expl": ("GAT + AT + giữ giải thích", "Boopathy 2020 / SEAT 2023"),
    "dgsa": ("DGSA-GAT", "hướng cũ của nhóm (bài báo)"), "ia-dgsa": ("IA-DGSA-GAT", "hướng mới"),
    "ia-dgsa-at": ("IA-DGSA-GAT + AT", "hướng mới + tập huấn"),
    "gnnguard-skip": ("GNNGuard + nhánh tự nhìn mình", "Zhang & Zitnik 2020 + skip"),
    "gat-jac-skip": ("GCN-Jaccard + nhánh tự nhìn mình", "Wu 2019 + skip"),
    "dgsa-skip": ("DGSA-GAT + nhánh tự nhìn mình", "hướng cũ + skip"),
    "ia-nz-skip": ("IA-DGSA-GAT (cấu hình cuối)", "hướng mới: τ nz, cột bảo thủ, skip"),
    "ia-nz-skip-at": ("IA-DGSA-GAT cuối + AT", "hướng mới + tập huấn"),
}
ROUND_DIRS = {"R7": "R7_published_{}", "R12": "R12_final_{}"}


def load(round_dir: Path) -> pd.DataFrame:
    return pd.DataFrame([r for f in sorted(round_dir.glob("records_seed*.json")) for r in json.loads(f.read_text())])


def runs() -> None:
    print("| Vòng | Dataset | Seed | Số mô hình | Số bản ghi | Mô hình |\n|---|---|---|---|---|---|")
    for d in sorted(p for p in RESULTS.iterdir() if p.is_dir()):
        frame = load(d)
        if frame.empty:
            continue
        log = (d / "progress.log").read_text() if (d / "progress.log").exists() else ""
        dataset = "UNSW-NB15" if "unsw" in log else "CICIoT2023"
        seeds = sorted(frame["seed"].unique().tolist())
        variants = list(dict.fromkeys(frame["variant"]))
        print(f"| {d.name} | {dataset} | {seeds[0]}–{seeds[-1]} | {len(variants)} | {len(frame)} | {', '.join(variants)} |")


def compare(dataset: str, rnd: str = "R12") -> None:
    frame = load(RESULTS / ROUND_DIRS[rnd].format(dataset))
    frame["key"] = frame["attack"] + "@" + frame["eps"].astype(str)
    main_key = "valid_rebuild@1.0" if dataset == "ciciot" else "linfM_rebuild@0.25"
    attacked = frame[~frame["attack"].isin(["clean", "faith"])]
    pivot = lambda m: attacked.pivot_table(index="variant", columns="key", values=m, aggfunc="mean")  # noqa: E731
    clean = frame[frame["attack"] == "clean"].groupby("variant")["clean_macro_f1"].mean()
    table = pd.DataFrame({
        "F1 sạch": clean,
        "Lỗi do chèn cạnh (cross 5%)": pivot("induced_error")["edge_cross@0.05"],
        "Giải thích đổi (JS), sửa đặc trưng": pivot("l2_js")[main_key],
        "Giải thích đổi (JS), tấn công nhắm vào giải thích": pivot("l2_js")["explM_rebuild@0.25"],
        "Bị né do tấn công nhắm vào giải thích": pivot("evasion")["explM_rebuild@0.25"],
        "Bị né khi sửa các cột kẻ tấn công kiểm soát (ε 0,25)": pivot("evasion")["linfM_rebuild@0.25"],
        "Trung thực (chênh margin top − ngẫu nhiên)": frame[frame["attack"] == "faith"].groupby("variant")["k1_top_l2_minus_random"].mean(),
    })
    order = [v for v in NAMES if v in table.index]
    table = table.reindex(order)
    table.insert(0, "Nguồn", [NAMES[v][1] for v in order])
    table.index = [NAMES[v][0] for v in order]
    table.to_csv(RESULTS / f"{rnd}_comparison_{dataset}.csv")
    fmt = lambda v: "—" if pd.isna(v) else f"{v:.4f}"  # noqa: E731
    print(f"# So sánh với phòng thủ đã công bố — {dataset}, vòng {rnd} (trung bình seed 6–10)\n")
    print("| Mô hình | " + " | ".join(table.columns) + " |\n|---|" + "---|" * len(table.columns))
    for name, row in table.iterrows():
        print(f"| {name} | {row.iloc[0]} | " + " | ".join(fmt(v) for v in row.iloc[1:]) + " |")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("runs", "compare"):
        sys.exit(__doc__)
    if sys.argv[1] == "runs":
        runs()
    else:
        compare(sys.argv[2] if len(sys.argv) > 2 else "ciciot", sys.argv[3] if len(sys.argv) > 3 else "R12")
