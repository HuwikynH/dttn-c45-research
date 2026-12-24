#!/usr/bin/env python3
"""Export readable before/after results from a verified thesis evaluation; no training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize(run: Path, out: Path) -> dict:
    manifest = json.loads((run / "manifest.json").read_text())
    validation = json.loads((run / "validation.json").read_text())
    if manifest["status"] != "complete" or validation["status"] != "passed":
        raise ValueError("Only completed, verified evaluations can be summarized")
    if validation["bundle_sha256"] != manifest["bundle_sha256"]:
        raise ValueError("Validation references another model bundle")
    for name, expected in manifest["files"].items():
        if digest(run / name) != expected:
            raise ValueError(f"Evaluation file changed after completion: {name}")
    with (run / "summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Evaluation has no comparisons")
    if len(rows) != manifest["n_comparisons"] or len(rows) != validation["n_comparisons"]:
        raise ValueError("Comparison counts do not match manifest/validation")
    if sum(int(r["n_flows"]) for r in rows) != validation["n_records"]:
        raise ValueError("Flow record counts do not match validation")
    if len({(r["model"], r["scenario"], r["defense"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate model/scenario/defense comparison")
    labeled = manifest["ground_truth_available"]
    if labeled:
        groups = ["n_retained_unchanged", "n_retained_changed", "n_evaded_unchanged", "n_evaded_changed"]
        for r in rows:
            counts = [int(r[k]) for k in groups]
            detected, evaded = int(r["n_detected_clean"]), int(r["n_evaded"])
            if min(counts + [detected, evaded]) < 0 or sum(counts) != detected:
                raise ValueError("Joint groups do not sum to initially detected attacks")
            if counts[2] + counts[3] != evaded:
                raise ValueError("Joint evasion count does not match")
            if detected and not math.isclose(evaded / detected, float(r["evasion_rate"]), abs_tol=1e-10):
                raise ValueError("Evasion rate has an inconsistent denominator")
    if out.exists():
        raise ValueError(f"Output already exists: {out}")
    out.mkdir(parents=True)
    with (out / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    percent = lambda x: f"{float(x) * 100:.2f}%" if x not in ("", None) else "—"
    number = lambda x: f"{float(x):.4g}" if x not in ("", None) else "—"
    lines = [
        "# Kết quả trước/sau tấn công và phòng thủ — Đề tài 7", "",
        "Đánh giá độ ổn định của giải thích XAI (attention-based) khi GNN-IDS bị tấn công đối kháng.", "",
        "Kết quả được lấy từ output đã qua verifier. Đây là offline replay feature CSV; không phải thí nghiệm traffic trực tiếp.",
        "Mỗi dòng dùng cùng model và chế độ lọc cạnh cho đối chứng sạch và sau tấn công. Các model/setting có attack tối ưu riêng.", "",
        "| Model | Kịch bản | Lọc cạnh | F1 sạch → sau | Accuracy sạch → sau | FPR sau | Né / bắt lúc sạch | JS | Jaccard top-3 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        ratio = f"{r['n_evaded']}/{r['n_detected_clean']}" if labeled else "—"
        lines.append("| " + " | ".join([
            r["model"], r["scenario"], r["defense"],
            f"{percent(r.get('clean_macro_f1'))} → {percent(r.get('attacked_macro_f1'))}",
            f"{percent(r.get('clean_accuracy'))} → {percent(r.get('attacked_accuracy'))}",
            percent(r.get("attacked_fpr")), ratio, number(r["mean_js"]), number(r["mean_top3_jaccard"]),
        ]) + " |")
    if labeled:
        lines += ["", "## Đồng thời né dự đoán và đổi top-3", "",
                  "Chỉ xét attack flow được phát hiện lúc sạch. “Đổi” nghĩa là đổi tập ID top-3; không tự kết luận giải thích mới sai về ngữ nghĩa.", "",
                  "| Model / kịch bản / lọc | Còn bắt, giữ | Còn bắt, đổi | Bị né, giữ | Bị né, đổi | Tổng |",
                  "|---|---|---|---|---|---|"]
        for r in rows:
            lines.append("| " + " | ".join([
                f"{r['model']} / {r['scenario']} / {r['defense']}",
                *[r[k] for k in groups], r["n_detected_clean"],
            ]) + " |")
    lines += ["", "## Cách đọc và phạm vi", "",
              "- FPR: phần flow lành tính bị báo nhầm. Evasion: phần attack flow bắt được lúc sạch nhưng bị né sau sửa.",
              "- JS đo thay đổi trọng số theo ID hàng xóm. Top-3 Jaccard là giao chia hợp của hai tập ID, không phải phần trăm ba ID được giữ lại.",
              "- Tổng hợp theo cùng batch/model; không trộn lượt demo này với số liệu nghiên cứu nhiều seed hoặc consistency GAT pilot.",
              "- IA bảo vệ danh sách hàng xóm và trọng số khi chỉ sửa M trên cùng tập flow, giữ khóa/model/preprocessing. Bảo đảm không bao gồm sửa trực tiếp cạnh.",
              "- Kịch bản đổi nhãn cạnh chưa được cài đặt: graph hiện tại không có nhãn cạnh. Poisoning chỉ được tổng quan lý thuyết; các sửa test hiện tại là evasion.",
              "- AT cần checkpoint đã được huấn luyện theo preset AT; q99 là bộ lọc cạnh với ngưỡng học từ train.", "",
              "## Cấu hình lượt chạy", "", "```json",
              json.dumps({k: manifest.get(k) for k in ["models", "scenarios", "defenses", "parameters", "batch_fingerprint"]}, ensure_ascii=False, indent=2),
              "```", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    provenance = {"status": "complete", "evaluation": str(run.resolve()),
                  "bundle_sha256": manifest["bundle_sha256"], "n_comparisons": len(rows),
                  "n_records": validation["n_records"],
                  "sources_sha256": {n: digest(run / n) for n in ["manifest.json", "summary.csv", "validation.json"]}}
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.run, args.out), indent=2))
        return 0
    except (ValueError, KeyError, OSError) as exc:
        print(f"Summary failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
