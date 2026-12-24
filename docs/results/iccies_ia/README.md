# Kết quả thực nghiệm IA-DGSA-GAT

Các bảng tổng hợp từ [bản ghi theo seed](../../../defence_lab/results). Từ thư mục gốc, chạy
`python scripts/verify_ia_paper.py --results-only` để tính lại các số liệu chính. Các lần chạy gốc có
cấu hình và runner trong [defence_lab/code](../../../defence_lab/code).

Mọi giá trị là trung bình (kèm độ lệch chuẩn) của seed kiểm chứng 6–10; riêng R13a dùng seed 6–8.

| File | Nguồn | Nội dung |
|---|---|---|
| `table_detection.csv` | R12 | Hiệu năng phát hiện (`tab:detection`) |
| `table_robustness.csv` | R12 | Độ bền: chèn cạnh, né tránh (`tab:robustness`) |
| `table_stability.csv` | R12 | Độ ổn định attention, đồ thị cố định và dựng lại (`tab:stability`) |
| `table_faithfulness.csv` | R15 | Kiểm tra xóa k = 1–3, entropy attention (`tab:faith`) |
| `table_ablation.csv` | R14_ablation_* | Ablation A0–A5 (`tab:ablation`) |
| `table_scale.csv` | R13a_scale200k_final | 200.000 flow (`tab:scale`) |
| `fig_progression.csv` | R12, R15 | Hình 1: GAT → DGSA-GAT → IA-DGSA-GAT |
| `fig_training.csv`, `fig_training_stops.csv` | R15 | Hình 3: loss train và loss kiểm định từng epoch, từng seed; epoch dừng và best epoch |
| `fig_edges.csv` | R15 | Hình 4: accuracy khi chèn 0/1/5/10% cạnh |
| `fig_certificate.csv` | R13c_certify_final | Hình 6: Mệnh đề 2 |
| `fig_stability.csv` | R12 | Hình dự phòng (`figures/fig_stability.pdf`), không đưa vào bài |
