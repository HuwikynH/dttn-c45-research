# Khảo sát ngưỡng — đề tài tốt nghiệp C45, 16/11/2026

Đã chạy thật sáu checkpoint, không train lại: train 6.999 / validation 1.501 / test 1.500 flow. 960 dòng so sánh, 240 trạng thái suy luận được nạp checkpoint kiểm chứng lại, sai số logits/attention bằng 0.

Các phân vị được tính từ graph train, đúng không gian đặc trưng từng model. Q99 tái tính khớp bundle. Ngưỡng phân loại thử 0,3 / 0,5 / 0,7 / 0,9. Chọn cấu hình bằng macro-F1 trung bình trên bốn kịch bản validation, sau đó khóa và đánh giá test.

**Phạm vi:** một split/init và attack seed 11, epsilon 0,25, 5 bước, ngân sách cạnh 5%. Tạo can thiệp một lần bằng model không lọc rồi giữ cùng x/raw_edges qua mọi filter/cutoff. Không kết luận về attacker tối ưu lại theo từng phòng thủ. Feature PGD là stress test, chưa chuyển thành packet.

## So sánh q80/q90/q95/q99 — GAT, ngưỡng phân loại 0,5

| Lọc | Ngưỡng khoảng cách train | Accuracy sạch (%) | Cặp cạnh sạch bị lọc | Accuracy chèn cạnh (%) | FPR chèn cạnh (%) | JS chèn cạnh | Accuracy PGD M (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | — | 97.40 | 0 | 88.27 | 20.67 | 0.162303 | 62.20 |
| q80 | 0.234105 | 97.53 | 4153 | 97.53 | 0.13 | 0.000000 | 62.40 |
| q90 | 0.320093 | 97.53 | 2700 | 97.53 | 0.13 | 0.000000 | 62.40 |
| q95 | 0.405219 | 97.53 | 1596 | 97.53 | 0.13 | 0.000000 | 62.40 |
| q99 | 0.734416 | 97.47 | 494 | 97.47 | 0.00 | 0.001865 | 62.53 |

Q99 lọc nhẹ hơn q80 trên train; không có nghĩa luôn tốt hơn. Trong phép thử này các mức lọc đều giảm tác động chèn cạnh xa. Q99 ở GAT có FPR bằng 0 trong ca đó, nhưng không giải quyết PGD M. Phân vị train không cam kết giữ đúng 99% cạnh test.

## Ngưỡng phân loại 0,5 và 0,7 — GAT, không lọc

| Kịch bản | Ngưỡng | Accuracy (%) | Recall attack (%) | FPR (%) |
|---|---:|---:|---:|---:|
| clean | 0.5 | 97.40 | 94.80 | 0.00 |
| clean | 0.7 | 97.07 | 94.13 | 0.00 |
| edge_cross | 0.5 | 88.27 | 97.20 | 20.67 |
| edge_cross | 0.7 | 95.20 | 94.67 | 4.27 |
| linf_m | 0.5 | 62.20 | 24.40 | 0.00 |
| linf_m | 0.7 | 61.60 | 23.20 | 0.00 |

Ngưỡng 0,5 tương ứng quyết định hai lớp theo softmax (tie 0,5 vào benign trong code). Tăng lên 0,7 giảm báo nhầm trong ca chèn cạnh nhưng cũng làm giảm recall; không phải cách chữa mọi tấn công. Đổi cutoff chỉ đổi quyết định từ cùng logits, không đổi attention.

## Cấu hình chọn trên validation trước khi xem test

| Model | Lọc | Ngưỡng phân loại | Macro-F1 validation trung bình (%) |
|---|---|---:|---:|
| gat | q80 | 0.3 | 83.42 |
| dgsa | q99 | 0.3 | 88.69 |
| ia | q80 | 0.3 | 87.61 |
| gat-at | q95 | 0.3 | 97.45 |
| dgsa-at | q95 | 0.3 | 97.08 |
| ia-at | q90 | 0.9 | 96.75 |

Đây là lựa chọn tốt nhất trong **grid và mục tiêu đã khai báo**, không phải tối ưu toàn cục. Kết quả test của đúng các lựa chọn đã khóa nằm trong `locked_test.csv`. Dashboard vẫn giữ checkbox q99 và mặc định cutoff 0,5 để so sánh baseline; không tự đổi cấu hình theo số test.

Bảng đầy đủ nằm trong [sweep.csv](sweep.csv) và [locked_test.csv](locked_test.csv).
