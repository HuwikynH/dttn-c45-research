# Ưu tiên bắt tấn công — kiểm chứng 16/11/2026

Đã chạy lại **816 trạng thái model và 2.532 dòng đánh giá**, sai số logits/attention khi nạp checkpoint kiểm chứng bằng 0. Không train checkpoint mới. Cấu hình chọn từ validation, khóa trước khi xem test; không lấy kết quả test để tự chỉnh ngưỡng.

## Kết quả chính

| Chế độ | Cấu hình chọn trên validation | Ngưỡng | Bắt tấn công thấp nhất validation | Báo nhầm cao nhất validation | Bắt tấn công thấp nhất đánh giá | Báo nhầm cao nhất đánh giá | Số so sánh vượt mức tham khảo |
|---|---|---:|---:|---:|---:|---:|---:|
| recall_5 | ia-at/q99 | 0.19 | 94.67% | 4.93% | 93.91% | 5.60% | 26 |
| recall_10 | ia-at/q99 | 0.16 | 94.93% | 8.26% | 94.12% | 9.86% | 0 |
| recall_all | ia/q99 | 5.6234133e-06 | 100.00% | 100.00% | 99.47% | 100.00% | 0 |

“Thấp nhất/cao nhất” là cực trị trên các batch/kịch bản/seed đã kiểm tra, không phải cam kết cho dữ liệu bất kỳ. Hai cực trị có thể đến từ hai ca khác nhau. Mỗi cấu hình thắng có 64 so sánh (52 ca chung + 12 ca thích ứng bổ sung).

- Mức 5% **không giữ được trên mọi batch mới**: có ca báo nhầm 5,60%. Không ghi “đảm bảo ≤5%”.
- Mức 10% giữ dưới 10% trong phép thử này, nhưng tỷ lệ bắt tấn công thấp nhất chỉ khoảng 94,12%; **chưa đạt 99%**.
- Bỏ giới hạn báo nhầm làm mức bắt tấn công rất cao nhưng có ca **toàn bộ flow lành tính bị cảnh báo**. Không đề xuất cấu hình này để vận hành.

## Thiết kế thực nghiệm

Sáu checkpoint GAT/DGSA/IA và ba bản feature-PGD AT; lọc none/q99. Đúng split gốc: train 6.999, validation 1.501, test 1.500. Thêm ba cửa sổ JSON độc lập `batch_0001..0003`, mỗi cửa sổ 1.000 flow. Attack seed 11/29/47; ngân sách cạnh 5%, PGD epsilon 0,25 và 5 bước.

Ca chính gồm sạch, chèn cạnh ngẫu nhiên, chèn cạnh thích ứng theo query, PGD M né phát hiện và PGD M nhắm attention. Không gọi đây là đánh giá đầy đủ cả sáu kiểu can thiệp trên web. Hai kiểu xóa cạnh/PGD theo quy tắc có kiểm thử chức năng riêng.

Mỗi model/filter nhận tấn công riêng. Chèn cạnh thích ứng biết bộ lọc, chọn mục tiêu theo cutoff tham chiếu 0,01. Với mỗi cấu hình thắng, chạy thêm chèn cạnh thích ứng ở **đúng cutoff đã chọn** trên test và ba batch JSON. PGD lấy gradient trên graph sạch đã lọc, sau sửa feature mới xây lại graph; chưa phải tối ưu đồng thời topology/feature toàn cục.

Chọn ngưỡng bằng tỷ lệ bắt tấn công tệ nhất trên validation, ràng buộc báo nhầm phải đạt trên **từng** ca validation. Khi hòa: trung bình bắt tấn công, rồi báo nhầm thấp hơn. Chỉ dùng một split và một seed huấn luyện; ba seed tấn công không thay thế nhiều lần huấn luyện độc lập hoặc kiểm chứng trên mạng thật.

Kết quả đầy đủ nằm trong [evaluation.csv](evaluation.csv) và [model_comparison.csv](model_comparison.csv).
