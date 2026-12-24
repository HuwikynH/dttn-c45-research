# Độ nhất quán attention qua lần huấn luyện — pilot GAT

## Thiết kế ghi trước khi tổng hợp, ngày 28/10/2026

Mục đích là đo trực tiếp attention của cùng flow khi thay init seed (khởi tạo model), thay vì dùng độ lệch chuẩn F1 làm đại diện cho consistency. Không huấn luyện lại.

- Nguồn cố định: `artifacts/init_sweep_data9_20261014_1041/baseline/`, pilot GAT CICIoT2023 một shard `Merged01.csv`, 2.000 flow và 500 flow test, kNN cosine, standard scaler, chia 60/15/25. Không trộn với R12 hoặc bundle demo mới.
- Giữ đủ 10 init seed từ 7 đến 16, data seed 9. Init 9 được lưu dưới tên `seed_9`; các init khác dưới `data9_init<seed>`. Chỉ dùng mỗi init một lần và xác nhận bằng metadata.
- Trước tính metric, yêu cầu các mảng test (`x_test`, `y_test`, `raw_label_test`, `edge_index_test`), tiền xử lý, thứ tự cột, thông số graph, kích thước và thứ tự cạnh attention khớp chính xác. Chỉ số dòng là ID cục bộ; các fingerprint khớp là điều kiện để đối chiếu. Nếu không khớp thì dừng, không suy đoán cách ghép node.
- Attention: lớp cuối, trung bình head, bỏ self-loop (cạnh tự nối), chuẩn hóa phân phối trên hàng xóm. So theo ID hàng xóm, tính JS distance cơ số 2 cho mỗi flow, rồi trung bình.
- Top-3: xếp trọng số giảm dần, ID tăng dần để xử lý bằng điểm. Báo Jaccard của hai tập ID, tỷ lệ tập khác nhau và cờ bằng trọng số ở vị trí 3/4 với dung sai 1e-6 sau chuẩn hóa.
- Kiểm tra nhạy cảm với tie: báo thêm Jaccard của tập bao gồm mọi hàng xóm có trọng số ít nhất `weight_rank3 - 1e-6`, cùng JS/top-3 trên flow không tie ở cả hai model. Đây là chẩn đoán, không thay chỉ số chính.
- Dùng đủ 45 cặp model không lặp. Các cặp chia sẻ model/flow nên phụ thuộc nhau; độ lệch chuẩn qua cặp chỉ mô tả biến thiên, không dùng làm kiểm định hay khoảng tin cậy của 45 thí nghiệm độc lập.
- Trường hợp không có phân phối attention dương ghi riêng và loại khỏi mẫu số JS; không điền JS = 0 giả.
- Checkpoint không lưu logits. Nếu nạp lại được kiến trúc và xác minh dự đoán khớp metric sạch đã lưu, tính thêm prediction agreement (tỷ lệ dự đoán giống nhau); nếu không thì để thiếu và nêu rõ. Không dùng nhãn thật làm đầu vào phân loại.
- Lưu `per_pair.csv`, `per_seed.csv`, `summary.csv` và `provenance.json`. Script: `scripts/summarize_init_consistency.py`, CPU hai thread. Không chọn/bỏ seed dựa theo kết quả.

Phạm vi diễn giải: consistency qua huấn luyện của pilot GAT trên cùng batch. Kết quả không chứng minh DGSA hoặc IA nhất quán qua train lại. Bất biến IA trước phép sửa feature của model cố định là tính chất khác.

## Kết quả ngày 28/10/2026

Điều kiện đối chiếu đạt: cả 10 model có cùng nội dung và thứ tự bốn mảng test, tiền xử lý, thứ tự feature, kiến trúc và graph; attention dùng cùng danh sách cạnh. Init 9 lấy đúng một lần từ `seed_9`. Có 500 flow so sánh được ở mỗi cặp, không có flow thiếu phân phối attention. Không thay đổi graph hoặc đầu vào trong phép đo này.

| Chỉ số | Trung bình qua 45 cặp | Khoảng min–max qua cặp |
|---|---|---|
| JS attention | 0,1144 | 0,0323–0,2517 |
| Top-3 Jaccard | 0,2629 | 0,0076–0,6562 |
| Tỷ lệ flow có tập top-3 khác nhau | 87,00% | 58,80–100,00% |
| Jaccard của tập mở rộng có xét bằng điểm | 0,2751 | 0,0087–0,6802 |
| Tỷ lệ flow tie ở ít nhất một model trong cặp | 18,83% | 13,80–25,40% |
| JS trên flow không tie ở cả hai model | 0,1235 | 0,0328–0,2715 |
| Top-3 Jaccard trên flow không tie | 0,2733 | 0,0069–0,6804 |
| Tỷ lệ dự đoán giống nhau | 98,76% | 97,00–99,80% |

Checkpoint không chứa logits lưu sẵn. Đã nạp lại cả 10 model trên CPU, kiểm tra attention khớp bản lưu (atol 1e-6, rtol 1e-5) và bốn metric phân loại sạch khớp số liệu cũ, rồi mới tính tỷ lệ dự đoán giống nhau. Không huấn luyện lại.

Cách diễn giải cho báo cáo: trên pilot GAT với cùng 500 flow và cùng graph, hai model train với init khác nhau vẫn thường dự đoán giống nhau (trung bình 98,76%), trong khi tập top-3 trùng ít hơn (Jaccard 0,263). Kết quả minh họa rằng nhất quán phân loại không kéo theo nhất quán xếp hạng attention. JS trung bình là 0,114; vì top-3 nhạy với việc xếp hạng, không coi 87% thay tập top-3 là 87% “giải thích sai” hoặc 87% dự đoán sai.

Phân tích có xét bằng điểm cho kết quả tương tự: Jaccard tập mở rộng 0,275, Jaccard khi loại flow tie 0,273. Đây là kiểm tra độ nhạy của cách đo, không chứng minh mọi thay đổi top-3 có ý nghĩa vận hành.

Các cặp chia sẻ model và dữ liệu nên không độc lập. `summary.csv` ghi độ lệch chuẩn qua cặp dưới tên `sd_across_dependent_pairs`; chỉ dùng mô tả, không dùng làm bằng chứng có ý nghĩa thống kê. Pilot này là một cấu hình GAT trên một shard, chưa so sánh trực tiếp DGSA/IA qua train lại. Bảo đảm IA cho một model cố định vẫn là một câu hỏi khác.

## Tái lập và nguồn

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
PYTHONPATH=src python scripts/summarize_init_consistency.py
```

- `per_seed.csv`: 10 init seed, metric sạch, số flow tie và trạng thái kiểm tra dự đoán khôi phục.
- `per_pair.csv`: đủ 45 cặp, metric và mẫu số của từng cặp.
- `summary.csv`: trung bình, s.d. mô tả và min–max qua cặp.
- `provenance.json`: hash script, cấu hình nguồn, bốn file từng model và từng mảng test. Dữ liệu/model không đưa lên Git.
- Kiểm thử phép so: `PYTHONPATH=src python -m unittest tests.test_init_consistency -v`.

Kiểm tra hoàn tất: 3/3 test mới đạt (từ chối đảo thứ tự node, phân biệt dịch chuyển trọng số rất nhỏ với đổi top-3 và tie, loại self-loop/không gán JS giả cho node thiếu attention). Tính lại độc lập bằng `node_attention_stability` hiện có trong core khớp JS và Jaccard của cả 45 cặp; mỗi cặp có đủ 500 flow so sánh được. Checksum script và ba CSV trong provenance đều khớp.
