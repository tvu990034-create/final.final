# Reverse — DNSE Tick 1-Second Benchmark

Kho lưu trữ này ghi lại kết quả đánh giá tín hiệu dự báo UP/DOWN trên dữ liệu giao dịch tick của DNSE, với **chân trời đánh giá đúng 1 giây**.

Benchmark sử dụng một luồng tín hiệu đã được cố định. Tại mỗi thời điểm vào lệnh, kết quả được xác định bằng biến động giá tick tại mốc thoát sau 1 giây. Repo này đánh giá luồng tín hiệu hiện có; **không huấn luyện một mô hình dự báo độc lập mới trong quá trình chấm điểm**.

Đây là benchmark lịch sử phục vụ nghiên cứu. Kết quả không phải bằng chứng về khả năng sinh lời và repo không phải hệ thống giao dịch tự động.

## 1. Quy trình đánh giá

Với mỗi quan sát hợp lệ tại thời điểm (t):

- Lấy giá tick tại thời điểm vào (P[t]).
- Lấy giá tick tại mốc đánh giá (P[t+1s]) theo dữ liệu tick có sẵn.
- Xác định nhãn mục tiêu bằng dấu của chênh lệch giá: `sign(P[t+1s] - P[t])`.
- Chấm tín hiệu UP/DOWN ban đầu trên từng quan sát. Không huấn luyện lại, đảo chiều, lọc hoặc thay thế tín hiệu giữa các quan sát.
- Chấm điểm toàn bộ các hàng hợp lệ. Nếu giá không đổi (`P[t+1s] == P[t]`), kết quả FLAT luôn được tính là **dự đoán sai**.

**Directional Accuracy (DA)** được tính bằng số dự đoán đúng chia cho tổng số quan sát được chấm điểm. Không loại bỏ kết quả FLAT và không sử dụng cơ chế bỏ qua dự đoán.

Coverage được tính trên toàn bộ quyết định OOS đã xác định trước: số quyết định có đủ tick vào và tick thoát sau 1 giây chia cho tổng quyết định từ năm 2024 trở đi. Các dòng không ghép được vẫn nằm trong mẫu số và được tính là uncovered.

## 2. Kết quả tổng thể

| Metric | Value |
|---|---:|
| Valid observations | 11,031 |
| Correct / incorrect predictions | 4,322 / 6,709 |
| Full-universe tick coverage | **30.67%** |
| **Directional Accuracy (DA)** | **39.18%** |
| Flat outcome rate (always scored incorrect) | 32.51% |

**Kết quả chính:** DA đạt **39,18% trên tập con 11.031 quan sát ghép được tick**, nhưng coverage trên toàn bộ 35.969 quyết định OOS chỉ là **30,67%**. Có 24.938 quyết định chưa ghép đủ tick vào/ra. Flat vẫn tính sai. Benchmark chưa đạt điều kiện full coverage 100%.

## 3. Kết quả theo từng năm

Các quan sát được nhóm theo năm lịch tại Việt Nam (`Asia/Ho_Chi_Minh`) dựa trên thời điểm ra quyết định. Luồng tín hiệu được giữ cố định giữa các năm; bảng này là phân tích theo thời gian của cùng một luồng tín hiệu, không phải các mô hình được huấn luyện riêng theo từng năm.

| Year | Eligible OOS decisions | Scored at 1s | Uncovered | Full-universe coverage | Correct | Flat (wrong) | DA on matched subset |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2024 | 12,742 | 0 | 12,742 | **0.00%** | — | — | N/A |
| 2025 (partial) | 12,347 | 2,771 | 9,576 | **22.44%** | 1,050 | 941 | **37.89%** |
| 2026 (partial) | 10,880 | 8,260 | 2,620 | **75.92%** | 3,272 | 2,645 | **39.61%** |
| **Total** | **35,969** | **11,031** | **24,938** | **30.67%** | **4,322** | **3,586** | **39.18%** |

Khoảng tin cậy được tính bằng 4.000 lần bootstrap, lấy mẫu theo cụm ngày giao dịch tại Việt Nam: 74 cụm ngày cho năm 2025 và 220 cụm ngày cho năm 2026. Cả hai giai đoạn đều là dữ liệu không bao phủ toàn bộ năm.

Kho tick DNSE công khai bắt đầu từ 15/09/2025. Vì vậy, không có DA cho năm 2024 hoặc tháng 01–08/2025; các khoảng đó được ghi N/A, coverage 0%, không gán DA bằng 0%. Báo cáo DA và coverage theo từng tháng (2024-01 đến 2026-11) nằm tại [bảng tháng](test_data/reports/ONE_SECOND_DA_MONTHLY_2024_2026.md) và [CSV](test_data/reports/ONE_SECOND_DA_MONTHLY_2024_2026.csv).

## 4. Phạm vi dữ liệu và giới hạn

- Nguồn snapshot tick DNSE: [smtrading/VN30F1M_CSV](https://huggingface.co/datasets/smtrading/VN30F1M_CSV).
- Revision dữ liệu: `5a2e583e8cfc7c8601e90678f56cc0a39fc52d46`.
- Quy mô snapshot đã tải và audit: **28.570.664 tick**, trong 305 file ngày.
- Khoảng thời gian của snapshot: **15/09/2025–11/12/2026**.
- Kết quả benchmark được báo cáo ở trên có dữ liệu quyết định đến **26/11/2026**.
- Snapshot DNSE hiện tại không có ngày tick trước 15/09/2025. Ứng viên Group7 bổ sung 2.147.855 dòng tick từ 15/01/2021 đến 20/12/2023, nhưng chưa được đưa vào DA chính: timezone/roll rule không được tài liệu hóa, 97.705 dòng thiếu quantity (4,55%), và năm 2023 là giai đoạn phát triển/chọn engine.

Số liệu DA chỉ áp dụng cho những quan sát có đủ dữ liệu tick để xác định giá vào và giá tại mốc đánh giá. Khi báo cáo kết quả, cần phân biệt coverage trên tập quan sát hợp lệ với tỷ lệ các quyết định ban đầu có thể ghép được dữ liệu tick.

## 5. Bảng kết quả theo tháng và audit dữ liệu lịch sử

- [DA từng tháng và bootstrap CI](test_data/reports/ONE_SECOND_DA_MONTHLY_2024_2026.md).
- [CSV DA từng tháng](test_data/reports/ONE_SECOND_DA_MONTHLY_2024_2026.csv).
- [Kiểm tra dữ liệu tick Group7 2021–2023](test_data/reports/GROUP7_HISTORICAL_TICK_AUDIT.json).
- [Số tick Group7 theo từng tháng](test_data/reports/GROUP7_CANDIDATE_MONTHLY_INVENTORY.csv).

Các tháng không có tick được ghi N/A. Tháng có tick nhưng coverage một phần chỉ báo DA trên tập con đã match; coverage luôn hiển thị cạnh DA.

## 6. Tái lập và audit kết quả

Frozen-reference monthly/yearly benchmark rerun: [GitHub Actions run #48983231181](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48983231181). Original standalone reference tick run: [run #48939052619](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48939052619). Source archive audit previously completed in [run #48981785788](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48981785788).

Commit đã merge: [b5fc1e9a85b3dfb21820e31c1b33dffdb6ceffe9](https://github.com/tvu990034-create/reverse-1-second/commit/b5fc1e9a85b3dfb21820e31c1b33dffdb6ceffe9).

Monthly audit giữ nguyên prediction stream từ ledger standalone 1 giây đã xác minh, không fit lại ML catalogue; runner ghép lại raw DNSE tick và so từng dòng với reference ledger. Unit test matcher và bước monthly benchmark đều PASS trên run #48983231181; 11.031/11.031 dòng match lại khớp ID, prediction, target, flat/correct, giá và timestamp. Coverage toàn universe vẫn 30,67%, chưa đạt gate 100%. Audit schema DNSE/Group7 đã PASS trước đó ở run #48981785788. Artifact chi tiết của lần chạy mới có tại [Actions run #48983231181](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48983231181).

Mỗi lần chạy benchmark cần lưu tối thiểu:

- ID và thời điểm của từng quan sát.
- Tín hiệu dự báo UP/DOWN.
- Giá tick tại thời điểm vào và giá tick tại mốc đánh giá.
- Nhãn mục tiêu, cờ FLAT và trạng thái dự đoán đúng/sai.
- Revision dữ liệu, commit mã nguồn và cấu hình chạy.

Khi thay đổi snapshot dữ liệu, tập quan sát hoặc cấu hình đánh giá, phải ghi nhận đó là một phiên bản benchmark mới. Không gộp kết quả từ các phiên bản khác nhau hoặc âm thầm ghi đè kết quả cũ.

- Không sử dụng kết quả benchmark này làm căn cứ duy nhất để triển khai giao dịch bằng tiền thật.
