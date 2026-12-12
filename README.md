# Reverse — Benchmark DNSE Tick 1 Giây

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

Mức coverage 100% trong các bảng dưới đây có nghĩa là mọi quan sát thuộc tập đánh giá hợp lệ đều được chấm điểm. Điều đó không có nghĩa mọi quyết định có thể có đều luôn tìm được tick vào và tick thoát tương ứng trong kho dữ liệu.

## 2. Kết quả tổng thể

| Chỉ số | Kết quả |
|---|---:|
| Số quan sát hợp lệ | 11.031 |
| Số dự đoán đúng / sai | 4.322 / 6.709 |
| Coverage trên tập được chấm điểm | **100,00%** |
| **DA — chỉ số chính** | **39,18%** |
| Tỷ lệ kết quả FLAT (luôn tính sai) | 32,51% |

**Kết quả chính:** DA đạt **39,18%** trên 11.031 quan sát hợp lệ. Tất cả quan sát trong mẫu đều được chấm điểm; các kết quả FLAT vẫn nằm trong mẫu số và được tính là sai.

## 3. Kết quả theo từng năm

Các quan sát được nhóm theo năm lịch tại Việt Nam (`Asia/Ho_Chi_Minh`) dựa trên thời điểm ra quyết định. Luồng tín hiệu được giữ cố định giữa các năm; bảng này là phân tích theo thời gian của cùng một luồng tín hiệu, không phải các mô hình được huấn luyện riêng theo từng năm.

| Năm | Khoảng thời gian có dữ liệu | Số quan sát | Đúng | DA | Tỷ lệ FLAT | Khoảng tin cậy bootstrap 95% |
|---|---|---:|---:|---:|---:|---:|
| 2024 trở về trước | Không có dữ liệu tick lưu trữ phù hợp | — | — | Không có dữ liệu | Không có dữ liệu | Không có dữ liệu |
| 2025 (một phần năm) | 15/09–31/12/2025 | 2.771 | 1.050 | **37,89%** | 33,96% | [36,21%; 39,50%] |
| 2026 (một phần năm) | 05/01–26/11/2026 | 8.260 | 3.272 | **39,61%** | 32,02% | [38,52%; 40,79%] |

Khoảng tin cậy được tính bằng 4.000 lần bootstrap, lấy mẫu theo cụm ngày giao dịch tại Việt Nam: 74 cụm ngày cho năm 2025 và 220 cụm ngày cho năm 2026. Cả hai giai đoạn đều là dữ liệu không bao phủ toàn bộ năm.

Kho dữ liệu tick bắt đầu từ ngày 15/09/2025. Vì vậy, không có cơ sở để báo cáo kết quả kiểm định tick 1 giây cho năm 2024 hoặc các năm trước đó.

## 4. Phạm vi dữ liệu và giới hạn

- Nguồn snapshot tick DNSE: [smtrading/VN30F1M_CSV](https://huggingface.co/datasets/smtrading/VN30F1M_CSV).
- Revision dữ liệu: `5a2e583e8cfc7c8601e90678f56cc0a39fc52d46`.
- Quy mô snapshot được ghi nhận: **28.182.523 tick**.
- Khoảng thời gian của snapshot: **15/09/2025–11/12/2026**.
- Kết quả benchmark được báo cáo ở trên có dữ liệu quyết định đến **26/11/2026**.
- Không có dữ liệu tick lưu trữ phù hợp trước ngày 15/09/2025; không ngoại suy kết quả cho giai đoạn này.

Số liệu DA chỉ áp dụng cho những quan sát có đủ dữ liệu tick để xác định giá vào và giá tại mốc đánh giá. Khi báo cáo kết quả, cần phân biệt coverage trên tập quan sát hợp lệ với tỷ lệ các quyết định ban đầu có thể ghép được dữ liệu tick.

## 5. Tái lập và kiểm toán kết quả

Workflow đã xác minh: [GitHub Actions run #48939052619](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48939052619).

Commit nguồn của lần chạy: [b74869331b64394e645c14781ad68ce8cfabdc5b](https://github.com/tvu990034-create/reverse-1-second/commit/b74869331b64394e645c14781ad68ce8cfabdc5b).

Các job benchmark tick và bộ kiểm thử cốt lõi của workflow đã hoàn tất thành công. Workflow sử dụng snapshot DNSE được ghim phiên bản và lưu các bảng kê đánh giá theo từng dòng.

Mỗi lần chạy benchmark cần lưu tối thiểu:

- ID và thời điểm của từng quan sát.
- Tín hiệu dự báo UP/DOWN.
- Giá tick tại thời điểm vào và giá tick tại mốc đánh giá.
- Nhãn mục tiêu, cờ FLAT và trạng thái dự đoán đúng/sai.
- Revision dữ liệu, commit mã nguồn và cấu hình chạy.

Khi thay đổi snapshot dữ liệu, tập quan sát hoặc cấu hình đánh giá, phải ghi nhận đó là một phiên bản benchmark mới. Không gộp kết quả từ các phiên bản khác nhau hoặc âm thầm ghi đè kết quả cũ.

## 6. Giới hạn diễn giải

- DA dưới 50% tự nó không chứng minh chiến lược đảo chiều có lợi nhuận.
- DA lịch sử không chứng minh hiệu quả trong tương lai.
- Coverage 100% chỉ mô tả cách chấm điểm trên tập quan sát hợp lệ đã nêu.
- Kết quả không bao gồm một khẳng định về lợi nhuận ròng sau phí, trượt giá, tác động thị trường hoặc điều kiện khớp lệnh thực tế.
- Không sử dụng kết quả benchmark này làm căn cứ duy nhất để triển khai giao dịch bằng tiền thật.

