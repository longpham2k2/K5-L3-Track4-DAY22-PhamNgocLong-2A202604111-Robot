# Báo cáo Day 22 · Nhánh Robot · Nhận thức 3D

Họ tên: Phạm Ngọc Long  ·  MSSV: 2A202604111  ·  Ngày: 08/12/2026

Số liệu lấy từ `results.json`, `results/*.csv` (và file bonus nếu có). Ghi số với 3–4 chữ số thập phân. Giữ sáu tiêu đề đánh số.

## 1. Depth và median scaling

| predictor `noisy` | AbsRel | RMSE (m) | δ1 | scale |
|---|---|---|---|---|
| none | 0.2000 | 1.1610 | 0.4993 | 1.0000 |
| median | 0.0419 | 0.2994 | 1.0000 | 1.2671 |

Sai số 3D sau căn chỉnh: `xyz_median_m` = 0.1503, `xyz_p95_m` = 0.6909 (predictor `noisy`). Robot sai tối đa bao nhiêu mét với 95 % điểm? Vì sao phải nhân median khi chấm, và vì sao số sau median scaling không phải là độ chính xác khi chạy thật?

Với 95 % số điểm hợp lệ, robot sai tối đa **0.6909 m** (khoảng 69.1 cm) sau khi căn chỉnh. Khi chấm theo chuẩn KITTI/monodepth2 cần nhân median (`scale = median(gt) / median(pred)`) để loại bỏ sai lệch tỉ lệ toàn cục (mô hình học sâu thường không suy ra được thang đo tuyệt đối từ một ảnh đơn hoặc bị lệch tỉ lệ), qua đó đánh giá riêng chất lượng cấu trúc hình học tương đối. Tuy nhiên, con số sau median scaling không phản ánh độ chính xác khi chạy thật vì ngoài thực tế robot không có ground-truth dày để tính hệ số scale cho từng khung hình; nếu không có cảm biến đo khoảng cách đi kèm, sai số thực tế sẽ quay về mức chưa căn chỉnh (AbsRel `0.2000`, RMSE `1.1610` m).

## 2. Mô hình tương đối và điểm thưa

| predictor `relative` | AbsRel | δ1 |
|---|---|---|
| none | 0.7454 | 0.0000 |
| median | 0.1222 | 0.9434 |
| lsq_depth | 0.0786 | 0.9241 |
| lsq_disparity | 0.0397 | 1.0000 |

Vì sao `lsq_disparity` tốt hơn? Mô hình metric cần căn chỉnh thế nào?

Mô hình tương đối (như MiDaS hoặc Depth Anything V2 bản relative) dự đoán **inverse depth** (disparity) và chỉ đúng tới một phép biến đổi affine `s·pred + t ≈ 1/gt` trong không gian disparity. Vì phép nghịch đảo `1/(s·pred + t)` là phi tuyến theo depth, việc chỉ nhân một hệ số (`median`) hay khớp tuyến tính trực tiếp trên depth (`lsq_depth`) đều để lại sai số hệ thống, khiến `lsq_disparity` giảm AbsRel xuống `0.0397` và đạt `δ1 = 1.0000`. Ngược lại, mô hình metric đã dự đoán trực tiếp theo mét: khi không có GT thì dùng nguyên đầu ra (`none`), còn nếu biết mô hình bị lệch thang đo thì chỉ cần `median` scaling hoặc `lsq_depth` chứ không khớp trên disparity.

**2b.** Căn chỉnh chỉ bằng điểm LiDAR thưa (`sparse_align`, predictor `relative`):

| căn bằng | % pixel | AbsRel | xyz_p95 (m) |
|---|---|---|---|
| gt_dense | 90.98 % | 0.0397 | 0.6929 |
| sparse, mỗi 6 hàng | 7.54 % | 0.0397 | 0.6933 |
| sparse, mỗi 12 hàng | 3.76 % | 0.0398 | 0.6946 |
| sparse, mỗi 24 hàng | 1.88 % | 0.0399 | 0.6944 |

Mật độ thấp nhất chấp nhận được? Vì sao kết luận có thể không giữ trên dữ liệu thật?

Trên dữ liệu giả lập, mật độ thấp nhất là **1.88 %** (mỗi 24 hàng) vẫn cho kết quả gần như tương đương `gt_dense` (AbsRel `0.0399` so với `0.0397`, `xyz_p95` `0.6944` m so với `0.6929` m) vì chỉ cần ước lượng 2 tham số `(s, t)` và nhiễu trên mẫu giả lập phân bố đều, độc lập từng pixel. Trên dữ liệu thật kết luận này có thể không giữ được vì điểm LiDAR thực tế tập trung theo các tia quét ngang (bỏ trống vùng cao/xa hoặc vật liệu hấp thụ tia), có sai số hiệu chuẩn ngoại (extrinsic) và lệch đồng bộ thời gian giữa camera–LiDAR, cùng nhiễu có tương quan không gian.

## 3. Ngưỡng mặt đường

| threshold | ground_recall | object_points_lost | low_obstacle_points_lost |
|---|---|---|---|
| 0.1 | 0.9665 | 0.0270 | 0.2286 |
| 0.15 | 0.9883 | 0.0505 | 0.4390 |
| 0.2 | 0.9957 | 0.0759 | 0.5866 |
| 0.3 | 0.9999 | 0.1291 | 0.9798 |

Nhận xét đánh đổi. Ngưỡng nào chấp nhận được cho robot phải tránh vật thấp?

Khi tăng `threshold` từ `0.1` lên `0.3` m, `ground_recall` tăng nhẹ (`0.9665` → `0.9999`) do mặt đường hơi dốc/cong được gom hết vào mặt phẳng, nhưng đánh đổi bằng việc mất rất nhiều điểm vật thể: `object_points_lost` tăng từ `2.70 %` lên `12.91 %`, và đặc biệt `low_obstacle_points_lost` tăng vọt từ `22.86 %` lên tới `97.98 %` (gần như xóa sạch chướng ngại thấp cao 0.2–0.35 m). Với robot phải tránh vật thấp, chỉ nên chấp nhận ngưỡng nhỏ **`0.10` m** (hoặc tối đa **`0.15` m**).

## 4. DBSCAN và box

Số box mỗi khung so với số box nhãn. Khi nào DBSCAN gộp hoặc tách vật? `eps` nên đổi theo khoảng cách thế nào?

Trên tập tuning (`sweep.csv`), số box dự đoán trung bình mỗi khung dao động từ **14.6 đến 82.2 box** (ở cấu hình mặc định `0.15 / 0.6` trên seed 5–9 là **38.2 box**), lớn hơn rất nhiều so với số box nhãn (**7.6 box** trên seed 0–4, **9.2 box** trên seed 5–9). Nguyên nhân là cảnh chứa nhiều vật không có nhãn như cột, tường, chướng ngại thấp và điểm mặt đường sót đều bị gom thành box (tính là FP), đồng thời bức tường dài dễ bị vỡ thành nhiều cụm nhỏ.

DBSCAN **gộp hai vật** khi khoảng cách giữa các điểm biên của hai vật nhỏ hơn hoặc bằng `eps` (ví dụ hai xe/người đứng sát nhau hoặc vật gần tường khi `eps` lớn), và **tách một vật** khi khoảng cách giữa các điểm trên cùng vật lớn hơn `eps` (vật ở xa thưa điểm, bị che khuất một phần, hoặc `eps` quá nhỏ). Do mật độ điểm LiDAR giảm theo khoảng cách (khoảng cách giữa các tia tỉ lệ thuận với cự ly), `eps` nên **tăng dần theo khoảng cách** tới cảm biến (hoặc chia theo các vòng khoảng cách gần/trung/xa).

## 5. Stereo và ảnh thật

| SGBM (chọn trên seed 0–4) | numDisparities | blockSize | độ phủ | AbsRel | xyz_p95 (m) |
|---|---|---|---|---|---|
| seed 5–9, có kết cấu | 32 | 7 | 0.8936 | 0.0428 | 0.6714 |
| seed 5–9, không kết cấu | 32 | 7 | 0.7721 | 0.2884 | 4.7306 |

| TUM | 1 % | 5 % | 10 % |
|---|---|---|---|
| nearest: RMSE / xyz_p95 | 0.1455 / 0.1416 | 0.0914 / 0.0536 | 0.0715 / 0.0329 |
| linear: RMSE / xyz_p95 | 0.1268 / 0.2621 | 0.0811 / 0.1178 | 0.0639 / 0.0718 |

Vì sao ảnh không kết cấu hỏng? Vì sao RMSE và p95 xếp hạng `nearest`/`linear` ngược nhau, và robot nên tin chỉ số nào?

Ảnh không kết cấu khiến SGBM hỏng nặng (AbsRel tăng từ `0.0428` lên `0.2884`, `xyz_p95` vọt từ `0.6714` m lên `4.7306` m) vì thuật toán so khớp khối (block matching) dựa vào sự biến thiên cường độ sáng theo hàng ngang; trên vùng màu phẳng đồng nhất, các khối ảnh giống hệt nhau nên không thể xác định đúng disparity.

Trên tập TUM, `linear` có RMSE thấp hơn `nearest` ở cả 3 mức mật độ vì phép nội suy tuyến tính làm mịn sai số trên các bề mặt phẳng liên tục. Tuy nhiên, `xyz_p95` của `linear` lại cao gấp đôi `nearest` (`0.2621` vs `0.1416` m ở 1 %; `0.0718` vs `0.0329` m ở 10 %) vì nội suy tuyến tính bắc cầu qua biên vật thể, tạo ra các điểm "bay" giả nằm lơ lửng giữa tiền cảnh và hậu cảnh. Robot tránh va chạm nên tin **`xyz_p95`** hơn RMSE vì va chạm thường xảy ra tại mép vật và các điểm sai số lớn nhất ở phần đuôi phân phối.

## 6. Đề xuất và rủi ro

| Thiết lập | threshold | eps | P | R | F1 | low lost |
|---|---|---|---|---|---|---|
| mặc định, seed 5–9 | 0.15 | 0.6 | 0.1937 | 0.8043 | 0.3122 | 0.4547 |
| chọn trên seed 0–4, báo trên seed 5–9 | 0.3 | 0.8 | 0.4933 | 0.8043 | 0.6116 | 0.9237 |

Lý do chọn, và một rủi ro khi chuyển sang dữ liệu thật.

Thiết lập `(threshold=0.3, eps=0.8)` đạt F1 cao nhất trên tập tuning seed 0–4 (`0.5220`) và trên tập giữ lại seed 5–9 tăng F1 từ `0.3122` lên `0.6116` (Precision tăng từ `0.1937` lên `0.4933` nhờ giảm số box vụn) trong khi vẫn giữ nguyên Recall `0.8043`. Tuy nhiên, bảng cũng cho thấy rủi ro lớn của thiết lập này là `low_obstacle_points_lost` lên tới `0.9237` (mất 92.4 % điểm của chướng ngại thấp); vì vậy khi triển khai thực tế để tránh vật thấp, cần giữ `threshold` ở mức `0.10–0.15` m hoặc thay RANSAC một mặt phẳng bằng thuật toán tách mặt đường theo vùng như Patchwork++.

Một rủi ro khi chuyển sang dữ liệu thật (KITTI hoặc VinFast) là mặt đường ngoài thực tế thường có độ dốc thay đổi, gồ ghề hoặc vỉa hè khiến một mặt phẳng RANSAC toàn cục dễ cắt nhầm vật cản hoặc bỏ sót mặt đường; ngoài ra box thẳng trục (`yaw = 0`) cũng cho IoU thấp với các xe đỗ xoay góc.

## Bonus (nếu làm)

**Hướng A · Mô hình depth thật (Depth Anything V2) trên ảnh MuJoCo (`seed = 0`):**

| Mô hình (`results/depth_hf*.json`) | Cách căn tốt nhất | AbsRel (`none`) | AbsRel (căn) | RMSE (m) | δ1 | `xyz_median_m` / `xyz_p95_m` |
|---|---|---|---|---|---|---|
| `Depth-Anything-V2-Small-hf` (relative) | `lsq_disparity` | 1.0694 | 0.0661 | 0.4379 | 0.9979 | 0.2911 / 0.9946 |
| `Depth-Anything-V2-Metric-Indoor-Small-hf` (metric) | `median` / `lsq_depth` | 0.2489 | 0.1267 / 0.1394 | 1.1110 / 0.6602 | 0.7056 / 0.8833 | 0.6137 / 1.1020 |

- **So sánh và giải thích:** Bản relative (`Depth-Anything-V2-Small-hf`) trả inverse depth nên chưa căn (`none`: AbsRel `1.0694`) hay căn sai không gian (`median`: `2.3099`, `lsq_depth`: `0.7322`) đều sai rất lớn, nhưng khi căn đúng trong không gian disparity (`lsq_disparity`) thì AbsRel giảm mạnh xuống `0.0661` (`δ1 = 0.9979`, `xyz_p95 = 0.9946` m), gần tiệm cận predictor giả lập `relative` (`0.0397`). Ngược lại, bản `Metric-Indoor` xuất trực tiếp depth theo mét nên ngay ở hàng `none` đã đạt AbsRel `0.2489` (dùng được ngay khi không có GT), và phù hợp với `median` (`0.1267`) hoặc `lsq_depth` (`0.1394`) hơn là `lsq_disparity` (`0.1625`). Tuy nhiên do ảnh MuJoCo chỉ có màu phẳng không kết cấu (domain gap so với ảnh thật), sai số của mô hình metric vẫn cao hơn predictor giả lập `noisy`.

## Dùng AI

Có sử dụng trợ lý AI để hỗ trợ viết code hoàn thiện 9 TODO trong `src/robot/perc3d/`, chạy kiểm thử (`test_todos.py`, `verify.py`) và tổng hợp số liệu từ `results.json` và `results/*.csv` vào báo cáo.
