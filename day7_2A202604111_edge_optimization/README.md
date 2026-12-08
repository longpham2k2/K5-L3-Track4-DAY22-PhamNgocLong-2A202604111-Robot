# Day 07 · Đề tài 04: Edge Optimization 3D

**Họ tên:** Phạm Ngọc Long · **MSSV:** `2A202604111` · **Môi trường:** macOS Apple Silicon (CPU, Python 3.15, PyTorch CPU)

---

## 1. Câu hỏi nghiên cứu

Việc giảm kích thước đầu vào (`392 -> 280 -> 196`), điều chỉnh số luồng CPU (`4 -> 1` threads) và giảm mật độ lấy mẫu point cloud (`subsample_step = 4`) khi triển khai mô hình metric depth (`Depth-Anything-V2-Metric-Indoor-Small-hf`) + back-projection dưới dạng HTTP service trên PC có giúp đạt ngân sách độ trễ **p95 <= 150 ms/request** mà vẫn giữ sai số hình học 3D chấp nhận được hay không?

---

## 2. Thiết kế

- **Dữ liệu:** 8 khung ảnh RGB-D thật từ TUM `freiburg1_xyz` (`src/robot/tum_sample/`, độ sâu 16-bit chia `5000` ra mét), tách theo thứ tự thời gian thành **3 khung `dev`** (`tum_00..tum_02`) và **5 khung `test`** (`tum_03..tum_07`), đánh giá trên ROI `0.001 < depth <= 5.0` m.
- **Biến đổi tọa độ:** Back-projection dùng ma trận nội chuẩn `K` (chuẩn OpenCV: `x` phải, `y` xuống, `z` tới trước, đơn vị mét) qua `geometry.py:xyz_from_depth` và kiểm tra phép biến đổi cứng `transform_xyz(points, T_dst_src)` trên điểm mốc đã biết.
- **Các cấu hình so sánh (Torch FP32 CPU, vì môi trường không cài sẵn `onnxruntime`/`fastapi` nên dùng Torch size/thread sweep + `http.server`):**
  1. `torch_392_t4` (baseline nặng): `size=392`, `threads=4`, point cloud đầy đủ.
  2. `torch_280_t4` (baseline chuẩn): `size=280`, `threads=4`, point cloud đầy đủ.
  3. `torch_196_t4`: `size=196`, `threads=4`, point cloud đầy đủ.
  4. `torch_280_t1_stress` (stress test 1 luồng CPU): `size=280`, `threads=1`.
  5. `torch_196_t4_fast_pc` (cải tiến): `size=196`, `threads=4`, giảm mật độ point cloud (`subsample_step=4`, giảm 16x số điểm truyền/xử lý sau khi giữ nguyên độ phân giải depth).
- **Dịch vụ HTTP cục bộ (`serve.py`):** Endpoint `GET /health` và `POST /perceive` trả về JSON gồm `frame: "camera_optical"`, `unit: "m"`, `coverage`, `point_count`, `points_sample` và `server_ms`.

---

## 3. Kết quả (tập `test`, `tum_03..tum_07`)

| Cấu hình | Size / Threads | AbsRel ↓ | RMSE (m) ↓ | `xyz_p95` (m) ↓ | p50 (ms) ↓ | p95 (ms) ↓ | Số điểm 3D | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `torch_392_t4` | 392 / 4t | 0.5355 | 0.7250 | 1.5817 | 187.5 | 189.2 | 307,141 | 815.3 |
| `torch_280_t4` | 280 / 4t | 0.7407 | 1.0259 | 2.3738 | 100.0 | 122.8 | 295,860 | 875.0 |
| `torch_196_t4` | 196 / 4t | 0.4101 | 0.5255 | 1.3239 | 52.3 | 53.5 | 307,200 | 970.6 |
| `torch_280_t1_stress` | 280 / 1t | 0.7407 | 1.0259 | 2.3738 | 128.5 | 142.7 | 295,860 | 970.6 |
| `torch_196_t4_fast_pc` | 196 / 4t (sub 4) | 0.4101 | 0.5255 | 1.3239 | **53.5** | **55.7** | **19,200** | 970.6 |

- **Benchmark dịch vụ HTTP E2E (`torch_196_t4_fast_pc`, N = 15 request sau 3 warm-up):**
  - `p50 = 60.8 ms`, `p95 = 105.3 ms`
  - **Deadline misses (> 150 ms):** `0 / 15` (`0%`)
  - **Throughput:** `14.84 req/s`
- Biểu đồ Pareto và ảnh phân tích lỗi được lưu tại `results/comparison.png` và `results/failure_cases.png` (sinh tự động khi chạy `run.py`).

---

## 4. Failure analysis

1. **Sai số metric tuyệt đối cao trên `freiburg1_xyz` (`AbsRel = 0.41–0.74`):** Checkpoint `Depth-Anything-V2-Metric-Indoor-Small-hf` được huấn luyện trên Hypersim với tiêu cự chuẩn khác với Kinect v1 của TUM, dẫn đến lệch thang đo toàn cục (scale mismatch) khi không căn chỉnh bằng điểm đo thật — đặc biệt ở cấu hình `280` (`AbsRel = 0.7407`, `xyz_p95 = 2.37 m`).
2. **Suy giảm khi giới hạn 1 luồng CPU (`torch_280_t1_stress`):** Khi giảm từ `4` xuống `1` thread, độ trễ `p95` tăng từ `122.8 ms` lên `142.7 ms` (tiệm cận ngưỡng `150 ms`).
3. **Độ trễ E2E HTTP (`p95 = 105.3 ms` so với `55.7 ms` offline):** Chi phí giải mã PNG (`cv2.imdecode`), chuyển đổi màu và truyền/serialize JSON chiếm thêm ~10–50 ms ở phần đuôi p95.

---

## 5. Ứng dụng thật & giới hạn

- **Nên dùng khi:** Cần ước lượng cấu trúc 3D thời gian thực (~15 FPS) trên CPU với ngân sách độ trễ ~100 ms cho bài toán nhận biết vật cản tương đối hoặc kết hợp với phép căn chỉnh scale từ cảm biến đo khoảng cách thưa.
- **Không được dùng khi:** Yêu cầu đo khoảng cách tuyệt đối chính xác cỡ centimet mà không có bước hiệu chuẩn scale theo camera mục tiêu, hoặc chạy trên thiết bị nhúng yếu hơn PC (không được suy diễn số đo PC thành FPS của Jetson/Raspberry Pi).

---

## Cách chạy lại

Từ thư mục gốc của repo:

```bash
# 1. Kiểm tra hình học 3D
src/robot/.venv/bin/python day7_2A202604111_edge_optimization/geometry.py

# 2. Chạy toàn bộ benchmark + HTTP E2E service + sinh CSV và biểu đồ
src/robot/.venv/bin/python day7_2A202604111_edge_optimization/run.py
```
