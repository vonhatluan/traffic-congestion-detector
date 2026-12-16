# Traffic Congestion Detection Using Computer Vision

Hệ thống phát hiện ùn tắc giao thông qua video camera giám sát (CCTV) theo kiến trúc mô-đun 4 bước:
1. **Bước 1 – Dữ liệu (Input):** Tiếp nhận video giao thông thực tế (`.mp4`, `.avi`, `.mov`) và chuẩn hóa khung hình về kích thước `640×640` (letterbox) với 5 nhóm phương tiện hợp nhất (`bicycle`, `motorcycle`, `car`, `bus`, `truck`).
2. **Bước 2 – Nhận diện (Perception):** Hỗ trợ thay thế linh hoạt 5 mô hình Object Detection: **YOLOv8n**, **YOLOv9t**, **YOLOv10n (NMS-Free)**, **Faster R-CNN**, và **SSD**.
3. **Bước 3 – Đánh giá ùn tắc (Reasoning Engine):** Lọc phương tiện trong vùng đa giác lòng đường (**ROI**), tính số lượng xe hoặc tải trọng quy đổi **PCU**, kết hợp bộ lọc duy trì theo thời gian (`< 10`: Thông thoáng, `10–25`: Đông đúc, `> 25` liên tục `> 10s`: Ùn tắc).
4. **Bước 4 – Hiển thị & Đối sánh (Output):** Vẽ khung xe, nhãn trạng thái (Xanh / Vàng / Đỏ) lên video và xuất bảng đối sánh `mAP@0.5`, `FPS`, kích thước mô hình.

## Cấu trúc thư mục
- `src/data_pipeline.py`: Chuẩn hóa `640×640` letterbox, ánh xạ nhãn (`COCO`, `UA-DETRAC`, `BDD100K`, `TRANCOS`) và nạp tập kiểm thử `COCO128`.
- `src/detectors.py`: Giao diện `BaseVehicleDetector` cho `YOLOv8`, `YOLOv9`, `YOLOv10`, `Faster R-CNN`, `SSD`.
- `src/congestion_engine.py`: Bộ suy luận vùng ROI, quy đổi PCU và bộ lọc thời gian chống báo động giả.
- `src/render_output.py`: Vẽ bounding box, đa giác ROI, HUD thông số và cảnh báo ùn tắc lên video.
- `src/benchmark_detectors.py`: Chạy benchmark thực nghiệm 5 mô hình (`mAP@0.5`, `FPS`, `Size MB`) và xuất biểu đồ.
- `sample_videos/`: Chứa các video camera giao thông thực tế (`real_traffic_1.mp4`, `real_traffic_2.mp4`, `real_traffic_hd.mp4`).
- `app.py`: Giao diện Web Dashboard tương tác bằng **Streamlit**.

## Hướng dẫn cài đặt và chạy
```bash
# 1. Clone repository và di chuyển vào thư mục dự án
git clone https://github.com/vonhatluan/traffic-congestion-detector.git
cd traffic-congestion-detector

# 2. Cài đặt thư viện phụ thuộc
pip install -r requirements.txt
pip install ultralytics

# 3. Chạy thực nghiệm đối sánh 5 mô hình (tùy chọn)
python -m src.benchmark_detectors

# 4. Khởi chạy giao diện Web Dashboard
streamlit run app.py
```
