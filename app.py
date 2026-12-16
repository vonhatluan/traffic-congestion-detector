"""Interactive Streamlit Web App for 4-Step Vision-Based Traffic Congestion Detection.

Pipeline:
- Step 1 (Input): Real CCTV traffic video (upload .mp4/.avi or sample) + 640x640 letterbox normalization.
- Step 2 (Perception): Modular Object Detector (YOLOv8, YOLOv9, YOLOv10, Faster R-CNN, SSD).
- Step 3 (Reasoning): Polygon ROI filtering + Vehicle Count / PCU load + Temporal Persistence (>10s).
- Step 4 (Output): Annotated video overlay (Green/Yellow/Red), live metrics, and mAP/FPS benchmark.
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.congestion_engine import CongestionEngine, CongestionRuleConfig
from src.data_pipeline import DEFAULT_PCU_WEIGHTS, UNIFIED_CLASSES
from src.detectors import get_detector
from src.render_output import render_annotated_frame

st.set_page_config(
    page_title="Phát Hiện Ùn Tắc Giao Thông — Thị Giác Máy Tính",
    page_icon="🚦",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "models" / "weights"
VIDEOS_DIR = BASE_DIR / "sample_videos"
TABLES_DIR = BASE_DIR / "outputs" / "tables"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"


@st.cache_resource
def load_cached_detector(model_key: str):
    return get_detector(model_key, WEIGHTS_DIR)


def get_default_roi(width: int, height: int) -> np.ndarray:
    return np.array([
        [int(width * 0.05), int(height * 0.95)],
        [int(width * 0.25), int(height * 0.35)],
        [int(width * 0.80), int(height * 0.35)],
        [int(width * 0.96), int(height * 0.95)],
    ], dtype=np.int32)


def main():
    st.title("🚦 Hệ Thống Phát Hiện Ùn Tắc Giao Thông Qua Video Thực Tế (4 Bước)")
    st.caption(
        "Kiến trúc Mô-đun: Bước 1 (Chuẩn hóa 640×640) → Bước 2 (YOLOv8/v9/v10, Faster R-CNN, SSD) → Bước 3 (ROI + PCU + Lọc thời gian) → Bước 4 (Cảnh báo & Benchmark)"
    )

    with st.sidebar:
        st.header("⚙️ Cấu Hình Pipeline 4 Bước")

        # Step 1: Video Input
        st.subheader("Bước 1: Đầu vào Video Thực tế")
        uploaded_file = st.file_uploader("Tải lên video giao thông (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
        sample_files = sorted([p.name for p in VIDEOS_DIR.glob("*.mp4")])
        default_idx = sample_files.index("real_traffic_2.mp4") if "real_traffic_2.mp4" in sample_files else 0
        selected_sample = st.selectbox("Hoặc chọn video mẫu có sẵn", options=sample_files, index=default_idx)

        # Step 2: Detector Selection
        st.subheader("Bước 2: Mô hình Nhận diện (AI)")
        detector_choice = st.selectbox(
            "Chọn mô hình Object Detection",
            options=[
                "YOLOv8n",
                "YOLOv9t",
                "YOLOv10n (NMS-Free)",
                "Faster R-CNN (MV3-FPN)",
                "SSD (SSDLite-MV3)",
            ],
            index=2,  # YOLOv10n default
        )
        conf_thresh = st.slider("Ngưỡng tin cậy (Confidence)", 0.15, 0.75, 0.25, 0.05)

        # Step 3: Congestion Rule Config
        st.subheader("Bước 3: Luật Đánh giá Ùn tắc (ROI)")
        metric_mode = st.radio("Đơn vị đo tải trọng", options=["Số lượng xe thuần (Vehicles)", "Quy đổi xe tương đương (PCU)"], index=0)
        use_pcu = "PCU" in metric_mode
        light_upper = st.number_input("Ngưỡng Thông thoáng (< X)", min_value=3, max_value=20, value=10, step=1)
        medium_upper = st.number_input("Ngưỡng Đông đúc (≤ Y)", min_value=12, max_value=60, value=25, step=1)
        sustained_sec = st.slider("Thời gian duy trì xác nhận ùn tắc (giây)", 5.0, 20.0, 10.0, 1.0)

        st.divider()
        st.subheader("Vùng Đa giác Mặt đường (ROI %)")
        roi_top_y = st.slider("Đỉnh trên ROI (% chiều cao)", 15, 60, 35, 5)
        roi_bot_y = st.slider("Đáy dưới ROI (% chiều cao)", 70, 99, 95, 1)
        roi_top_x1 = st.slider("Góc trên trái (% chiều rộng)", 5, 45, 25, 5)
        roi_top_x2 = st.slider("Góc trên phải (% chiều rộng)", 55, 95, 80, 5)

    # Resolve video path
    if uploaded_file is not None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(uploaded_file.read())
        tmp.close()
        video_path = Path(tmp.name)
        video_label = uploaded_file.name
    else:
        video_path = VIDEOS_DIR / selected_sample
        video_label = selected_sample

    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    roi_poly = np.array([
        [int(width * 0.05), int(height * roi_bot_y / 100.0)],
        [int(width * roi_top_x1 / 100.0), int(height * roi_top_y / 100.0)],
        [int(width * roi_top_x2 / 100.0), int(height * roi_top_y / 100.0)],
        [int(width * 0.96), int(height * roi_bot_y / 100.0)],
    ], dtype=np.int32)

    detector = load_cached_detector(detector_choice)
    rule_cfg = CongestionRuleConfig(
        light_upper=float(light_upper),
        medium_upper=float(medium_upper),
        sustained_seconds=float(sustained_sec),
        use_pcu=use_pcu,
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "🎥 1. Kiểm Tra Khung Hình & ROI",
        "⚡ 2. Chạy Xử Lý Video Thời Gian Thực",
        "🏆 3. Bảng Đối Sánh mAP & FPS (5 Mô Hình)",
        "📚 4. Chi Tiết Bộ Dữ Liệu & Nhãn Hợp Nhất",
    ])

    with tab1:
        st.subheader(f"Phân tích Khung hình trên `{video_label}` ({width}×{height}, {orig_fps:.1f} FPS, {total_frames} frames)")
        frame_idx = st.slider("Chọn khung hình (Frame Index)", 0, max(1, total_frames - 1), min(100, max(0, total_frames - 1)), 1)

        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame_bgr = cap.read()
        cap.release()

        if ret:
            t0 = time.perf_counter()
            dets = detector.detect(frame_bgr, conf_thresh=conf_thresh)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            fps_now = 1000.0 / max(1.0, dt_ms)

            engine = CongestionEngine(roi_poly, rule_cfg)
            state = engine.evaluate(dets, frame_dt=1.0 / orig_fps)
            rendered = render_annotated_frame(frame_bgr, dets, state, roi_poly, fps_now, detector.name, sustained_sec)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Trạng thái ROI", state.status, f"Ngưỡng: <{light_upper} / ≤{medium_upper}")
            k2.metric("Số xe trong ROI", f"{state.count_in_roi} xe", f"Toàn khung: {state.total_detected} xe")
            k3.metric("Tải trọng PCU", f"{state.pcu_in_roi:.1f} PCU", "Quy đổi trọng số xe")
            k4.metric("Tốc độ xử lý", f"{fps_now:.1f} FPS", f"{dt_ms:.1f} ms/frame")

            st.image(cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB), width="stretch")

            cls_df = pd.DataFrame([
                {"Loại phương tiện": c, "Số lượng trong ROI": state.class_counts[c], "Hệ số PCU": DEFAULT_PCU_WEIGHTS[c]}
                for c in UNIFIED_CLASSES
            ])
            st.dataframe(cls_df, width="stretch", hide_index=True)

    with tab2:
        st.subheader("Xử Lý Chuỗi Video & Kích Hoạt Bộ Lọc Thời Gian Chống Báo Động Giả")
        max_sec = max(2, int(total_frames / orig_fps))
        process_sec = st.slider("Thời lượng trích xuất chạy thử (giây)", 2, min(60, max_sec), min(15, max_sec), 1)
        frame_stride = st.selectbox("Bước nhảy khung hình (Frame Stride)", options=[1, 2, 3, 5], index=1, help="Stride=2 xử lý nhanh gấp đôi mà vẫn giữ chính xác bộ đếm thời gian.")

        if st.button("🚀 Bắt Đầu Chạy Pipeline 4 Bước Trên Video", type="primary"):
            engine = CongestionEngine(roi_poly, rule_cfg)
            cap = cv2.VideoCapture(str(video_path))
            out_video_path = BASE_DIR / "outputs" / "annotated_output.mp4"
            out_video_path.parent.mkdir(parents=True, exist_ok=True)

            target_frames = min(total_frames, int(process_sec * orig_fps))
            out_fps = orig_fps / frame_stride
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_video_path), fourcc, out_fps, (width, height))

            prog = st.progress(0.0, text="Đang chạy nhận diện AI và kiểm tra luật ROI...")
            timeline_rows = []
            preview_placeholder = st.empty()

            idx = 0
            while idx < target_frames:
                ret, frame_bgr = cap.read()
                if not ret:
                    break
                if idx % frame_stride == 0:
                    t0 = time.perf_counter()
                    dets = detector.detect(frame_bgr, conf_thresh=conf_thresh)
                    fps_cur = 1.0 / max(1e-4, time.perf_counter() - t0)

                    state = engine.evaluate(dets, frame_dt=frame_stride / orig_fps)
                    rendered = render_annotated_frame(frame_bgr, dets, state, roi_poly, fps_cur, detector.name, sustained_sec)
                    writer.write(rendered)

                    timeline_rows.append({
                        "Thời gian (s)": round(idx / orig_fps, 2),
                        "Số xe ROI": state.count_in_roi,
                        "PCU ROI": state.pcu_in_roi,
                        "Trạng thái": state.status,
                        "Bộ đếm duy trì (s)": state.sustained_sec,
                        "FPS": round(fps_cur, 1),
                    })
                    if len(timeline_rows) % 5 == 0:
                        preview_placeholder.image(cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB), caption=f"Thời điểm {idx/orig_fps:.1f}s — {state.status}", width="stretch")
                idx += 1
                prog.progress(min(1.0, idx / max(1, target_frames)), text=f"Đang xử lý frame {idx}/{target_frames}...")

            cap.release()
            writer.release()
            prog.empty()

            tl_df = pd.DataFrame(timeline_rows)
            if not tl_df.empty:
                st.success(f"Hoàn tất xử lý {len(tl_df)} khung hình! Tốc độ TB: {tl_df['FPS'].mean():.1f} FPS.")
                fig_tl = px.line(tl_df, x="Thời gian (s)", y=["Số xe ROI", "PCU ROI"], title="Biến thiên Mật độ xe & PCU trong vùng ROI theo thời gian")
                fig_tl.add_hline(y=light_upper, line_dash="dot", line_color="green", annotation_text="Ngưỡng Thông thoáng")
                fig_tl.add_hline(y=medium_upper, line_dash="dash", line_color="red", annotation_text="Ngưỡng Cảnh báo Ùn tắc")
                st.plotly_chart(fig_tl, width="stretch")
                st.dataframe(tl_df, width="stretch", hide_index=True)

                with open(out_video_path, "rb") as vf:
                    st.download_button("⬇️ Tải Video Kết Quả Đã Gắn Nhãn (.MP4)", data=vf.read(), file_name="traffic_congestion_output.mp4", mime="video/mp4")

    with tab3:
        st.subheader("Bảng Đối Sánh Kỹ Thuật 5 Mô Hình (YOLOv8, YOLOv9, YOLOv10, Faster R-CNN, SSD)")
        bench_path = TABLES_DIR / "table_4_4_detector_benchmark.csv"
        ap_path = TABLES_DIR / "table_4_5_per_class_ap.csv"
        if bench_path.exists():
            st.dataframe(pd.read_csv(bench_path), width="stretch", hide_index=True)
        else:
            st.info("Chạy `python -m src.benchmark_detectors` để sinh bảng đối sánh 5 mô hình.")

        if ap_path.exists():
            st.markdown("**Độ chính xác chi tiết theo từng loại phương tiện (AP@0.5 %)**")
            st.dataframe(pd.read_csv(ap_path), width="stretch", hide_index=True)

        fig_45 = FIGURES_DIR / "fig_4_5_detector_map_vs_fps.png"
        if fig_45.exists():
            st.image(str(fig_45), caption="Biểu đồ đánh đổi Độ chính xác (mAP@0.5) vs Tốc độ (FPS)", width="stretch")

    with tab4:
        st.subheader("Nguồn Gốc Bộ Dữ Liệu & Bảng Ánh Xạ Nhãn Hợp Nhất (640×640)")
        ds_meta = pd.DataFrame([
            {"Bộ dữ liệu": "COCO Traffic (COCO128 / Val2017)", "Nguồn gốc": "Microsoft / COCO Consortium (cocodataset.org)", "Góc nhìn": "Tổng quát, ngang tầm mắt", "Nhãn xe gốc": "bicycle, car, motorcycle, bus, truck", "Vai trò": "Tập nền học đặc trưng xe & đo mAP@0.5"},
            {"Bộ dữ liệu": "UA-DETRAC", "Nguồn gốc": "University at Albany, SUNY (detrac-db.rit.albany.edu)", "Góc nhìn": "Camera CCTV trên cao nhìn xuống", "Nhãn xe gốc": "car, bus, van, others (4 lớp)", "Vai trò": "Chuẩn hóa góc nhìn CCTV & che khuất"},
            {"Bộ dữ liệu": "BDD100K", "Nguồn gốc": "UC Berkeley DeepDrive (bdd-data.berkeley.edu)", "Góc nhìn": "Dashcam góc nhìn thứ nhất", "Nhãn xe gốc": "car, truck, bus, motorcycle, bicycle", "Vai trò": "Đa dạng thời tiết (mưa, đêm, sương mù)"},
            {"Bộ dữ liệu": "TRANCOS", "Nguồn gốc": "GRAM Lab, Univ. of Alcalá, Tây Ban Nha", "Góc nhìn": "Highway CCTV đường cao tốc", "Nhãn xe gốc": "vehicle (dot annotation + ROI mask)", "Vai trò": "Kiểm chứng đếm xe khi kẹt cứng (GAME)"},
            {"Bộ dữ liệu": "Video Giao thông Thực tế", "Nguồn gốc": "DeGirum PySDKExamples (GitHub) / User Upload", "Góc nhìn": "CCTV đường cao tốc & đô thị (.mp4)", "Nhãn xe gốc": "Luồng video liên tục 25–30 FPS", "Vai trò": "Kiểm thử FPS, ROI & bộ đếm thời gian"},
        ])
        st.dataframe(ds_meta, width="stretch", hide_index=True)

        pcu_df = pd.DataFrame([
            {"ID": idx, "Nhãn hợp nhất": name, "Hệ số PCU mặc định": DEFAULT_PCU_WEIGHTS[name]}
            for idx, name in enumerate(UNIFIED_CLASSES)
        ])
        st.markdown("**5 Nhãn Hợp Nhất & Hệ Số Quy Đổi PCU**")
        st.dataframe(pcu_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
