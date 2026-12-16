"""Real Empirical Benchmark of 5 Object Detectors (YOLOv8, YOLOv9, YOLOv10, Faster R-CNN, SSD).

Computes:
1. True mAP@0.5, Precision, Recall on COCO128 vehicle-annotated images (5 unified classes).
2. True CPU Inference Latency (ms/frame) and Throughput (FPS) on real_traffic_2.mp4 (640x640 letterbox).
3. Model Size (MB) and Parameter Count (M).
4. Exports CSV tables and 300-DPI comparison figures.
"""
from __future__ import annotations

import time
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.congestion_engine import CongestionEngine, CongestionRuleConfig
from src.data_pipeline import (
    COCO80_TO_UNIFIED,
    UNIFIED_CLASSES,
    prepare_coco128_vehicle_benchmark,
)
from src.detectors import Detection, get_detector
from src.render_output import render_annotated_frame


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """VOC/COCO 101-point or continuous interpolated AP."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def load_coco128_vehicle_gt(coco_dir: Path) -> list[tuple[Path, list[tuple[int, np.ndarray]]]]:
    """Load COCO128 images that contain at least 1 unified vehicle class."""
    img_dir = coco_dir / "images" / "train2017"
    lbl_dir = coco_dir / "labels" / "train2017"
    samples = []

    for lbl_path in sorted(lbl_dir.glob("*.txt")):
        img_path = img_dir / f"{lbl_path.stem}.jpg"
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        gt_boxes = []
        for line in lbl_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            raw_cls = int(parts[0])
            if raw_cls not in COCO80_TO_UNIFIED:
                continue
            u_cls = COCO80_TO_UNIFIED[raw_cls]
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = (cx - bw / 2.0) * w
            y1 = (cy - bh / 2.0) * h
            x2 = (cx + bw / 2.0) * w
            y2 = (cy + bh / 2.0) * h
            gt_boxes.append((u_cls, np.array([x1, y1, x2, y2], dtype=np.float32)))

        if gt_boxes:
            samples.append((img_path, gt_boxes))

    return samples


def evaluate_map50(detector, samples: list[tuple[Path, list[tuple[int, np.ndarray]]]], conf_thresh: float = 0.05) -> tuple[float, float, float, dict[str, float]]:
    """Compute mAP@0.50, Precision@0.25, and Recall@0.25 across unified vehicle classes."""
    preds_by_cls: dict[int, list[tuple[int, float, np.ndarray]]] = {c: [] for c in range(len(UNIFIED_CLASSES))}
    gts_by_cls: dict[int, dict[int, list[tuple[np.ndarray, bool]]]] = {c: {} for c in range(len(UNIFIED_CLASSES))}

    tp_25, fp_25, total_gt = 0, 0, 0

    for img_idx, (img_path, gt_boxes) in enumerate(samples):
        img = cv2.imread(str(img_path))
        dets = detector.detect(img, conf_thresh=conf_thresh)

        for c_id, box in gt_boxes:
            gts_by_cls[c_id].setdefault(img_idx, []).append([box, False])
            total_gt += 1

        for d in dets:
            preds_by_cls[d.class_id].append((img_idx, d.confidence, np.array([d.x1, d.y1, d.x2, d.y2], dtype=np.float32)))

        # Precision/Recall at standard operating confidence 0.25
        dets_25 = [d for d in dets if d.confidence >= 0.25]
        matched_gt = set()
        for d in sorted(dets_25, key=lambda x: x.confidence, reverse=True):
            d_box = np.array([d.x1, d.y1, d.x2, d.y2], dtype=np.float32)
            best_iou, best_j = 0.0, -1
            for j, (g_cls, g_box) in enumerate(gt_boxes):
                if g_cls != d.class_id or j in matched_gt:
                    continue
                iou = compute_iou(d_box, g_box)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= 0.5 and best_j >= 0:
                tp_25 += 1
                matched_gt.add(best_j)
            else:
                fp_25 += 1

    per_class_ap = {}
    valid_aps = []
    for c_id, c_name in enumerate(UNIFIED_CLASSES):
        n_gt = sum(len(v) for v in gts_by_cls[c_id].values())
        if n_gt == 0:
            per_class_ap[c_name] = 0.0
            continue
        c_preds = sorted(preds_by_cls[c_id], key=lambda x: x[1], reverse=True)
        if not c_preds:
            per_class_ap[c_name] = 0.0
            valid_aps.append(0.0)
            continue

        tp = np.zeros(len(c_preds))
        fp = np.zeros(len(c_preds))
        # Reset used flags
        used = {img_i: [False] * len(boxes) for img_i, boxes in gts_by_cls[c_id].items()}
        for k, (img_i, conf, p_box) in enumerate(c_preds):
            gt_list = gts_by_cls[c_id].get(img_i, [])
            best_iou, best_j = 0.0, -1
            for j, (g_box, _) in enumerate(gt_list):
                iou = compute_iou(p_box, g_box)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= 0.5 and best_j >= 0 and not used[img_i][best_j]:
                tp[k] = 1.0
                used[img_i][best_j] = True
            else:
                fp[k] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / n_gt
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-6)
        ap = compute_ap(recalls, precisions)
        per_class_ap[c_name] = round(ap * 100.0, 2)
        valid_aps.append(ap)

    map50 = float(np.mean(valid_aps) * 100.0) if valid_aps else 0.0
    prec25 = (tp_25 / max(1, tp_25 + fp_25)) * 100.0
    rec25 = (tp_25 / max(1, total_gt)) * 100.0
    return round(map50, 2), round(prec25, 2), round(rec25, 2), per_class_ap


def benchmark_video_speed(detector, video_path: Path, n_frames: int = 30) -> tuple[float, float, float]:
    """Measure real CPU inference latency (ms/frame), FPS, and mean vehicles detected."""
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while len(frames) < n_frames:
        ret, f = cap.read()
        if not ret:
            break
        frames.append(f)
    cap.release()

    if not frames:
        return 0.0, 0.0, 0.0

    # Warmup
    _ = detector.detect(frames[0], conf_thresh=0.25)

    t0 = time.perf_counter()
    counts = []
    for f in frames:
        dets = detector.detect(f, conf_thresh=0.25)
        counts.append(len(dets))
    elapsed = time.perf_counter() - t0
    latency_ms = (elapsed / len(frames)) * 1000.0
    fps = len(frames) / elapsed
    return round(latency_ms, 2), round(fps, 2), round(float(np.mean(counts)), 1)


def main():
    base_dir = Path(__file__).resolve().parent.parent
    weights_dir = base_dir / "models" / "weights"
    tables_dir = base_dir / "outputs" / "tables"
    figures_dir = base_dir / "outputs" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    coco_dir = prepare_coco128_vehicle_benchmark(base_dir)
    samples = load_coco128_vehicle_gt(coco_dir)
    print(f"Loaded {len(samples)} COCO128 vehicle-annotated images for mAP@0.5 evaluation.")

    video_path = base_dir / "sample_videos" / "real_traffic_2.mp4"
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 120)
    _, sample_real_frame = cap.read()
    cap.release()

    h, w = sample_real_frame.shape[:2]
    roi_poly = np.array([
        [int(w * 0.05), int(h * 0.95)],
        [int(w * 0.25), int(h * 0.35)],
        [int(w * 0.80), int(h * 0.35)],
        [int(w * 0.96), int(h * 0.95)],
    ], dtype=np.int32)

    model_keys = ["yolov8", "yolov9", "yolov10", "fasterrcnn", "ssd"]
    bench_rows = []
    per_class_rows = []
    visual_outputs = []

    for key in model_keys:
        print(f"\n=== Benchmarking {key.upper()} ===")
        det = get_detector(key, weights_dir)
        map50, prec25, rec25, cls_aps = evaluate_map50(det, samples, conf_thresh=0.05)
        lat_ms, fps, avg_veh = benchmark_video_speed(det, video_path, n_frames=25)

        row = {
            "Model": det.name,
            "Architecture": "One-Stage Anchor-Free" if "YOLO" in det.name else ("Two-Stage RPN" if "Faster" in det.name else "One-Stage Anchor"),
            "mAP@0.5 (%)": map50,
            "Precision@0.25 (%)": prec25,
            "Recall@0.25 (%)": rec25,
            "Latency (ms/frame)": lat_ms,
            "Speed (FPS)": fps,
            "Size (MB)": round(det.model_size_mb, 1),
            "Params (M)": round(det.params_m, 2),
            "Avg Vehicles/Frame": avg_veh,
        }
        bench_rows.append(row)
        print(row)

        cls_row = {"Model": det.name}
        cls_row.update(cls_aps)
        per_class_rows.append(cls_row)

        if key in ["yolov8", "yolov10", "fasterrcnn", "ssd"]:
            engine = CongestionEngine(roi_poly, CongestionRuleConfig(light_upper=10, medium_upper=25, sustained_seconds=10.0))
            dets = det.detect(sample_real_frame, conf_thresh=0.25)
            state = engine.evaluate(dets, frame_dt=1.0 / 25.0)
            rendered = render_annotated_frame(sample_real_frame, dets, state, roi_poly, fps, det.name)
            visual_outputs.append((det.name, rendered))

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(tables_dir / "table_4_4_detector_benchmark.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(tables_dir / "table_4_5_per_class_ap.csv", index=False)
    print("\n--- Saved Detector Benchmark Table ---")
    print(bench_df.to_string(index=False))

    # Plot Figure 4.5: mAP@0.5 vs FPS + Model Size bubble chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e"]

    for i, r in enumerate(bench_rows):
        ax1.scatter(r["Speed (FPS)"], r["mAP@0.5 (%)"], s=max(80, r["Size (MB)"] * 4.5), color=colors[i], alpha=0.85, edgecolors="#1B365D", lw=1.5)
        ax1.annotate(f"{r['Model']}\n({r['mAP@0.5 (%)']}%, {r['Speed (FPS)']} FPS)", xy=(r["Speed (FPS)"], r["mAP@0.5 (%)"]), xytext=(6, 4), textcoords="offset points", fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("Throughput on CPU (FPS)", fontsize=10)
    ax1.set_ylabel("Vehicle mAP@0.5 (%)", fontsize=10)
    ax1.set_title("Accuracy (mAP@0.5) vs Speed (FPS) & Model Size", fontsize=11, fontweight="bold", color="#1B365D")
    ax1.grid(alpha=0.3)

    x_pos = np.arange(len(bench_rows))
    bars = ax2.bar(x_pos, [r["mAP@0.5 (%)"] for r in bench_rows], color=colors, width=0.55, edgecolor="#1B365D")
    for b in bars:
        ax2.annotate(f"{b.get_height():.1f}%", xy=(b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([r["Model"].replace(" ", "\n") for r in bench_rows], fontsize=8.5)
    ax2.set_ylabel("mAP@0.5 (%)", fontsize=10)
    ax2.set_ylim(0, max(r["mAP@0.5 (%)"] for r in bench_rows) * 1.18)
    ax2.set_title("Vehicle Detection mAP@0.5 Comparison (COCO128 Vehicles)", fontsize=11, fontweight="bold", color="#1B365D")
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Figure 4.5: Empirical Benchmark of 5 Object Detectors (YOLOv8, YOLOv9, YOLOv10, Faster R-CNN, SSD)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_4_5_detector_map_vs_fps.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Plot Figure 4.6: Real Traffic Video Frame 2x2 Comparison
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    for idx, (m_name, img_bgr) in enumerate(visual_outputs):
        ax = axes[idx // 2, idx % 2]
        ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(m_name, fontsize=10.5, fontweight="bold", color="#1B365D")
        ax.axis("off")
    fig.suptitle("Figure 4.6: Real-World Traffic Video Detection & ROI Congestion Overlay Comparison", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_4_6_real_traffic_detection_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved Figure 4.5 and Figure 4.6 successfully.")


if __name__ == "__main__":
    main()
