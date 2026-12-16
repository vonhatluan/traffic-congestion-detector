"""Step 4: Output Renderer — Draws Vehicle Bounding Boxes, ROI Polygon, HUD Metrics, and Congestion Alert."""
from __future__ import annotations

import cv2
import numpy as np

from src.congestion_engine import CongestionState
from src.detectors import Detection

CLASS_COLORS_BGR = {
    "bicycle": (255, 190, 0),
    "motorcycle": (0, 215, 255),
    "car": (0, 255, 128),
    "bus": (255, 100, 100),
    "truck": (180, 105, 255),
}


def render_annotated_frame(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    state: CongestionState,
    roi_polygon: np.ndarray,
    fps: float,
    model_name: str,
    sustained_target: float = 10.0,
) -> np.ndarray:
    """Draw ROI polygon (Green/Yellow/Red), vehicle bounding boxes, and live HUD metrics."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    # 1. Translucent ROI fill + thick colored border
    overlay = out.copy()
    cv2.fillPoly(overlay, [roi_polygon.astype(np.int32)], state.color_bgr)
    cv2.addWeighted(overlay, 0.16, out, 0.84, 0, out)
    cv2.polylines(out, [roi_polygon.astype(np.int32)], isClosed=True, color=state.color_bgr, thickness=3)

    # 2. Draw detections
    for det, in_roi in zip(detections, state.in_roi_flags):
        x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
        bx, by = int((det.x1 + det.x2) / 2.0), int(det.y2)

        if in_roi:
            color = CLASS_COLORS_BGR.get(det.class_name, (0, 255, 0))
            thickness = 2
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
            cv2.circle(out, (bx, by), 4, state.color_bgr, -1)
            label = f"{det.class_name} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(out, label, (x1 + 3, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 15, 15), 1, cv2.LINE_AA)
        else:
            # Outside ROI: dimmed gray thin box so user sees ROI filtering works
            cv2.rectangle(out, (x1, y1), (x2, y2), (140, 140, 140), 1)
            cv2.circle(out, (bx, by), 2, (140, 140, 140), -1)

    # 3. Top-left HUD Panel
    hud_w = min(w - 20, 410)
    hud_h = 128
    hud_overlay = out.copy()
    cv2.rectangle(hud_overlay, (10, 10), (10 + hud_w, 10 + hud_h), (20, 24, 32), -1)
    cv2.addWeighted(hud_overlay, 0.78, out, 0.22, 0, out)
    cv2.rectangle(out, (10, 10), (10 + hud_w, 10 + hud_h), state.color_bgr, 2)

    status_ascii = (
        "THONG THOANG (XANH)" if state.status_code == "GREEN"
        else ("UN TAC NGHIEM TRONG (DO)" if state.status_code == "RED" else "DONG DUC (VANG)")
    )
    cv2.putText(out, f"Model: {model_name} | FPS: {fps:.1f}", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 240, 245), 1, cv2.LINE_AA)
    cv2.putText(out, f"Status: {status_ascii}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.62, state.color_bgr, 2, cv2.LINE_AA)
    cv2.putText(out, f"Vehicles in ROI: {state.count_in_roi} (All: {state.total_detected}) | PCU: {state.pcu_in_roi:.1f}", (20, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (220, 230, 240), 1, cv2.LINE_AA)
    cv2.putText(out, f"Rule Timer (>25): {state.sustained_sec:.1f}s / {sustained_target:.0f}s", (20, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (190, 200, 210), 1, cv2.LINE_AA)

    # 4. Prominent Congestion Warning Banner when Rule Triggers
    if state.is_alarm:
        banner_w = 430
        bx1 = max(10, (w - banner_w) // 2)
        cv2.rectangle(out, (bx1, h - 56), (bx1 + banner_w, h - 12), (0, 0, 213), -1)
        cv2.rectangle(out, (bx1, h - 56), (bx1 + banner_w, h - 12), (255, 255, 255), 2)
        cv2.putText(
            out,
            "CANH BAO: DANG UN TAC GIAO THONG!",
            (bx1 + 18, h - 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return out
