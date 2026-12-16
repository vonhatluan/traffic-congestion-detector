"""Step 3: Reasoning Block (ROI Filtering, PCU Traffic Load, Temporal Persistence Rule Engine)."""
from __future__ import annotations

from dataclasses import dataclass, field
import cv2
import numpy as np

from src.data_pipeline import DEFAULT_PCU_WEIGHTS, UNIFIED_CLASSES
from src.detectors import Detection


@dataclass
class CongestionRuleConfig:
    """Configurable traffic congestion rule parameters."""
    light_upper: float = 10.0         # < 10 -> Thông thoáng (Xanh)
    medium_upper: float = 25.0        # 10..25 -> Đông đúc (Vàng); > 25 -> Kẹt (Đỏ)
    sustained_seconds: float = 10.0   # > 10s (10-15s) sustained > 25 triggers congestion alarm
    use_pcu: bool = False             # False = raw vehicle count; True = PCU weighted load
    pcu_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_PCU_WEIGHTS))


@dataclass
class CongestionState:
    """Output state from Step 3 Reasoning Block for a single frame."""
    status: str                       # "Thông thoáng" | "Đông đúc" | "Ùn tắc"
    status_code: str                  # "GREEN" | "YELLOW" | "RED"
    color_bgr: tuple[int, int, int]
    color_hex: str
    count_in_roi: int
    total_detected: int
    pcu_in_roi: float
    active_load: float
    class_counts: dict[str, int]
    sustained_sec: float
    is_alarm: bool
    in_roi_flags: list[bool]


class CongestionEngine:
    """Decoupled traffic congestion reasoning engine with Polygon ROI and Temporal Persistence."""

    def __init__(self, roi_polygon: np.ndarray, config: CongestionRuleConfig | None = None):
        self.roi_polygon = roi_polygon.astype(np.int32)
        self.config = config or CongestionRuleConfig()
        self.sustained_high_sec = 0.0

    def reset(self) -> None:
        self.sustained_high_sec = 0.0

    def update_roi(self, roi_polygon: np.ndarray) -> None:
        self.roi_polygon = roi_polygon.astype(np.int32)

    def evaluate(self, detections: list[Detection], frame_dt: float = 1.0 / 25.0) -> CongestionState:
        """Filter detections inside ROI, compute vehicle count & PCU, and update temporal timer."""
        in_roi_flags: list[bool] = []
        class_counts: dict[str, int] = {c: 0 for c in UNIFIED_CLASSES}
        pcu_in_roi = 0.0
        count_in_roi = 0

        for det in detections:
            bx, by = det.bottom_center
            inside = cv2.pointPolygonTest(self.roi_polygon, (float(bx), float(by)), False) >= 0
            in_roi_flags.append(inside)
            if inside:
                count_in_roi += 1
                class_counts[det.class_name] = class_counts.get(det.class_name, 0) + 1
                pcu_in_roi += self.config.pcu_weights.get(det.class_name, 1.0)

        active_load = pcu_in_roi if self.config.use_pcu else float(count_in_roi)

        # Temporal persistence filter (anti-false-alarm)
        if active_load > self.config.medium_upper:
            self.sustained_high_sec += frame_dt
        else:
            # Decay smoothly or reset when traffic clears below threshold
            self.sustained_high_sec = max(0.0, self.sustained_high_sec - 2.0 * frame_dt)

        if active_load < self.config.light_upper:
            status = "Thông thoáng"
            status_code = "GREEN"
            color_bgr = (83, 200, 0)      # #00C853
            color_hex = "#00C853"
            is_alarm = False
        elif active_load <= self.config.medium_upper:
            status = "Đông đúc"
            status_code = "YELLOW"
            color_bgr = (0, 179, 255)     # #FFB300
            color_hex = "#FFB300"
            is_alarm = False
        else:
            # > 25 vehicles: confirm congestion only if sustained > threshold seconds
            if self.sustained_high_sec >= self.config.sustained_seconds:
                status = "Ùn tắc"
                status_code = "RED"
                color_bgr = (0, 0, 213)   # #D50000
                color_hex = "#D50000"
                is_alarm = True
            else:
                status = "Đông đúc (Đang theo dõi)"
                status_code = "YELLOW"
                color_bgr = (0, 140, 255)
                color_hex = "#FF8C00"
                is_alarm = False

        return CongestionState(
            status=status,
            status_code=status_code,
            color_bgr=color_bgr,
            color_hex=color_hex,
            count_in_roi=count_in_roi,
            total_detected=len(detections),
            pcu_in_roi=round(pcu_in_roi, 2),
            active_load=round(active_load, 2),
            class_counts=class_counts,
            sustained_sec=round(self.sustained_high_sec, 1),
            is_alarm=is_alarm,
            in_roi_flags=in_roi_flags,
        )
