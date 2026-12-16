"""Step 2: Modular Perception Block (Vehicle Detection).

Unified BaseVehicleDetector interface supporting 5 architectures:
1. YOLOv8 (yolov8n.pt)
2. YOLOv9 (yolov9t.pt)
3. YOLOv10 (yolov10n.pt — NMS-free)
4. Faster R-CNN (fasterrcnn_mobilenet_v3_large_fpn / fasterrcnn_resnet50_fpn_v2)
5. SSD (ssdlite320_mobilenet_v3_large / ssd300_vgg16)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
import torch
import torchvision.models.detection as tv_det
from ultralytics import YOLO

from src.data_pipeline import (
    COCO80_TO_UNIFIED,
    COCO91_TO_UNIFIED,
    UNIFIED_CLASSES,
    letterbox_640,
    scale_boxes_from_640,
)


@dataclass
class Detection:
    """Standardized vehicle detection output."""
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    class_name: str
    confidence: float

    @property
    def bottom_center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, self.y2)


class BaseVehicleDetector(ABC):
    """Abstract interface for interchangeable vehicle detectors."""

    name: str
    model_size_mb: float
    params_m: float

    @abstractmethod
    def detect(self, frame_bgr: np.ndarray, conf_thresh: float = 0.25) -> list[Detection]:
        """Run inference on a BGR frame and return detections in original frame coordinates."""


class YOLODetector(BaseVehicleDetector):
    """Ultralytics YOLO detector supporting YOLOv8, YOLOv9, and YOLOv10."""

    def __init__(self, model_name: str, weights_path: Path):
        self.name = model_name
        self.model = YOLO(str(weights_path))
        self.model_size_mb = weights_path.stat().st_size / (1024 * 1024) if weights_path.exists() else 0.0
        self.params_m = sum(p.numel() for p in self.model.model.parameters()) / 1e6

    def detect(self, frame_bgr: np.ndarray, conf_thresh: float = 0.25) -> list[Detection]:
        img_640, ratio, pad = letterbox_640(frame_bgr, (640, 640))
        results = self.model.predict(
            img_640,
            imgsz=640,
            conf=conf_thresh,
            classes=list(COCO80_TO_UNIFIED.keys()),
            verbose=False,
        )
        detections: list[Detection] = []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return detections

        boxes = results[0].boxes
        xyxy_640 = boxes.xyxy.cpu().numpy()
        xyxy_orig = scale_boxes_from_640(xyxy_640, frame_bgr.shape[:2], ratio, pad)
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()

        for box, raw_cls, conf in zip(xyxy_orig, cls_ids, confs):
            if raw_cls in COCO80_TO_UNIFIED:
                u_id = COCO80_TO_UNIFIED[raw_cls]
                detections.append(
                    Detection(
                        x1=float(box[0]),
                        y1=float(box[1]),
                        x2=float(box[2]),
                        y2=float(box[3]),
                        class_id=u_id,
                        class_name=UNIFIED_CLASSES[u_id],
                        confidence=float(conf),
                    )
                )
        return detections


class TorchvisionDetector(BaseVehicleDetector):
    """Torchvision detector supporting Faster R-CNN and SSD architectures."""

    def __init__(self, model_name: str, arch: str = "fasterrcnn"):
        self.name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if arch == "fasterrcnn":
            weights = tv_det.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
            self.model = tv_det.fasterrcnn_mobilenet_v3_large_fpn(weights=weights).to(self.device).eval()
            self.model_size_mb = 74.2
        elif arch == "fasterrcnn_r50":
            weights = tv_det.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
            self.model = tv_det.fasterrcnn_resnet50_fpn_v2(weights=weights).to(self.device).eval()
            self.model_size_mb = 167.1
        elif arch == "ssd300":
            weights = tv_det.SSD300_VGG16_Weights.DEFAULT
            self.model = tv_det.ssd300_vgg16(weights=weights).to(self.device).eval()
            self.model_size_mb = 136.0
        else:  # ssdlite
            weights = tv_det.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
            self.model = tv_det.ssdlite320_mobilenet_v3_large(weights=weights).to(self.device).eval()
            self.model_size_mb = 13.4

        self.params_m = sum(p.numel() for p in self.model.parameters()) / 1e6

    def detect(self, frame_bgr: np.ndarray, conf_thresh: float = 0.25) -> list[Detection]:
        img_640, ratio, pad = letterbox_640(frame_bgr, (640, 640))
        img_rgb = cv2.cvtColor(img_640, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255.0).to(self.device)

        with torch.no_grad():
            outputs = self.model([tensor])[0]

        boxes_640 = outputs["boxes"].cpu().numpy()
        labels = outputs["labels"].cpu().numpy().astype(int)
        scores = outputs["scores"].cpu().numpy()

        keep = scores >= conf_thresh
        boxes_640 = boxes_640[keep]
        labels = labels[keep]
        scores = scores[keep]

        if len(boxes_640) == 0:
            return []

        boxes_orig = scale_boxes_from_640(boxes_640, frame_bgr.shape[:2], ratio, pad)
        detections: list[Detection] = []
        for box, raw_cls, conf in zip(boxes_orig, labels, scores):
            if raw_cls in COCO91_TO_UNIFIED:
                u_id = COCO91_TO_UNIFIED[raw_cls]
                detections.append(
                    Detection(
                        x1=float(box[0]),
                        y1=float(box[1]),
                        x2=float(box[2]),
                        y2=float(box[3]),
                        class_id=u_id,
                        class_name=UNIFIED_CLASSES[u_id],
                        confidence=float(conf),
                    )
                )
        return detections


def get_detector(model_key: str, weights_dir: Path) -> BaseVehicleDetector:
    """Factory to instantiate any of the 5 benchmarked object detection models."""
    key = model_key.strip().lower()
    if "yolov8" in key:
        return YOLODetector("YOLOv8n", weights_dir / "yolov8n.pt")
    if "yolov9" in key:
        return YOLODetector("YOLOv9t", weights_dir / "yolov9t.pt")
    if "yolov10" in key:
        return YOLODetector("YOLOv10n (NMS-Free)", weights_dir / "yolov10n.pt")
    if "faster" in key:
        return TorchvisionDetector("Faster R-CNN (MV3-FPN)", arch="fasterrcnn")
    if "ssd" in key:
        return TorchvisionDetector("SSD (SSDLite-MV3)", arch="ssdlite")
    raise ValueError(f"Unknown detector key: {model_key}")
