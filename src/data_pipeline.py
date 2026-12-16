"""Step 1: Data & Input Pipeline for Vision-Based Traffic Congestion Detection.

Handles:
1. Unified 5-class vehicle taxonomy (bicycle, motorcycle, car, bus, truck).
2. Explicit label mapping tables from UA-DETRAC, BDD100K, COCO, and TRANCOS.
3. Aspect-ratio-preserving 640x640 letterbox resizing and coordinate inverse mapping.
4. Preparation of real COCO vehicle validation subset for objective mAP@0.5 benchmarking.
"""
from __future__ import annotations

import zipfile
import urllib.request
from pathlib import Path
import cv2
import numpy as np


# Unified 5-class taxonomy
UNIFIED_CLASSES = ["bicycle", "motorcycle", "car", "bus", "truck"]
UNIFIED_CLASS_TO_ID = {name: idx for idx, name in enumerate(UNIFIED_CLASSES)}

# PCU (Passenger Car Unit) equivalence weights for traffic load estimation
DEFAULT_PCU_WEIGHTS = {
    "bicycle": 0.2,
    "motorcycle": 0.3,
    "car": 1.0,
    "bus": 2.5,
    "truck": 2.5,
}

# Dataset-specific label mappings -> Unified Class Name (None = ignore)
UA_DETRAC_MAP = {
    "car": "car",
    "bus": "bus",
    "van": "car",       # small van grouped into car
    "others": "truck",  # specialized heavy vehicles
}

BDD100K_MAP = {
    "bicycle": "bicycle",
    "motorcycle": "motorcycle",
    "car": "car",
    "bus": "bus",
    "truck": "truck",
    "pedestrian": None,
    "rider": None,
    "traffic light": None,
    "traffic sign": None,
    "train": None,
}

# Ultralytics COCO 80-class IDs -> Unified Class ID
COCO80_TO_UNIFIED = {
    1: 0,  # bicycle -> bicycle
    3: 1,  # motorcycle -> motorcycle
    2: 2,  # car -> car
    5: 3,  # bus -> bus
    7: 4,  # truck -> truck
}

# Torchvision COCO 91-class IDs -> Unified Class ID
COCO91_TO_UNIFIED = {
    2: 0,  # bicycle
    4: 1,  # motorcycle
    3: 2,  # car
    6: 3,  # bus
    8: 4,  # truck
}

TRANCOS_MAP = {
    "vehicle": "car",  # generic vehicle dot annotation
}


def unify_label(raw_label: str, source_dataset: str) -> str | None:
    """Map a raw dataset label into the unified 5-class vehicle taxonomy."""
    key = raw_label.strip().lower()
    src = source_dataset.strip().lower()
    if src == "ua-detrac":
        return UA_DETRAC_MAP.get(key)
    if src == "bdd100k":
        return BDD100K_MAP.get(key)
    if src == "trancos":
        return TRANCOS_MAP.get(key)
    if key in UNIFIED_CLASS_TO_ID:
        return key
    return None


def letterbox_640(
    img: np.ndarray,
    new_shape: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize image to 640x640 while preserving aspect ratio via padding (letterbox).

    Returns:
        (padded_img, scale_ratio, (pad_w, pad_h))
    """
    shape = img.shape[:2]  # (height, width)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw = (new_shape[1] - new_unpad[0]) / 2.0
    dh = (new_shape[0] - new_unpad[1]) / 2.0

    if shape[::-1] != new_unpad:
        img_resized = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    else:
        img_resized = img.copy()

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(img_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, r, (dw, dh)


def scale_boxes_from_640(
    boxes_xyxy: np.ndarray,
    orig_shape: tuple[int, int],
    ratio: float,
    pad: tuple[float, float],
) -> np.ndarray:
    """Map bounding boxes from 640x640 letterbox coordinates back to original frame shape."""
    if len(boxes_xyxy) == 0:
        return boxes_xyxy
    coords = boxes_xyxy.copy().astype(np.float32)
    dw, dh = pad
    coords[:, [0, 2]] = (coords[:, [0, 2]] - dw) / ratio
    coords[:, [1, 3]] = (coords[:, [1, 3]] - dh) / ratio
    h, w = orig_shape[:2]
    coords[:, [0, 2]] = np.clip(coords[:, [0, 2]], 0, w)
    coords[:, [1, 3]] = np.clip(coords[:, [1, 3]], 0, h)
    return coords


def prepare_coco128_vehicle_benchmark(base_dir: Path) -> Path:
    """Download COCO128 (6.6 MB) and index images containing unified vehicle classes."""
    data_dir = base_dir / "data" / "coco128"
    zip_path = base_dir / "data" / "coco128.zip"

    if not (data_dir / "images" / "train2017").exists():
        data_dir.parent.mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
        print(f"Downloading COCO128 benchmark dataset from {url}...")
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(base_dir / "data")
        if zip_path.exists():
            zip_path.unlink()
        print("COCO128 extracted successfully.")

    return data_dir


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    d = prepare_coco128_vehicle_benchmark(base)
    imgs = list((d / "images" / "train2017").glob("*.jpg"))
    print(f"COCO128 ready at {d}, total images: {len(imgs)}")
