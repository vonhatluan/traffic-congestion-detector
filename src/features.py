"""Feature engineering module for Traffic Congestion Detection.

Extracts:
1. Spatial appearance features via PyTorch CNN / ResNet-18 backbone.
2. Temporal motion features via Farneback Dense Optical Flow & motion vector statistics.
3. Spatial occupancy & vehicle density within road ROI.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


class SpatialFeatureExtractor(nn.Module):
    """Deep spatial feature extractor using ResNet-18 architecture."""

    def __init__(self, feature_dim: int = 128):
        super().__init__()
        # Backbone ResNet18 without final fc layer
        base = models.resnet18(weights=None)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.avgpool = base.avgpool
        # Project 512-dim features to compact representation
        self.fc = nn.Linear(512, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# Global transform for PyTorch inference
spatial_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def get_road_roi_mask(height: int = 480, width: int = 640) -> np.ndarray:
    """Create binary mask for highway road area to focus computations on traffic."""
    lanes_top_0 = int(width * 0.28)
    lanes_top_end = int(width * (0.28 + 4 * 0.11))
    lanes_bot_0 = int(width * 0.05)
    lanes_bot_end = int(width * (0.05 + 4 * 0.22))

    pts = np.array([
        [lanes_bot_0 - 10, height],
        [lanes_top_0 - 5, int(height * 0.25)],
        [lanes_top_end + 5, int(height * 0.25)],
        [lanes_bot_end + 10, height],
    ], dtype=np.int32)

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    return mask


def extract_optical_flow_features(prev_img: np.ndarray, curr_img: np.ndarray, roi_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Farneback Dense Optical Flow and extract 16 motion summary statistics.

    Returns:
        (flow_features (16,), flow_magnitude_map, flow_direction_map)
    """
    if len(prev_img.shape) == 3:
        prev_gray = cv2.cvtColor(prev_img, cv2.COLOR_BGR2GRAY)
    else:
        prev_gray = prev_img

    if len(curr_img.shape) == 3:
        curr_gray = cv2.cvtColor(curr_img, cv2.COLOR_BGR2GRAY)
    else:
        curr_gray = curr_img

    # Resize for real-time dense optical flow computation (320x240 is 4x faster and standard in ITS)
    h_orig, w_orig = prev_gray.shape[:2]
    prev_small = cv2.resize(prev_gray, (320, 240))
    curr_small = cv2.resize(curr_gray, (320, 240))
    if roi_mask is not None:
        roi_small = cv2.resize(roi_mask, (320, 240), interpolation=cv2.INTER_NEAREST)
    else:
        roi_small = None

    # Farneback dense optical flow
    flow_small = cv2.calcOpticalFlowFarneback(
        prev_small, curr_small, None,
        pyr_scale=0.5, levels=2, winsize=13,
        iterations=2, poly_n=5, poly_sigma=1.1, flags=0
    )

    u_small = flow_small[..., 0]
    v_small = flow_small[..., 1]
    mag_small, ang_small = cv2.cartToPolar(u_small, v_small, angleInDegrees=True)

    if roi_small is not None:
        mask_bool = (roi_small > 0)
        u_roi = u_small[mask_bool]
        v_roi = v_small[mask_bool]
        mag_roi = mag_small[mask_bool]
        ang_roi = ang_small[mask_bool]
    else:
        u_roi = u_small.ravel()
        v_roi = v_small.ravel()
        mag_roi = mag_small.ravel()
        ang_roi = ang_small.ravel()

    # Upscale magnitude and angle for full-resolution visualization
    magnitude = cv2.resize(mag_small, (w_orig, h_orig))
    angle = cv2.resize(ang_small, (w_orig, h_orig))

    # 1. Motion magnitude statistics
    mean_mag = float(np.mean(mag_roi))
    std_mag = float(np.std(mag_roi))
    max_mag = float(np.max(mag_roi)) if len(mag_roi) > 0 else 0.0
    p25_mag = float(np.percentile(mag_roi, 25)) if len(mag_roi) > 0 else 0.0
    p50_mag = float(np.median(mag_roi))
    p75_mag = float(np.percentile(mag_roi, 75)) if len(mag_roi) > 0 else 0.0
    p90_mag = float(np.percentile(mag_roi, 90)) if len(mag_roi) > 0 else 0.0

    # 2. Zero-motion ratio: key indicator for stopped/gridlocked traffic
    zero_motion_ratio = float(np.mean(mag_roi < 0.6))
    fast_motion_ratio = float(np.mean(mag_roi > 4.5))

    # 3. Directional flow: traffic moving primarily along vertical lane direction (downwards, ~90 deg)
    vertical_flow = float(np.mean(v_roi))
    horizontal_flow = float(np.mean(np.abs(u_roi)))

    # 4. 4-bin orientation histogram
    h1 = float(np.mean((ang_roi >= 45) & (ang_roi < 135)))   # Downward flow
    h2 = float(np.mean((ang_roi >= 135) & (ang_roi < 225)))  # Leftward flow
    h3 = float(np.mean((ang_roi >= 225) & (ang_roi < 315)))  # Upward flow
    h4 = float(np.mean((ang_roi < 45) | (ang_roi >= 315)))   # Rightward flow

    features = np.array([
        mean_mag, std_mag, max_mag, p25_mag, p50_mag, p75_mag, p90_mag,
        zero_motion_ratio, fast_motion_ratio, vertical_flow, horizontal_flow,
        h1, h2, h3, h4,
        # Energy: sum of squared velocities
        float(np.mean(mag_roi ** 2))
    ], dtype=np.float32)

    return features, magnitude, angle


def extract_spatial_density_features(curr_img: np.ndarray, roi_mask: np.ndarray) -> np.ndarray:
    """Extract spatial vehicle density & edge occupancy in road region (8 features)."""
    gray = cv2.cvtColor(curr_img, cv2.COLOR_BGR2GRAY) if len(curr_img.shape) == 3 else curr_img
    hsv = cv2.cvtColor(curr_img, cv2.COLOR_BGR2HSV) if len(curr_img.shape) == 3 else None

    # Edge detection inside ROI
    edges = cv2.Canny(gray, 50, 150)
    edges_roi = cv2.bitwise_and(edges, edges, mask=roi_mask)
    edge_density = float(np.sum(edges_roi > 0) / max(1, np.sum(roi_mask > 0)))

    # Variance of Laplacian (texture sharpness / vehicle boundary clutter)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_roi = lap[roi_mask > 0]
    lap_var = float(np.var(lap_roi))

    # Thresholding for vehicle presence (contrast against asphalt)
    road_mean = np.mean(gray[roi_mask > 0])
    road_std = np.std(gray[roi_mask > 0])
    veh_pixels = np.abs(gray.astype(np.float32) - road_mean) > (1.2 * road_std)
    occupancy_ratio = float(np.mean(veh_pixels[roi_mask > 0]))

    # Color saturation in ROI
    sat_mean = float(np.mean(hsv[..., 1][roi_mask > 0])) if hsv is not None else 0.0

    return np.array([
        edge_density, lap_var, road_mean, road_std, occupancy_ratio, sat_mean,
        float(np.percentile(gray[roi_mask > 0], 10)),
        float(np.percentile(gray[roi_mask > 0], 90)),
    ], dtype=np.float32)
