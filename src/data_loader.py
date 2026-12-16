"""Data generation and ingestion pipeline for Traffic Congestion Detection.

Generates realistic multi-condition highway CCTV video sequences and extracts
paired frame sequences with ground truth traffic state annotations.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
import pandas as pd


@dataclass
class Vehicle:
    lane: int
    y: float
    speed: float
    length: int
    width: int
    color: tuple[int, int, int]
    v_type: str  # 'car', 'truck', 'bus', 'suv'


class TrafficVideoGenerator:
    """Simulates realistic CCTV highway surveillance footage with various congestion levels."""

    def __init__(self, width: int = 640, height: int = 480, fps: int = 20):
        self.width = width
        self.height = height
        self.fps = fps
        self.num_lanes = 4
        # Lane x-coordinates at top (horizon) and bottom (near camera) for perspective effect
        self.lanes_top = [int(width * (0.28 + i * 0.11)) for i in range(self.num_lanes + 1)]
        self.lanes_bottom = [int(width * (0.05 + i * 0.22)) for i in range(self.num_lanes + 1)]
        self.road_roi = np.array([
            [self.lanes_bottom[0] - 10, self.height],
            [self.lanes_top[0] - 5, int(self.height * 0.25)],
            [self.lanes_top[-1] + 5, int(self.height * 0.25)],
            [self.lanes_bottom[-1] + 10, self.height],
        ], dtype=np.int32)

    def _get_lane_center(self, lane_idx: int, y_ratio: float) -> tuple[int, int]:
        """Interpolate lane center x-coordinate according to perspective depth."""
        x_left = self.lanes_top[lane_idx] + (self.lanes_bottom[lane_idx] - self.lanes_top[lane_idx]) * y_ratio
        x_right = self.lanes_top[lane_idx + 1] + (self.lanes_bottom[lane_idx + 1] - self.lanes_top[lane_idx + 1]) * y_ratio
        return int((x_left + x_right) / 2), int(self.height * (0.25 + 0.75 * y_ratio))

    def _get_vehicle_scale(self, y_ratio: float) -> float:
        """Perspective scaling: vehicles close to camera (y_ratio=1.0) are larger."""
        safe_y = max(0.0, min(1.2, float(y_ratio)))
        return 0.35 + 0.85 * (safe_y ** 1.3)

    def generate_sequence(
        self,
        congestion_level: str,
        condition: str = "clear_day",
        num_frames: int = 100,
        seed: int = 42,
    ) -> list[np.ndarray]:
        """Generate a sequence of consecutive CCTV video frames."""
        random.seed(seed)
        np.random.seed(seed)

        # Configure congestion parameters
        if congestion_level == "Light":
            target_density = 0.15
            num_vehicles = random.randint(8, 14)
            base_speed = 0.022  # fast moving
            speed_jitter = 0.005
        elif congestion_level == "Medium":
            target_density = 0.45
            num_vehicles = random.randint(28, 42)
            base_speed = 0.009  # moderate moving
            speed_jitter = 0.003
        else:  # Heavy
            target_density = 0.82
            num_vehicles = random.randint(65, 95)
            base_speed = 0.0018  # crawling / stationary
            speed_jitter = 0.0012

        # Initialize vehicles along lanes
        vehicles: list[Vehicle] = []
        car_colors = [
            (210, 210, 210), (45, 45, 45), (180, 40, 30),
            (30, 90, 160), (220, 220, 240), (70, 70, 80),
            (210, 180, 60), (40, 120, 60)
        ]

        for _ in range(num_vehicles):
            lane = random.randint(0, self.num_lanes - 1)
            y_pos = random.uniform(0.05, 0.95)
            v_type = random.choices(["car", "suv", "truck", "bus"], weights=[0.6, 0.22, 0.1, 0.08])[0]
            spd = max(0.0004, random.gauss(base_speed, speed_jitter))
            if congestion_level == "Heavy" and random.random() < 0.45:
                spd = 0.0003  # stalled in traffic queue

            if v_type == "car":
                length, width = 38, 22
            elif v_type == "suv":
                length, width = 44, 25
            elif v_type == "truck":
                length, width = 75, 28
            else:
                length, width = 85, 30

            color = random.choice(car_colors)
            vehicles.append(Vehicle(lane, y_pos, spd, length, width, color, v_type))

        frames = []
        for f in range(num_frames):
            # 1. Draw base road surface
            if condition == "night":
                frame = np.full((self.height, self.width, 3), (25, 25, 30), dtype=np.uint8)
                road_color = (40, 42, 45)
                grass_color = (15, 25, 15)
            elif condition == "rain":
                frame = np.full((self.height, self.width, 3), (120, 125, 125), dtype=np.uint8)
                road_color = (65, 70, 75)
                grass_color = (60, 85, 55)
            else:  # clear_day
                frame = np.full((self.height, self.width, 3), (170, 195, 225), dtype=np.uint8)  # sky/ambient
                road_color = (80, 85, 88)
                grass_color = (75, 130, 65)

            # Draw grass shoulders
            cv2.fillPoly(frame, [np.array([[0, int(self.height * 0.25)], [self.width, int(self.height * 0.25)], [self.width, self.height], [0, self.height]])], grass_color)
            # Draw asphalt road polygon
            cv2.fillPoly(frame, [self.road_roi], road_color)

            # Draw lane dividers (dashed lines)
            for lane_i in range(1, self.num_lanes):
                for step in range(16):
                    y1_r = step / 16.0
                    y2_r = (step + 0.55) / 16.0
                    x1 = int(self.lanes_top[lane_i] + (self.lanes_bottom[lane_i] - self.lanes_top[lane_i]) * y1_r)
                    y1 = int(self.height * (0.25 + 0.75 * y1_r))
                    x2 = int(self.lanes_top[lane_i] + (self.lanes_bottom[lane_i] - self.lanes_top[lane_i]) * y2_r)
                    y2 = int(self.height * (0.25 + 0.75 * y2_r))
                    line_color = (210, 215, 220) if condition != "night" else (160, 160, 170)
                    cv2.line(frame, (x1, y1), (x2, y2), line_color, 2)

            # Outer solid shoulder lines
            cv2.line(frame, (self.lanes_top[0], int(self.height * 0.25)), (self.lanes_bottom[0], self.height), (230, 200, 50), 3)
            cv2.line(frame, (self.lanes_top[-1], int(self.height * 0.25)), (self.lanes_bottom[-1], self.height), (230, 200, 50), 3)

            # 2. Sort vehicles by depth (y) so closer vehicles occlude farther ones
            vehicles.sort(key=lambda v: v.y)

            # 3. Render vehicles
            for v in vehicles:
                scale = self._get_vehicle_scale(v.y)
                cx, cy = self._get_lane_center(v.lane, v.y)
                scaled_w = int(v.width * scale)
                scaled_h = int(v.length * scale)

                # Bounding box coordinates
                x1 = int(cx - scaled_w / 2)
                y1 = int(cy - scaled_h / 2)
                x2 = int(cx + scaled_w / 2)
                y2 = int(cy + scaled_h / 2)

                # Skip if vehicle out of screen
                if y2 < int(self.height * 0.23) or y1 >= self.height:
                    continue

                # Ground shadow
                shadow_offset = int(4 * scale)
                cv2.rectangle(frame, (x1 - shadow_offset, y1 + shadow_offset), (x2 + shadow_offset, y2 + shadow_offset), (30, 30, 30), -1)

                # Vehicle body
                v_body_color = v.color
                if condition == "night":
                    v_body_color = tuple(int(c * 0.4) for c in v.color)
                elif condition == "rain":
                    v_body_color = tuple(int(c * 0.8) for c in v.color)

                cv2.rectangle(frame, (x1, y1), (x2, y2), v_body_color, -1)
                # Windshield / Roof highlight
                roof_margin = int(4 * scale)
                cv2.rectangle(frame, (x1 + roof_margin, y1 + int(scaled_h * 0.25)), (x2 - roof_margin, y2 - int(scaled_h * 0.25)), (25, 30, 35), -1)

                # Headlights / Taillights
                if condition == "night":
                    # Red taillights at top/rear
                    cv2.circle(frame, (x1 + 3, y1 + 3), 2, (0, 0, 240), -1)
                    cv2.circle(frame, (x2 - 3, y1 + 3), 2, (0, 0, 240), -1)
                    # Bright yellow/white headlights at bottom/front with light cone
                    cv2.circle(frame, (x1 + 4, y2 - 3), 3, (180, 250, 255), -1)
                    cv2.circle(frame, (x2 - 4, y2 - 3), 3, (180, 250, 255), -1)
                    # Forward light beam
                    beam_h = int(scaled_h * 1.2)
                    pts_beam = np.array([
                        [x1, y2], [x2, y2],
                        [x2 + int(15 * scale), y2 + beam_h],
                        [x1 - int(15 * scale), y2 + beam_h]
                    ], dtype=np.int32)
                    overlay = frame.copy()
                    cv2.fillPoly(overlay, [pts_beam], (150, 220, 255))
                    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

                # Update vehicle position
                v.y += v.speed
                # Recycle vehicle if past camera
                if v.y > 1.05:
                    v.y = random.uniform(-0.08, -0.01)
                    v.lane = random.randint(0, self.num_lanes - 1)
                    v.speed = max(0.0004, random.gauss(base_speed, speed_jitter))

            # 4. Environmental effects
            if condition == "rain":
                # Add random rain streaks
                for _ in range(120):
                    rx = random.randint(0, self.width - 1)
                    ry = random.randint(0, self.height - 25)
                    cv2.line(frame, (rx, ry), (rx - 2, ry + 12), (190, 205, 215), 1)
            elif condition == "night":
                # Subtle camera sensor noise
                noise = np.random.normal(0, 3.5, frame.shape).astype(np.int16)
                frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            frames.append(frame)

        return frames


def generate_full_dataset(base_dir: Path) -> pd.DataFrame:
    """Generate videos and extract paired training frames."""
    data_raw = base_dir / "data" / "raw"
    data_proc = base_dir / "data" / "processed" / "frames"
    sample_vid_dir = base_dir / "sample_videos"

    data_raw.mkdir(parents=True, exist_ok=True)
    data_proc.mkdir(parents=True, exist_ok=True)
    sample_vid_dir.mkdir(parents=True, exist_ok=True)

    generator = TrafficVideoGenerator(width=640, height=480, fps=20)

    # Scenarios for video generation and dataset creation
    scenarios = [
        # (congestion, condition, num_clips, frames_per_clip)
        ("Light", "clear_day", 4, 80),
        ("Light", "rain", 3, 70),
        ("Light", "night", 3, 70),
        ("Medium", "clear_day", 4, 80),
        ("Medium", "rain", 3, 70),
        ("Medium", "night", 3, 70),
        ("Heavy", "clear_day", 4, 80),
        ("Heavy", "rain", 3, 70),
        ("Heavy", "night", 3, 70),
    ]

    records = []
    global_pair_id = 0

    print("Generating synthetic CCTV highway traffic sequences...")
    for cong, cond, n_clips, n_frames in scenarios:
        for clip_idx in range(n_clips):
            seed = 1000 + hash(f"{cong}_{cond}_{clip_idx}") % 50000
            frames = generator.generate_sequence(
                congestion_level=cong, condition=cond, num_frames=n_frames, seed=seed
            )

            # Export first clip of each representative condition to sample_videos/
            if clip_idx == 0:
                sample_name = f"traffic_{cong.lower()}_{cond}.mp4"
                sample_path = sample_vid_dir / sample_name
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out_writer = cv2.VideoWriter(str(sample_path), fourcc, 20.0, (640, 480))
                for f_img in frames:
                    out_writer.write(f_img)
                out_writer.release()
                print(f"Exported sample video: {sample_name}")

            # Extract sequential frame pairs for dataset (sample every 2 frames)
            for t in range(1, len(frames), 2):
                f_prev = frames[t - 1]
                f_curr = frames[t]

                pair_id_str = f"pair_{global_pair_id:05d}"
                prev_name = f"{pair_id_str}_prev.jpg"
                curr_name = f"{pair_id_str}_curr.jpg"

                cv2.imwrite(str(data_proc / prev_name), f_prev, [cv2.IMWRITE_JPEG_QUALITY, 90])
                cv2.imwrite(str(data_proc / curr_name), f_curr, [cv2.IMWRITE_JPEG_QUALITY, 90])

                records.append({
                    "pair_id": pair_id_str,
                    "prev_frame": prev_name,
                    "curr_frame": curr_name,
                    "congestion_level": cong,
                    "condition": cond,
                    "label": 0 if cong == "Light" else (1 if cong == "Medium" else 2),
                })
                global_pair_id += 1

    df = pd.DataFrame(records)
    # Stratified Train/Val/Test Split (70% / 15% / 15%)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    n = len(df)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)

    df["split"] = "train"
    df.loc[n_train: n_train + n_val - 1, "split"] = "val"
    df.loc[n_train + n_val:, "split"] = "test"

    index_csv = base_dir / "data" / "processed" / "dataset_index.csv"
    df.to_csv(index_csv, index=False)
    print(f"Total frame pairs generated: {len(df)}")
    print(f"Split distribution: {df['split'].value_counts().to_dict()}")
    print(f"Congestion distribution: {df['congestion_level'].value_counts().to_dict()}")

    return df


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    generate_full_dataset(base_dir)
