"""Optimized training pipeline for Traffic Congestion Detection on CPU."""
from __future__ import annotations

import sys
import time
from pathlib import Path
import cv2
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

torch.set_num_threads(4)

from src.features import (
    extract_optical_flow_features,
    extract_spatial_density_features,
    get_road_roi_mask,
    spatial_transform,
)
from src.models import (
    ResNet18TrafficClassifier,
    build_baseline_svm,
    build_fusion_classifier,
    build_motion_classifier,
)


class TrafficFrameDataset(Dataset):
    """PyTorch Dataset loading frame pairs and RGB tensors."""

    def __init__(self, df: pd.DataFrame, frames_dir: Path, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.frames_dir = frames_dir
        self.is_train = is_train

        if is_train:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = spatial_transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        row = self.df.iloc[idx]
        curr_path = self.frames_dir / row["curr_frame"]
        img = Image.open(curr_path).convert("RGB")
        tensor = self.transform(img)
        label = int(row["label"])
        return tensor, label, row["curr_frame"]


def train_resnet_backbone(
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = 2,
    device: str = "cpu",
) -> ResNet18TrafficClassifier:
    """Train ResNet-18 spatial classifier."""
    print("--- Training ResNet-18 Spatial Classifier ---", flush=True)
    model = ResNet18TrafficClassifier(num_classes=3, feature_dim=128).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        start_t = time.time()

        for b_idx, (x_batch, y_batch, _) in enumerate(train_loader):
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(y_batch)
            preds = logits.argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total += len(y_batch)
            if (b_idx + 1) % 8 == 0 or (b_idx + 1) == len(train_loader):
                print(f"Epoch {epoch:02d} [{b_idx+1:02d}/{len(train_loader):02d}] Batch Loss: {loss.item():.4f}", flush=True)

        scheduler.step()
        train_acc = correct / total

        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for x_val, y_val, _ in val_loader:
                x_val, y_val = x_val.to(device), y_val.to(device)
                val_preds = model(x_val).argmax(dim=1)
                val_correct += (val_preds == y_val).sum().item()
                val_total += len(y_val)

        val_acc = val_correct / val_total
        elapsed = time.time() - start_t
        print(f"Epoch {epoch:02d}/{num_epochs:02d} | Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}% | {elapsed:.1f}s", flush=True)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict().copy()

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Best ResNet-18 Validation Accuracy: {best_val_acc*100:.2f}%\n", flush=True)
    return model


def extract_features_for_df(
    df: pd.DataFrame,
    frames_dir: Path,
    resnet_model: ResNet18TrafficClassifier,
    roi_mask: np.ndarray,
    device: str = "cpu",
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract spatial (batched), temporal optical flow, and baseline features."""
    resnet_model.eval()
    spatial_feats_list = []
    motion_feats_list = []
    density_feats_list = []
    labels_list = []

    print(f"Extracting multi-modal features for {len(df)} samples...", flush=True)
    t0 = time.time()

    # 1. Optical flow and density features
    curr_images_rgb = []
    for i in range(len(df)):
        row = df.iloc[i]
        curr_bgr = cv2.imread(str(frames_dir / row["curr_frame"]))
        prev_bgr = cv2.imread(str(frames_dir / row["prev_frame"]))

        motion_f, _, _ = extract_optical_flow_features(prev_bgr, curr_bgr, roi_mask)
        motion_feats_list.append(motion_f)

        dens_f = extract_spatial_density_features(curr_bgr, roi_mask)
        density_feats_list.append(dens_f)

        labels_list.append(int(row["label"]))
        curr_images_rgb.append(Image.fromarray(cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2RGB)))

    # 2. Batched ResNet-18 forward pass (10x faster than 1-by-1)
    with torch.no_grad():
        for b_start in range(0, len(curr_images_rgb), batch_size):
            b_imgs = curr_images_rgb[b_start : b_start + batch_size]
            tensors = torch.stack([spatial_transform(im) for im in b_imgs]).to(device)
            feats = resnet_model.extract_features(tensors).cpu().numpy()
            spatial_feats_list.append(feats)

    X_spatial = np.vstack(spatial_feats_list)
    X_motion = np.array(motion_feats_list, dtype=np.float32)
    X_density = np.array(density_feats_list, dtype=np.float32)
    X_fused = np.hstack([X_spatial, X_density, X_motion])
    y = np.array(labels_list, dtype=np.int64)

    print(f"Extracted {len(df)} samples in {time.time()-t0:.1f}s", flush=True)
    return X_spatial, X_motion, X_density, X_fused, y


def main():
    base_dir = Path(__file__).resolve().parent.parent
    frames_dir = base_dir / "data" / "processed" / "frames"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    df_index = pd.read_csv(base_dir / "data" / "processed" / "dataset_index.csv")
    train_df = df_index[df_index["split"] == "train"].reset_index(drop=True)
    val_df = df_index[df_index["split"] == "val"].reset_index(drop=True)
    test_df = df_index[df_index["split"] == "test"].reset_index(drop=True)

    train_ds = TrafficFrameDataset(train_df, frames_dir, is_train=True)
    val_ds = TrafficFrameDataset(val_df, frames_dir, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Execution Device: {device}", flush=True)

    # 1. Train ResNet-18 Deep Spatial Classifier
    resnet_model = train_resnet_backbone(train_loader, val_loader, num_epochs=2, device=device)
    torch.save(resnet_model.state_dict(), models_dir / "resnet18_traffic.pth")
    print(f"Saved PyTorch ResNet-18 weights to {models_dir / 'resnet18_traffic.pth'}", flush=True)

    # 2. Extract multi-modal features
    roi_mask = get_road_roi_mask(480, 640)
    X_sp_train, X_mo_train, X_dens_train, X_fuse_train, y_train = extract_features_for_df(
        train_df, frames_dir, resnet_model, roi_mask, device
    )
    X_sp_val, X_mo_val, X_dens_val, X_fuse_val, y_val = extract_features_for_df(
        val_df, frames_dir, resnet_model, roi_mask, device
    )
    X_sp_test, X_mo_test, X_dens_test, X_fuse_test, y_test = extract_features_for_df(
        test_df, frames_dir, resnet_model, roi_mask, device
    )

    # 3. Train Baseline SVM Classifier
    print("\n--- Training Baseline (Texture/Density + SVM) ---", flush=True)
    baseline_svm = build_baseline_svm()
    baseline_svm.fit(X_dens_train, y_train)
    acc_base = baseline_svm.score(X_dens_val, y_val)
    print(f"Baseline SVM Val Accuracy: {acc_base*100:.2f}%", flush=True)

    # 4. Train Motion Only GBDT Classifier
    print("\n--- Training Motion-Only Classifier (Optical Flow + LightGBM) ---", flush=True)
    motion_model = build_motion_classifier()
    motion_model.fit(X_mo_train, y_train)
    acc_mo = motion_model.score(X_mo_val, y_val)
    print(f"Motion LightGBM Val Accuracy: {acc_mo*100:.2f}%", flush=True)

    # 5. Train Proposed Spatio-Temporal Fusion Classifier
    print("\n--- Training Proposed Fusion Classifier (ResNet-18 + Optical Flow + CatBoost) ---", flush=True)
    fusion_model = build_fusion_classifier()
    fusion_model.fit(X_fuse_train, y_train, eval_set=(X_fuse_val, y_val), early_stopping_rounds=25)
    acc_fuse = fusion_model.score(X_fuse_val, y_val)
    print(f"Proposed Spatio-Temporal Fusion Val Accuracy: {acc_fuse*100:.2f}%", flush=True)

    # Save bundle
    bundle = {
        "class_names": ["Light", "Medium", "Heavy"],
        "class_mapping": {0: "Light", 1: "Medium", 2: "Heavy"},
        "baseline_svm": baseline_svm,
        "motion_model": motion_model,
        "fusion_model": fusion_model,
        "roi_mask": roi_mask,
        "feature_shapes": {
            "spatial": X_sp_train.shape[1],
            "density": X_dens_train.shape[1],
            "motion": X_mo_train.shape[1],
            "fused": X_fuse_train.shape[1],
        },
        "datasets": {
            "test_df": test_df,
            "X_sp_test": X_sp_test,
            "X_mo_test": X_mo_test,
            "X_dens_test": X_dens_test,
            "X_fuse_test": X_fuse_test,
            "y_test": y_test,
        }
    }
    bundle_path = models_dir / "congestion_bundle.joblib"
    joblib.dump(bundle, bundle_path)
    print(f"\nSaved complete model bundle: {bundle_path} ({bundle_path.stat().st_size / (1024*1024):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
