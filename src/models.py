"""Model architectures for Traffic Congestion Detection.

Includes:
1. ResNet-18 Deep Spatial Classifier (PyTorch)
2. Motion Optical Flow GBDT Classifier (CatBoost/LightGBM)
3. Spatio-Temporal Fusion Classifier (Concatenated Features + GBDT/MLP)
4. Traditional Baseline Classifier (Texture + SVM)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import lightgbm as lgb
from catboost import CatBoostClassifier


class ResNet18TrafficClassifier(nn.Module):
    """End-to-end ResNet-18 model customized for 3-class traffic congestion classification."""

    def __init__(self, num_classes: int = 3, feature_dim: int = 128):
        super().__init__()
        base = models.resnet18(weights=None)
        # Retain convolutional layers
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.avgpool = base.avgpool
        # Feature bottleneck & classifier head
        self.bottleneck = nn.Sequential(
            nn.Linear(512, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        self.classifier = nn.Linear(feature_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial embedding vector (feature_dim-dimensional)."""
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
        feat = self.bottleneck(x)
        return feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.extract_features(x)
        logits = self.classifier(feat)
        return logits


def build_motion_classifier() -> lgb.LGBMClassifier:
    """Build GBDT classifier on 16 Optical Flow motion statistics."""
    return lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.08,
        num_leaves=15,
        max_depth=5,
        min_child_samples=10,
        random_state=42,
        verbosity=-1,
    )


def build_baseline_svm() -> Pipeline:
    """Build traditional computer vision baseline: Scaler + RBF SVM."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, random_state=42)),
    ])


def build_fusion_classifier() -> CatBoostClassifier:
    """Build high-performance Oblivious Trees classifier on Fused Spatio-Temporal features."""
    return CatBoostClassifier(
        iterations=150,
        learning_rate=0.06,
        depth=5,
        l2_leaf_reg=3.0,
        random_seed=42,
        verbose=False,
    )
