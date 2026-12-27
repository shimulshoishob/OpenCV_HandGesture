"""Image-based backbones (hand crop) for ablation against landmark classifiers."""

from __future__ import annotations

import cv2
import numpy as np

SIZE = 224
BACKBONES = {"image_mobilenet_v3": "mobilenet_v3_small", "image_efficientnet": "efficientnet_b0"}
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
_STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def prepare_crop(bgr: np.ndarray, landmarks: np.ndarray, margin: float = 0.25) -> np.ndarray:
    """Square crop around the hand, returned as a normalised (3, 224, 224) array."""
    h, w = bgr.shape[:2]
    xy = landmarks[:, :2] * (w, h)
    centre = (xy.min(0) + xy.max(0)) / 2
    half = max(float(np.ptp(xy, axis=0).max()) * (0.5 + margin), 8.0)
    matrix = np.float32([[SIZE / (2 * half), 0, -(centre[0] - half) * SIZE / (2 * half)],
                         [0, SIZE / (2 * half), -(centre[1] - half) * SIZE / (2 * half)]])
    crop = cv2.warpAffine(bgr, matrix, (SIZE, SIZE))
    rgb = crop[:, :, ::-1].astype(np.float32).transpose(2, 0, 1) / 255.0
    return (rgb - _MEAN) / _STD


def build_backbone(kind: str, classes: int, pretrained: bool = False):
    """Create a torchvision backbone. ``pretrained`` downloads ImageNet weights."""
    import torch.nn as nn
    from torchvision import models

    model = getattr(models, BACKBONES[kind])(weights="DEFAULT" if pretrained else None)
    last = model.classifier[-1]
    model.classifier[-1] = nn.Linear(last.in_features, classes)
    return model
