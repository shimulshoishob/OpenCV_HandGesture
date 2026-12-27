"""Classifier interface, built-in demo baseline and trained-model bundles.

A trained bundle is a folder holding ``model.onnx`` (plus optional fp16/int8
variants) and ``meta.json`` describing classes, features and input window.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Protocol as TypingProtocol

import numpy as np

from ..config import Profile
from ..core.events import Hand
from ..vision.features import FeatureConfig, FeatureExtractor, canonical, joint_angles
from .runtime import OnnxModel


class GestureClassifier(TypingProtocol):
    name: str
    provider: str

    def predict(self, hand: Hand, image: np.ndarray, t_seconds: float) -> np.ndarray: ...
    def reset(self) -> None: ...


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


class DemoBaselineClassifier:
    """Hand-written geometric rules so the app works before any training.

    Covers a handful of gestures only; every other class in the profile gets zero
    probability. Wrist up/down assume the forearm is roughly horizontal.
    """

    SUPPORTED = ("rest", "open_hand", "fist", "tip_pinch", "wrist_extension",
                 "wrist_flexion", "thumb_up", "pointing_index", "index_middle_extended")

    provider = "NumPy (rules)"

    def __init__(self, profile: Profile) -> None:
        self.profile = profile
        self.covered = [g.key for g in profile.gestures if g.key in self.SUPPORTED]
        self.name = f"Demo baseline ({len(self.covered)}/{len(profile.gestures)} classes)"

    def reset(self) -> None:
        pass

    def scores(self, hand: Hand) -> dict[str, float]:
        pts = canonical(hand.world, hand.image_chirality)
        angles = joint_angles(pts).reshape(5, 3)
        total = angles[1:, :2].sum(1)                        # MCP + PIP flexion per finger
        # Separate thresholds leave a relaxed, half-flexed finger neither straight nor curled.
        ext = np.array([_sigmoid((0.7 - a) * 6) for a in total])
        curl = np.array([_sigmoid((a - 1.9) * 5) for a in total])
        thumb_ext = _sigmoid((0.75 - angles[0, 1:].sum()) * 10)
        thumb = pts[4] - pts[2]
        thumb_elev = np.degrees(np.arcsin(np.clip(-thumb[1] / (np.linalg.norm(thumb) + 1e-9), -1, 1)))
        pinch = _sigmoid((0.65 - np.linalg.norm(pts[4] - pts[8])) * 15)
        forward = pts[9] / (np.linalg.norm(pts[9]) + 1e-9)
        elevation = np.degrees(np.arcsin(np.clip(-forward[1], -1, 1)))
        up, down = _sigmoid((elevation - 35) / 5), _sigmoid((-elevation - 35) / 5)
        relaxed = 1 - max(ext.mean() ** 3, curl.mean() ** 3)

        fist = float(np.prod(curl)) ** 0.5 * (1 - 0.8 * thumb_ext) * (1 - 0.5 * pinch)
        thumbs = float(np.prod(curl)) ** 0.5 * thumb_ext * _sigmoid((thumb_elev - 20) / 8)
        opened = float(np.prod(ext)) ** 0.5 * (1 - pinch)
        pointing = ext[0] * float(np.prod(curl[1:])) ** 0.5
        two = float(np.prod(ext[:2]) * np.prod(curl[2:])) ** 0.5
        pinched = pinch * (1 - ext[0]) * (1 - float(np.prod(curl[1:])) ** 0.5)   # index must be bent
        other = max(fist, thumbs, opened, pointing, two, pinched)
        return {
            "fist": fist,
            "thumb_up": thumbs,
            "open_hand": opened,
            "pointing_index": pointing,
            "index_middle_extended": two,
            "tip_pinch": pinched,
            "wrist_extension": up * relaxed * (1 - other),
            "wrist_flexion": down * relaxed * (1 - other),
            "rest": (1 - up) * (1 - down) * (1 - other) * (0.4 + 0.6 * relaxed),
        }

    def predict(self, hand: Hand, image: np.ndarray, t_seconds: float) -> np.ndarray:
        values = self.scores(hand)
        probs = np.array([values.get(g.key, 0.0) for g in self.profile.gestures], dtype=np.float32) + 1e-6
        probs[[g.key not in self.SUPPORTED for g in self.profile.gestures]] = 0
        probs = probs ** 2
        return probs / probs.sum()


class BundleClassifier:
    """Run a trained ONNX bundle, remapping its classes onto the active profile."""

    def __init__(self, folder: Path, profile: Profile, provider: str = "auto",
                 variant: str = "model.onnx") -> None:
        self.meta = json.loads((folder / "meta.json").read_text())
        self.model = OnnxModel(folder / variant, provider)
        self.provider = self.model.provider
        self.name = f"{folder.name} [{self.meta['kind']}]"
        self.profile = profile
        self.features = FeatureExtractor(FeatureConfig(**self.meta.get("features", {})))
        self.window = int(self.meta.get("window", 1))
        self._buffer: deque[np.ndarray] = deque(maxlen=self.window)
        ids = self.meta["class_ids"]
        keys = self.meta["class_keys"]
        self._map = [(src, dst) for src, key in enumerate(keys)
                     if (dst := profile.index_of_key(key)) is not None]
        if not self._map:
            raise ValueError(f"Model {folder.name} shares no classes with profile {profile.title} (ids {ids})")
        self._last_t = 0.0

    def reset(self) -> None:
        self._buffer.clear()
        self.features.reset()

    def predict(self, hand: Hand, image: np.ndarray, t_seconds: float) -> np.ndarray:
        if self.meta["kind"].startswith("image_"):
            from .image_backbone import prepare_crop
            scores = self.model(prepare_crop(image, hand.image)[None])
        else:
            if t_seconds - self._last_t > 0.25:
                self.reset()
            self._last_t = t_seconds
            vector = self.features(hand.world, hand.image_chirality, t_seconds)
            if self.window > 1:
                self._buffer.append(vector)
                while len(self._buffer) < self.window:
                    self._buffer.appendleft(vector)
                scores = self.model(np.stack(self._buffer, axis=1)[None])   # (1, D, T)
            else:
                scores = self.model(vector[None])
        probs = np.zeros(len(self.profile.gestures), dtype=np.float32)
        for src, dst in self._map:
            probs[dst] = scores[src]
        return probs


def list_bundles(models_dir: Path) -> list[str]:
    if not models_dir.is_dir():
        return []
    return sorted(p.name for p in models_dir.iterdir()
                  if (p / "meta.json").exists() and (p / "model.onnx").exists())


def load_classifier(name: str, models_dir: Path, profile: Profile, provider: str = "auto") -> GestureClassifier:
    if name == "demo":
        return DemoBaselineClassifier(profile)
    return BundleClassifier(models_dir / name, profile, provider)
