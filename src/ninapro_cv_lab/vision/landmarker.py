"""Thin wrapper around the MediaPipe Tasks HandLandmarker (VIDEO mode)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..config import VisionConfig
from ..core.events import Hand


class HandLandmarkerWrapper:
    """Detect up to ``num_hands`` hands and return 21 image + world landmarks each.

    Must be created and called from the same thread.
    """

    def __init__(self, model_path: Path, config: VisionConfig) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Hand landmarker model missing: {model_path}. Run scripts/fetch_model.py."
            )
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self.config = config
        delegate = BaseOptions.Delegate.GPU if config.delegate == "gpu" else BaseOptions.Delegate.CPU
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path), delegate=delegate),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=config.num_hands,
            min_hand_detection_confidence=config.detection_confidence,
            min_hand_presence_confidence=config.presence_confidence,
            min_tracking_confidence=config.tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ms = -1

    def detect(self, bgr: np.ndarray, t_ns: int, mirrored: bool) -> list[Hand]:
        h, w = bgr.shape[:2]
        # Only downscale; landmarks are normalised so no coordinate remapping is needed.
        factor = min(self.config.input_width / w, self.config.input_height / h)
        if factor < 1:
            bgr = cv2.resize(bgr, (round(w * factor), round(h * factor)), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t_ms = max(t_ns // 1_000_000, self._last_ms + 1)
        self._last_ms = t_ms
        result = self._landmarker.detect_for_video(
            self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), t_ms)
        hands = []
        for image, world, handed in zip(result.hand_landmarks, result.hand_world_landmarks, result.handedness):
            label = handed[0].category_name
            # MediaPipe assumes a mirrored (selfie) input when naming the hand.
            physical = label if mirrored else ("Left" if label == "Right" else "Right")
            hands.append(Hand(
                image=np.array([(p.x, p.y, p.z) for p in image], dtype=np.float32),
                world=np.array([(p.x, p.y, p.z) for p in world], dtype=np.float32),
                handedness=physical,
                image_chirality=label,
                score=float(handed[0].score),
            ))
        return hands

    def close(self) -> None:
        self._landmarker.close()
