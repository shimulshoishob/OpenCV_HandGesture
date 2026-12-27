"""Messages passed between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class Label:
    """Ground truth attached to a frame at capture time (-1 = unlabelled/transition)."""

    gesture_id: int = -1
    repetition: int = 0
    phase: str = ""


@dataclass(slots=True)
class Hand:
    image: np.ndarray          # (21, 3) normalised image coordinates
    world: np.ndarray          # (21, 3) metric coordinates
    handedness: str            # physical hand: "Left" | "Right"
    image_chirality: str       # MediaPipe's label for the pixels as seen
    score: float = 1.0


@dataclass(slots=True)
class FramePacket:
    frame_id: int
    image: np.ndarray          # BGR, read-only by convention (shared, never copied)
    t_capture_ns: int
    mirrored: bool = False
    label: Label = field(default_factory=Label)
    hands: list[Hand] | None = None   # pre-filled only by the synthetic source
    capture_ms: float = 0.0


@dataclass(slots=True)
class ResultPacket:
    frame: FramePacket
    hands: list[Hand]
    probs: np.ndarray | None = None       # raw classifier output
    smoothed: np.ndarray | None = None
    class_index: int = -1                 # -1 = Unknown / no hand
    raw_index: int = -1
    confidence: float = 0.0
    landmark_ms: float = 0.0
    inference_ms: float = 0.0
    t_done_ns: int = 0
