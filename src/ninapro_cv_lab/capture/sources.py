"""Camera sources. Each ``read`` blocks until a new frame or returns ``None``."""

from __future__ import annotations

import os
import sys
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

import cv2
import numpy as np

from ..core.clock import now_ns
from ..core.events import Hand

_FFMPEG_ENV = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
_LOW_LATENCY = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0"


@contextmanager
def low_latency_ffmpeg() -> Iterator[None]:
    """Apply stream flags only while opening a URL: they break seeking in video files."""
    previous = os.environ.get(_FFMPEG_ENV)
    os.environ[_FFMPEG_ENV] = previous or _LOW_LATENCY
    try:
        yield
    finally:
        if previous is None:
            del os.environ[_FFMPEG_ENV]


@dataclass(frozen=True)
class SourceSpec:
    kind: str                     # uvc | url | phone | synthetic
    name: str
    target: str = ""              # device index or URL
    width: int = 640
    height: int = 480
    fps: int = 30


@dataclass
class Grab:
    image: np.ndarray
    t_ns: int
    decode_ms: float = 0.0
    hands: list[Hand] | None = field(default=None)


class CameraSource(ABC):
    @abstractmethod
    def open(self) -> bool: ...

    @abstractmethod
    def read(self) -> Grab | None: ...

    def close(self) -> None:
        pass


class OpenCVSource(CameraSource):
    """Local UVC / virtual cameras (by index) and network streams (by URL)."""

    def __init__(self, spec: SourceSpec) -> None:
        self.spec = spec
        self.cap: cv2.VideoCapture | None = None

    def open(self) -> bool:
        if self.spec.kind == "uvc":
            backend = {"darwin": cv2.CAP_AVFOUNDATION, "win32": cv2.CAP_DSHOW}.get(sys.platform, cv2.CAP_ANY)
            self.cap = cv2.VideoCapture(int(self.spec.target), backend)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.spec.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.spec.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.spec.fps)
        else:
            self.cap = cv2.VideoCapture()
            with low_latency_ffmpeg():
                self.cap.open(self.spec.target, cv2.CAP_FFMPEG,
                              [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000])
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return self.cap.isOpened()

    def read(self) -> Grab | None:
        if self.cap is None or not self.cap.grab():
            return None
        stamp = now_ns()                       # timestamp at arrival, before decoding
        ok, image = self.cap.retrieve()
        if not ok:
            return None
        return Grab(image, stamp, (now_ns() - stamp) / 1e6)

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class SyntheticSource(CameraSource):
    """Animated stick hand with ready-made landmarks; needs no camera."""

    def __init__(self, spec: SourceSpec, seconds_per_pose: float = 2.0) -> None:
        self.spec = spec
        self.seconds_per_pose = seconds_per_pose
        self._start = 0
        self._next = 0

    def open(self) -> bool:
        self._start = self._next = now_ns()
        self._rng = np.random.default_rng(0)
        return True

    def read(self) -> Grab:
        import time
        from ..vision.features import CONNECTIONS
        from ..vision.synthetic import POSES, make_hand, to_image_coords

        time.sleep(max(0, self._next - now_ns()) / 1e9)
        stamp = now_ns()
        self._next = max(self._next + int(1e9 / self.spec.fps), stamp)
        keys = ("rest", "open_hand", "fist", "tip_pinch", "wrist_extension", "wrist_flexion")
        key = keys[int((stamp - self._start) / 1e9 / self.seconds_per_pose) % len(keys)]
        world = make_hand(POSES[key], self._rng, noise=0.0006)
        h, w = self.spec.height, self.spec.width
        points = to_image_coords(world, aspect=w / h)
        image = np.full((h, w, 3), (28, 24, 22), np.uint8)
        xy = (points[:, :2] * (w, h)).astype(int)
        for a, b in CONNECTIONS:
            cv2.line(image, tuple(xy[a]), tuple(xy[b]), (90, 80, 70), 14, cv2.LINE_AA)
        cv2.putText(image, f"SYNTHETIC DEMO - {key}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (150, 150, 150), 1, cv2.LINE_AA)
        return Grab(image, stamp, hands=[Hand(points, world, "Right", "Right")])


def create_source(spec: SourceSpec, phone_server=None) -> CameraSource:
    if spec.kind == "synthetic":
        return SyntheticSource(spec)
    if spec.kind == "phone":
        from .web_server import PhoneSource
        return PhoneSource(phone_server)
    return OpenCVSource(spec)
