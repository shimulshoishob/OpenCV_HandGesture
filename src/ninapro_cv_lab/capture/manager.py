"""Source switching, auto-reconnect, transforms and stream health."""

from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from ..core.clock import now_ns
from ..core.events import Hand
from .devices import camera_blocked
from .sources import CameraSource, SourceSpec, create_source


@dataclass
class Transforms:
    mirror: bool = True
    flip_vertical: bool = False
    rotation: int = 0            # 0, 90, 180, 270 (clockwise)


log = logging.getLogger(__name__)

_ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def apply_transforms(image: np.ndarray, t: Transforms) -> np.ndarray:
    if t.rotation:
        image = cv2.rotate(image, _ROTATIONS[t.rotation])
    if t.mirror and t.flip_vertical:
        return cv2.flip(image, -1)
    if t.mirror:
        return cv2.flip(image, 1)
    if t.flip_vertical:
        return cv2.flip(image, 0)
    return image


def transform_points(points: np.ndarray, t: Transforms) -> np.ndarray:
    """Apply the same transforms to normalised landmarks (synthetic source)."""
    p = points.copy()
    x, y = p[:, 0].copy(), p[:, 1].copy()
    if t.rotation == 90:
        p[:, 0], p[:, 1] = 1 - y, x
    elif t.rotation == 180:
        p[:, 0], p[:, 1] = 1 - x, 1 - y
    elif t.rotation == 270:
        p[:, 0], p[:, 1] = y, 1 - x
    if t.mirror:
        p[:, 0] = 1 - p[:, 0]
    if t.flip_vertical:
        p[:, 1] = 1 - p[:, 1]
    return p


class CameraManager:
    """Used by the capture thread; ``select`` may be called from the UI thread."""

    RECONNECT_S = 1.5

    def __init__(self, phone_server=None) -> None:
        self.phone_server = phone_server
        self.spec = SourceSpec("synthetic", "Synthetic demo")
        self.transforms = Transforms()
        self._lock = threading.Lock()
        self._switch = threading.Event()
        self._source: CameraSource | None = None
        self._retry_at = 0
        self._failures = 0
        self._times: deque[int] = deque(maxlen=60)
        self.status = "stopped"
        self.resolution = (0, 0)
        self.decode_ms = 0.0
        self.capture_ms = 0.0
        self.reconnects = 0
        self.read_failures = 0

    def select(self, spec: SourceSpec) -> None:
        """Request a source switch. Never blocks: the capture thread performs it."""
        self.spec = spec
        self._switch.set()

    def start(self) -> None:
        self.status = "connecting"

    def stop(self) -> None:
        with self._lock:
            self._release()
            self.status = "stopped"

    def _release(self) -> None:
        if self._source is not None:
            self._source.close()
            self._source = None
        self._times.clear()

    def read(self) -> tuple[np.ndarray, int, bool, list[Hand] | None] | None:
        with self._lock:
            if self._switch.is_set():
                self._switch.clear()
                self._release()
                self._retry_at = 0
                self.reconnects = self.read_failures = 0
            if self._source is None:
                if now_ns() < self._retry_at:
                    return None
                source = create_source(self.spec, self.phone_server)
                self.status = "connecting"
                if not source.open():
                    source.close()
                    blocked = self.spec.kind == "uvc" and camera_blocked()
                    self._schedule_retry("no camera access (System Settings > Privacy & Security > Camera)"
                                         if blocked else "cannot open source")
                    return None
                self._source = source
                self._failures = 0
            grab = self._source.read()
            if grab is None:
                self._failures += 1
                self.read_failures += 1
                if self.spec.kind == "phone":
                    self.status = "waiting for phone"
                elif self._failures >= 10:
                    self._release()
                    self._schedule_retry("stream lost")
                return None
            self._failures = 0
            if self.status != "live":
                log.info("%s live at %dx%d", self.spec.name, grab.image.shape[1], grab.image.shape[0])
            self.status = "live"
            self.decode_ms = grab.decode_ms
            self._times.append(grab.t_ns)
            t = self.transforms
            start = now_ns()
            image = apply_transforms(grab.image, t)
            # Processing time only; waiting for the sensor's next frame is not latency.
            self.capture_ms = grab.decode_ms + (now_ns() - start) / 1e6
            self.resolution = (image.shape[1], image.shape[0])
            hands = grab.hands
            if hands is not None:
                hands = [Hand(transform_points(h.image, t), h.world, h.handedness, h.image_chirality, h.score)
                         for h in hands]
            return image, grab.t_ns, t.mirror, hands

    def _schedule_retry(self, reason: str) -> None:
        log.warning("%s: %s - retrying", self.spec.name, reason)
        self.status = f"{reason} - retrying"
        self.reconnects += 1
        self._retry_at = now_ns() + int(self.RECONNECT_S * 1e9)

    @property
    def fps(self) -> float:
        times = list(self._times)
        if len(times) < 2 or times[-1] == times[0]:
            return 0.0
        return (len(times) - 1) * 1e9 / (times[-1] - times[0])

    def health(self) -> dict:
        return {"source": self.spec.name, "kind": self.spec.kind, "status": self.status,
                "width": self.resolution[0], "height": self.resolution[1], "fps": self.fps,
                "decode_ms": self.decode_ms, "read_failures": self.read_failures,
                "reconnects": self.reconnects}
