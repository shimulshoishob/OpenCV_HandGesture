"""Threaded capture -> landmark -> inference pipeline with drop-oldest queues.

The UI thread only reads the newest :class:`ResultPacket` from ``output``.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable

from ..config import AppConfig, Profile
from ..models.classifiers import GestureClassifier, load_classifier
from ..models.smoothing import UNKNOWN, TemporalSmoother
from ..vision.features import canonical
from .clock import ms_between, now_ns
from .events import FramePacket, Label, ResultPacket
from .profiler import LatencyProfiler
from .queues import LatestQueue

log = logging.getLogger(__name__)


class Pipeline:
    """Own the worker threads. Attributes may be swapped live from the UI thread."""

    def __init__(self, config: AppConfig, profile: Profile, camera) -> None:
        self.config = config
        self.camera = camera                       # CameraManager
        self.profile = profile
        self.profiler = LatencyProfiler()
        self.smoother = TemporalSmoother(config.smoothing)
        self.classifier: GestureClassifier = load_classifier("demo", Path(), profile)
        self.recorder = None
        self.publisher = None
        self.label_provider: Callable[[int], Label] | None = None
        self.error: str | None = None
        self._frames: LatestQueue[FramePacket] = LatestQueue(1)
        self._hands: LatestQueue[ResultPacket] = LatestQueue(1)
        self.output: LatestQueue[ResultPacket] = LatestQueue(1)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._classifier_lock = threading.Lock()
        self._vision_dirty = threading.Event()

    @property
    def running(self) -> bool:
        return bool(self._threads)

    @property
    def dropped(self) -> int:
        return self._frames.dropped + self._hands.dropped

    def set_model(self, name: str, profile: Profile) -> None:
        """Swap classifier/profile atomically; raises if the model cannot be loaded."""
        classifier = load_classifier(name, self.config.paths.resolve("models"), profile, self.config.provider)
        with self._classifier_lock:
            self.classifier, self.profile = classifier, profile
            self.smoother.reset()

    def reload_vision(self) -> None:
        self._vision_dirty.set()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self.error = None
        for queue_ in (self._frames, self._hands, self.output):
            queue_.clear()
            queue_.dropped = 0
        self.profiler.reset()
        self.smoother.reset()
        self.camera.start()
        self._threads = [threading.Thread(target=target, name=name, daemon=True) for name, target in (
            ("capture", self._capture), ("landmark", self._landmark), ("inference", self._inference))]
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=5)
        self._threads = []
        self.camera.stop()

    def _capture(self) -> None:
        frame_id = 0
        while not self._stop.is_set():
            grabbed = self.camera.read()
            if grabbed is None:
                self._stop.wait(0.005)
                continue
            image, stamp, mirrored, hands = grabbed
            packet = FramePacket(frame_id, image, stamp, mirrored, hands=hands,
                                 capture_ms=self.camera.capture_ms)
            if self.label_provider is not None:
                packet.label = self.label_provider(stamp)
            if (recorder := self.recorder) is not None:
                recorder.add_frame(packet)          # every frame, before any dropping
            self._frames.put(packet)
            frame_id += 1

    def _landmark(self) -> None:
        landmarker = None
        failed = False
        while not self._stop.is_set():
            packet = self._frames.get(timeout=0.1)
            if packet is None:
                continue
            start = now_ns()
            hands = packet.hands
            if hands is None:
                if self._vision_dirty.is_set():
                    self._vision_dirty.clear()
                    failed = False
                    if landmarker is not None:
                        landmarker.close()
                        landmarker = None
                try:
                    if landmarker is None and not failed:
                        from ..vision.landmarker import HandLandmarkerWrapper
                        landmarker = HandLandmarkerWrapper(
                            self.config.paths.resolve("landmarker_task"), self.config.vision)
                        start = now_ns()
                    hands = landmarker.detect(packet.image, packet.t_capture_ns, packet.mirrored) if landmarker else []
                except Exception as error:
                    failed = landmarker is None
                    self.error = f"Landmarker: {error}"
                    log.exception("landmark stage")
                    hands = []
            self._hands.put(ResultPacket(packet, hands, landmark_ms=ms_between(start, now_ns())))
        if landmarker is not None:
            landmarker.close()

    def _inference(self) -> None:
        while not self._stop.is_set():
            result = self._hands.get(timeout=0.1)
            if result is None:
                continue
            start = now_ns()
            try:
                self.infer(result)
            except Exception as error:
                self.error = f"Inference: {error}"
                log.exception("inference stage")
            result.t_done_ns = now_ns()
            result.inference_ms = ms_between(start, result.t_done_ns)
            self.profiler.add("capture", result.frame.capture_ms)
            self.profiler.add("landmark", result.landmark_ms)
            self.profiler.add("inference", result.inference_ms)
            if (recorder := self.recorder) is not None:
                recorder.add_result(result, [canonical(h.world, h.image_chirality) for h in result.hands])
            if self.publisher is not None:
                self.publisher.publish(result, self.profile)
            self.output.put(result)

    def infer(self, result: ResultPacket) -> None:
        """Classify the first detected hand and apply temporal smoothing."""
        with self._classifier_lock:
            if not result.hands:
                self.smoother.reset()
                self.classifier.reset()
                result.class_index = result.raw_index = UNKNOWN
                return
            probs = self.classifier.predict(result.hands[0], result.frame.image,
                                            result.frame.t_capture_ns / 1e9)
            result.probs = probs
            result.raw_index = self.smoother.gate(probs)
            result.class_index, result.confidence, result.smoothed = self.smoother(probs)
