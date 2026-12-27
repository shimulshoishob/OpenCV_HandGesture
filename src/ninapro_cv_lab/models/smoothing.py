"""Temporal smoothing and confidence gating."""

from __future__ import annotations

from collections import deque

import numpy as np

from ..config import SmoothingConfig

UNKNOWN = -1


class TemporalSmoother:
    """EMA, sliding-window majority vote or hysteresis latch over class probabilities."""

    def __init__(self, config: SmoothingConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self._ema: np.ndarray | None = None
        self._window: deque[int] = deque()
        self._latched = UNKNOWN
        self._candidate = UNKNOWN
        self._count = 0

    def gate(self, probs: np.ndarray) -> int:
        """Argmax of ``probs`` or ``UNKNOWN`` below the confidence threshold."""
        best = int(np.argmax(probs))
        return best if probs[best] >= self.config.confidence_threshold else UNKNOWN

    def __call__(self, probs: np.ndarray) -> tuple[int, float, np.ndarray]:
        """Return ``(class_index, confidence, smoothed_probs)``."""
        cfg = self.config
        if not cfg.enabled:
            return self.gate(probs), float(probs.max()), probs
        if cfg.method == "ema":
            if self._ema is None or self._ema.shape != probs.shape:
                self._ema = probs.astype(np.float64)
            else:
                self._ema = cfg.ema_alpha * probs + (1 - cfg.ema_alpha) * self._ema
            return self.gate(self._ema), float(self._ema.max()), self._ema.astype(np.float32)
        if cfg.method == "majority":
            self._window.append(self.gate(probs))
            while len(self._window) > cfg.window:
                self._window.popleft()
            values = list(self._window)
            # Ties go to the most recent vote, which keeps lag minimal.
            winner = max(reversed(values), key=values.count)
            conf = float(probs[winner]) if winner >= 0 else float(probs.max())
            return winner, conf, probs
        current = self.gate(probs)
        if current == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = current, 1
        if self._count >= cfg.hold_frames:
            self._latched = self._candidate
        conf = float(probs[self._latched]) if self._latched >= 0 else float(probs.max())
        return self._latched, conf, probs
