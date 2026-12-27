"""Rolling per-stage latency statistics."""

from __future__ import annotations

import threading
from collections import defaultdict, deque

import numpy as np


class LatencyProfiler:
    """Keep a sliding window of samples per stage and summarise p50/p95/p99."""

    def __init__(self, window: int = 300) -> None:
        self._window = window
        self._samples: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=self._window))
        self._lock = threading.Lock()

    def add(self, stage: str, milliseconds: float) -> None:
        with self._lock:
            self._samples[stage].append(milliseconds)

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()

    def summary(self) -> dict[str, dict[str, float]]:
        with self._lock:
            snapshot = {k: np.asarray(v) for k, v in self._samples.items() if v}
        return {stage: summarize(values) for stage, values in snapshot.items()}


def summarize(values: np.ndarray | list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    p50, p95, p99 = np.percentile(arr, [50, 95, 99])
    return {"mean": float(arr.mean()), "p50": float(p50), "p95": float(p95), "p99": float(p99), "n": int(arr.size)}
