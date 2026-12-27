import threading

import numpy as np
import pytest

from ninapro_cv_lab.config import SmoothingConfig
from ninapro_cv_lab.core.queues import LatestQueue
from ninapro_cv_lab.models.smoothing import UNKNOWN, TemporalSmoother

A, B = np.array([0.9, 0.1]), np.array([0.1, 0.9])


def test_queue_drops_oldest_and_never_blocks():
    queue = LatestQueue(1)
    for i in range(100):
        queue.put(i)
    assert len(queue) == 1 and queue.dropped == 99
    assert queue.get(0) == 99
    assert queue.get(0.01) is None


def test_queue_wakes_waiting_consumer():
    queue, got = LatestQueue(1), []
    thread = threading.Thread(target=lambda: got.append(queue.get(2)))
    thread.start()
    queue.put("x")
    thread.join(3)
    assert got == ["x"]


@pytest.mark.parametrize("method", ["ema", "majority", "hysteresis"])
def test_smoother_suppresses_single_frame_flicker(method):
    smoother = TemporalSmoother(SmoothingConfig(method=method, ema_alpha=0.3, window=5, hold_frames=3,
                                                confidence_threshold=0.5))
    for _ in range(6):
        smoother(A)
    assert smoother(B)[0] == 0
    for _ in range(10):
        index = smoother(B)[0]
    assert index == 1


def test_low_confidence_is_unknown():
    smoother = TemporalSmoother(SmoothingConfig(enabled=False, confidence_threshold=0.8))
    assert smoother(np.array([0.5, 0.5]))[0] == UNKNOWN
