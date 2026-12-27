"""End-to-end latency profiling across input resolutions and classifier providers."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ..config import AppConfig, Profile
from ..core.events import Hand
from ..core.profiler import summarize
from ..models.classifiers import load_classifier
from ..models.runtime import available_providers
from ..vision.synthetic import POSES, make_hand, to_image_coords
from . import metrics, plots

RESOLUTIONS = ((320, 240), (640, 480), (960, 540), (1280, 720))


def _timed(fn: Callable, runs: int, warmup: int = 10) -> np.ndarray:
    for _ in range(warmup):
        fn()
    out = np.empty(runs)
    for i in range(runs):
        start = time.perf_counter_ns()
        fn()
        out[i] = (time.perf_counter_ns() - start) / 1e6
    return out


def run_benchmark(config: AppConfig, profile: Profile, out_dir: Path, model: str = "demo",
                  image_path: Path | None = None, runs: int = 100,
                  resolutions: tuple = RESOLUTIONS, log: Callable[[str], None] = print) -> list[dict]:
    """Time the landmark and classifier stages separately.

    Without ``image_path`` the frame contains no hand, so only the palm detector
    runs (the worst case when searching); pass a hand photo to measure tracking.
    """
    from ..vision.landmarker import HandLandmarkerWrapper

    if image_path:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read image {image_path}")
    else:
        image = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    rows, samples = [], {}
    for width, height in resolutions:
        frame = cv2.resize(image, (width, height))
        vision = config.vision.model_copy(update={"input_width": width, "input_height": height})
        landmarker = HandLandmarkerWrapper(config.paths.resolve("landmarker_task"), vision)
        clock = iter(range(0, 10**15, 33_000_000))
        found = []
        times = _timed(lambda: found.append(len(landmarker.detect(frame, next(clock), False))), runs)
        landmarker.close()
        label = f"landmark {width}x{height}"
        samples[label] = times
        rows.append({"stage": "landmark", "setting": f"{width}x{height}", "provider": "MediaPipe CPU",
                     "hands": max(found), **summarize(times), "fps": 1000 / float(np.median(times))})
        log(f"{label}: p50 {rows[-1]['p50']:.2f} ms, p95 {rows[-1]['p95']:.2f} ms, hands={max(found)}")
    world = make_hand(POSES["rest"])
    hand = Hand(to_image_coords(world), world, "Right", "Right")
    providers = ["auto"] if model == "demo" else available_providers()
    for provider in providers:
        classifier = load_classifier(model, config.paths.resolve("models"), profile, provider)
        tick = iter(np.arange(1, 10**6) / 30)
        times = _timed(lambda: classifier.predict(hand, image, float(next(tick))), runs)
        name = classifier.provider.replace("ExecutionProvider", "")
        samples[f"classifier {name}"] = times
        rows.append({"stage": "classifier", "setting": model, "provider": classifier.provider, "hands": 1,
                     **summarize(times), "fps": 1000 / float(np.median(times))})
        log(f"classifier {model} [{name}]: p50 {rows[-1]['p50']:.3f} ms, p95 {rows[-1]['p95']:.3f} ms")
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.write_csv(out_dir / "benchmark.csv", rows)
    plots.latency_figures(samples, out_dir)
    log(f"Saved CSV and figures to {out_dir}")
    return rows
