"""Parametric 21-keypoint hand model.

Used for the synthetic demo source, tests and latency benchmarks, so the app can
be exercised without a camera. It is not a substitute for real training data.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Pose:
    curl: tuple[float, float, float, float, float] = (0.2, 0.3, 0.35, 0.4, 0.45)
    spread: float = 0.5                 # 0 = fingers together, 1 = fanned
    pinch: bool = False                 # thumb tip meets index tip
    direction_deg: float = 0.0          # in-image tilt of the hand: 0 = level, +90 = up


POSES: dict[str, Pose] = {
    "rest": Pose(),
    "open_hand": Pose(curl=(0, 0, 0, 0, 0), spread=1.0, direction_deg=20),
    "fist": Pose(curl=(0.8, 1, 1, 1, 1), spread=0.1),
    "tip_pinch": Pose(curl=(0.3, 0.55, 0.25, 0.25, 0.25), pinch=True),
    "wrist_extension": Pose(direction_deg=60),
    "wrist_flexion": Pose(direction_deg=-60),
    "thumb_up": Pose(curl=(0, 1, 1, 1, 1), spread=0.6, direction_deg=180),   # thumb on top
    "pointing_index": Pose(curl=(0.7, 0, 1, 1, 1), spread=0.2),
    "index_middle_extended": Pose(curl=(0.7, 0, 0, 1, 1), spread=0.7),
}

_BASES = np.array([[0.028, 0.025, 0], [0.024, 0.085, 0], [0.002, 0.088, 0], [-0.019, 0.083, 0], [-0.038, 0.072, 0]])
_LENGTHS = ((0.038, 0.030, 0.026), (0.040, 0.025, 0.022), (0.044, 0.028, 0.023),
            (0.040, 0.027, 0.023), (0.032, 0.020, 0.021))
_YAWS = (-0.75, -0.16, -0.02, 0.12, 0.27)


def make_hand(pose: Pose, rng: np.random.Generator | None = None, noise: float = 0.0) -> np.ndarray:
    """Return (21, 3) metric world landmarks, wrist at origin, image-style y-down axes."""
    pts = np.zeros((21, 3))
    for f in range(5):
        base = _BASES[f]
        yaw = _YAWS[f] * (0.35 + 0.65 * pose.spread) if f else _YAWS[0]
        forward = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        down = np.array([0.0, 0.0, -1.0])
        point, bend = base.copy(), 0.0
        pts[1 + 4 * f] = point
        max_bend = (0.5, 0.8, 0.9) if f == 0 else (1.45, 1.7, 1.2)
        for j, length in enumerate(_LENGTHS[f]):
            bend += pose.curl[f] * max_bend[j]
            point = point + length * (np.cos(bend) * forward + np.sin(bend) * down)
            pts[2 + 4 * f + j] = point
    if pose.pinch:
        meet = (pts[4] + pts[8]) / 2
        for tip, chain in ((4, (2, 3, 4)), (8, (6, 7, 8))):
            delta = meet - pts[tip]
            for weight, idx in zip((0.3, 0.65, 1.0), chain):
                pts[idx] += delta * weight
    # Model axes (x lateral, y forward, z normal) to camera axes: forward points along +x when level.
    angle = np.deg2rad(pose.direction_deg)
    forward = np.array([np.cos(angle), -np.sin(angle), 0.0])
    normal = np.array([0.0, 0.0, -1.0])
    lateral = np.cross(forward, normal)
    world = pts @ np.stack([lateral, forward, normal])
    if rng is not None and noise:
        world = world + rng.normal(0, noise, world.shape)
        world -= world[0]
    return world.astype(np.float32)


def jitter(pose: Pose, rng: np.random.Generator) -> Pose:
    curl = tuple(float(np.clip(c + rng.normal(0, 0.05), 0, 1)) for c in pose.curl)
    return replace(pose, curl=curl, direction_deg=pose.direction_deg + rng.normal(0, 6))


def to_image_coords(world: np.ndarray, centre: tuple[float, float] = (0.5, 0.55),
                    scale: float = 3.0, aspect: float = 4 / 3) -> np.ndarray:
    """Orthographic projection into normalised image coordinates."""
    out = world.copy()
    mid = world.mean(0)
    out[:, 0] = centre[0] + (world[:, 0] - mid[0]) * scale / aspect
    out[:, 1] = centre[1] + (world[:, 1] - mid[1]) * scale
    out[:, 2] = world[:, 2] * scale
    return out
