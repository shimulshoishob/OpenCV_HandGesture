"""Scale/position invariant hand representation and kinematic features.

Layout of the static feature vector (94 values):
    60  landmarks 1..20 in the palm frame, scaled by palm size
    15  joint flexion angles (radians), three per finger
     5  fingertip to palm-centre distances
     4  thumb tip to other fingertip distances
     4  finger spread angles
     6  palm orientation (forward and normal axes in the camera frame)
Temporal mode appends 30 values: fingertip velocity and acceleration.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 5, 9, 17
TIPS = (4, 8, 12, 16, 20)
CHAINS = tuple(tuple([0, *range(1 + 4 * f, 5 + 4 * f)]) for f in range(5))
CONNECTIONS = tuple((c[i], c[i + 1]) for c in CHAINS for i in range(4)) + ((5, 9), (9, 13), (13, 17))


class FeatureConfig(BaseModel):
    align_orientation: bool = True    # express shape in the local palm frame
    use_orientation: bool = True      # keep palm direction (needed for wrist movements)
    use_temporal: bool = False

    @property
    def size(self) -> int:
        return 88 + (6 if self.use_orientation else 0) + (30 if self.use_temporal else 0)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


def canonical(points: np.ndarray, chirality: str = "Right") -> np.ndarray:
    """Wrist-centred, palm-scaled points; "Left" pixel chirality is mirrored to "Right"."""
    pts = np.asarray(points, dtype=np.float64) - points[WRIST]
    if chirality == "Left":
        pts[:, 0] = -pts[:, 0]
    return pts / (np.linalg.norm(pts[MIDDLE_MCP]) + 1e-9)


def palm_basis(pts: np.ndarray) -> np.ndarray:
    """Rows are the palm axes: lateral, forward (wrist to middle MCP), normal."""
    forward = _unit(pts[MIDDLE_MCP] - pts[WRIST])
    across = pts[INDEX_MCP] - pts[PINKY_MCP]
    across = _unit(across - forward * np.dot(across, forward))
    return np.stack([across, forward, np.cross(across, forward)])


def joint_angles(pts: np.ndarray) -> np.ndarray:
    """Flexion angle at the three joints of each finger (0 = straight)."""
    chains = pts[np.asarray(CHAINS)]                      # (5, 5, 3)
    bones = np.diff(chains, axis=1)                       # (5, 4, 3)
    bones /= np.linalg.norm(bones, axis=2, keepdims=True) + 1e-9
    cos = np.clip((bones[:, :-1] * bones[:, 1:]).sum(-1), -1.0, 1.0)
    return np.arccos(cos).ravel()


def tip_palm_distances(pts: np.ndarray) -> np.ndarray:
    centre = pts[[WRIST, INDEX_MCP, MIDDLE_MCP, 13, PINKY_MCP]].mean(0)
    return np.linalg.norm(pts[list(TIPS)] - centre, axis=1)


def spread_angles(pts: np.ndarray) -> np.ndarray:
    dirs = [_unit(pts[c[4]] - pts[c[1]]) for c in CHAINS]
    return np.array([np.arccos(np.clip(np.dot(a, b), -1, 1)) for a, b in zip(dirs, dirs[1:])])


def static_features(points: np.ndarray, chirality: str = "Right",
                    config: FeatureConfig | None = None) -> np.ndarray:
    config = config or FeatureConfig()
    pts = canonical(points, chirality)
    basis = palm_basis(pts)
    shape = pts @ basis.T if config.align_orientation else pts
    parts = [
        shape[1:].ravel(),
        joint_angles(pts),
        tip_palm_distances(pts),
        np.linalg.norm(pts[list(TIPS[1:])] - pts[TIPS[0]], axis=1),
        spread_angles(pts),
    ]
    if config.use_orientation:
        parts.append(basis[1:].ravel())
    return np.concatenate(parts).astype(np.float32)


class FeatureExtractor:
    """Stateful extractor adding short-window velocity/acceleration when enabled."""

    def __init__(self, config: FeatureConfig | None = None) -> None:
        self.config = config or FeatureConfig()
        self._history: list[tuple[np.ndarray, float]] = []

    def reset(self) -> None:
        self._history.clear()

    def __call__(self, points: np.ndarray, chirality: str, t_seconds: float) -> np.ndarray:
        static = static_features(points, chirality, self.config)
        if not self.config.use_temporal:
            return static
        tips = canonical(points, chirality)[list(TIPS)].ravel()
        if self._history and not 0 < t_seconds - self._history[-1][1] < 0.25:
            self._history.clear()
        self._history = [*self._history[-2:], (tips, t_seconds)]
        velocity = accel = np.zeros(15)
        if len(self._history) >= 2:
            (p1, t1), (p2, t2) = self._history[-2:]
            velocity = (p2 - p1) / (t2 - t1)
            if len(self._history) == 3:
                p0, t0 = self._history[0]
                accel = (velocity - (p1 - p0) / (t1 - t0)) / (t2 - t1)
        # Scaled so both sit near unit range.
        return np.concatenate([static, velocity * 0.1, accel * 0.01]).astype(np.float32)
