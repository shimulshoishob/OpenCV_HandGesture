"""Build training arrays from recorded sessions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import Profile
from ..protocol.replay import Session
from ..vision.features import FeatureConfig, FeatureExtractor
from .splits import Groups


@dataclass
class Dataset:
    x: np.ndarray            # (N, D), (N, D, T) or (N, 3, 224, 224)
    y: np.ndarray            # profile class indices
    groups: Groups


def load_dataset(sessions: list[Path], profile: Profile, features: FeatureConfig,
                 window: int = 1, image: bool = False, stride: int = 1) -> Dataset:
    """Use labelled frames with a detected hand; labels are matched by gesture key."""
    xs, ys, subjects, ids, reps = [], [], [], [], []
    for folder in sessions:
        session = Session(folder)
        key_of = {g["id"]: g["key"] for g in session.manifest["profile"]["gestures"]}
        extractor = FeatureExtractor(features)
        buffer: deque = deque(maxlen=window)
        last_t = 0.0
        count = 0
        for i, info in enumerate(session.frames):
            row = session.results.get(info["frame_id"])
            if row is None or row["world"] is None:
                continue
            t = info["t_capture_ns"] / 1e9
            if t - last_t > 0.25:
                buffer.clear()
                extractor.reset()
            last_t = t
            sample = None
            if not image:
                world = np.asarray(row["world"], np.float32).reshape(21, 3)
                vector = extractor(world, row["chirality"], t)
                buffer.append(vector)
                if window > 1:
                    while len(buffer) < window:
                        buffer.appendleft(vector)
                    sample = np.stack(buffer, axis=1)
                else:
                    sample = vector
            index = profile.index_of_key(key_of.get(info["label_id"], ""))
            if index is None:
                continue
            count += 1
            if count % stride:
                continue
            if image:
                from ..models.image_backbone import prepare_crop
                frame, _, _ = session.frame(i)
                if frame is None:
                    continue
                sample = prepare_crop(frame, np.asarray(row["img"], np.float32).reshape(21, 3))
            xs.append(sample)
            ys.append(index)
            subjects.append(session.manifest["subject_id"])
            ids.append(f"{session.manifest['subject_id']}/{folder.name}")
            reps.append(info["repetition"])
        session.close()
    if not xs:
        raise ValueError("No labelled frames with a detected hand in the selected sessions")
    return Dataset(np.stack(xs).astype(np.float32), np.asarray(ys, np.int64),
                   Groups(np.asarray(subjects), np.asarray(ids), np.asarray(reps)))
