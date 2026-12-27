"""Load recorded sessions for playback, training and export."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq


def list_sessions(root: Path) -> list[Path]:
    return sorted((p.parent for p in root.glob("*/*/manifest.json")), reverse=True)


class Session:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder / "manifest.json").read_text())
        self.frames = pq.read_table(self.folder / "frames.parquet").to_pylist()
        rows = pq.read_table(self.folder / "landmarks.parquet").to_pylist()
        self.results: dict[int, dict] = {}
        for row in rows:
            if row["hand_index"] <= 0:
                self.results[row["frame_id"]] = row
        self.rows = rows
        video = self.manifest.get("video")
        self._capture = cv2.VideoCapture(str(self.folder / video)) if video else None
        self._next = 0

    def __len__(self) -> int:
        return len(self.frames)

    def frame(self, i: int) -> tuple[np.ndarray | None, dict, dict | None]:
        """Return ``(image, frame_row, result_row)`` for frame position ``i``."""
        info = self.frames[i]
        image = None
        index = info["video_index"]
        if self._capture is not None and index >= 0:
            if index != self._next:
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = self._capture.read()
            self._next = index + 1
            if not ok:
                image = None
        return image, info, self.results.get(info["frame_id"])

    def errors(self) -> list[int]:
        """Frame positions where a labelled frame was predicted differently."""
        out = []
        for i, info in enumerate(self.frames):
            result = self.results.get(info["frame_id"])
            if info["label_id"] >= 0 and result and result["pred_id"] != info["label_id"]:
                out.append(i)
        return out

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
