"""Lossless session logging on a background writer thread.

Layout: ``sessions/<subject>/<timestamp>/`` with ``manifest.json``,
``frames.parquet`` (every captured frame), ``landmarks.parquet`` (every processed
frame) and an optional video.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import queue
import re
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .. import __version__
from ..config import ROOT, Profile
from ..core.events import FramePacket, ResultPacket

FRAME_SCHEMA = pa.schema([
    ("frame_id", pa.int64()), ("t_capture_ns", pa.int64()), ("video_index", pa.int64()),
    ("label_id", pa.int32()), ("repetition", pa.int32()), ("phase", pa.string()),
])


def _result_schema() -> pa.Schema:
    fields = [("frame_id", pa.int64()), ("t_capture_ns", pa.int64()), ("t_done_ns", pa.int64()),
              ("label_id", pa.int32()), ("repetition", pa.int32()), ("phase", pa.string()),
              ("hand_index", pa.int32()), ("handedness", pa.string()), ("chirality", pa.string()),
              ("score", pa.float32()), ("pred_id", pa.int32()), ("raw_pred_id", pa.int32()),
              ("confidence", pa.float32()), ("probs", pa.list_(pa.float32())),
              ("landmark_ms", pa.float32()), ("inference_ms", pa.float32())]
    for prefix in ("img", "world", "norm"):
        fields.append((prefix, pa.list_(pa.float32())))       # 63 values: 21 x (x, y, z)
    return pa.schema(fields)


RESULT_SCHEMA = _result_schema()


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_") or "anonymous"


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=2, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


class SessionRecorder:
    """Queue packets from the pipeline and write them without blocking it."""

    CHUNK = 256

    def __init__(self, root: Path, subject: str, profile: Profile, meta: dict,
                 save_video: bool = True, lossless: bool = False, also_csv: bool = False,
                 queue_size: int = 600) -> None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.folder = root / safe_name(subject) / stamp
        suffix = 1
        while self.folder.exists():
            suffix += 1
            self.folder = root / safe_name(subject) / f"{stamp}_{suffix}"
        self.folder.mkdir(parents=True)
        self.profile = profile
        self.save_video = save_video
        self.lossless = lossless
        self.also_csv = also_csv
        self.dropped = 0
        self.frames_written = 0
        self.error: str | None = None
        self.manifest = {
            "app_version": __version__, "git_commit": git_commit(), "subject_id": subject,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "platform": platform.platform(),
            "clock": "time.perf_counter_ns", "t0_perf_ns": time.perf_counter_ns(),
            "t0_unix_ns": time.time_ns(), "profile": profile.model_dump(), **meta,
        }
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._thread = threading.Thread(target=self._run, name="writer", daemon=True)
        self._thread.start()

    def add_frame(self, packet: FramePacket) -> None:
        self._offer(("frame", packet))

    def add_result(self, result: ResultPacket, normalized: list[np.ndarray]) -> None:
        self._offer(("result", result, normalized))

    def _offer(self, item: tuple) -> None:
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self.dropped += 1      # disk cannot keep up; reported in the manifest

    def close(self) -> Path:
        self._queue.put(None)
        self._thread.join()
        return self.folder

    def _run(self) -> None:
        frames: list[dict] = []
        results: list[dict] = []
        frame_writer = pq.ParquetWriter(self.folder / "frames.parquet", FRAME_SCHEMA)
        result_writer = pq.ParquetWriter(self.folder / "landmarks.parquet", RESULT_SCHEMA)
        video: cv2.VideoWriter | None = None
        video_size = (0, 0)
        first_ns = last_ns = 0
        try:
            while (item := self._queue.get()) is not None:
                if item[0] == "frame":
                    packet: FramePacket = item[1]
                    first_ns, last_ns = first_ns or packet.t_capture_ns, packet.t_capture_ns
                    index = -1
                    if self.save_video:
                        size = (packet.image.shape[1], packet.image.shape[0])
                        if video is None:
                            video, video_size = self._open_video(size, self.manifest.get("camera", {})), size
                        image = packet.image if size == video_size else cv2.resize(packet.image, video_size)
                        video.write(image)
                        index = self.frames_written
                    self.frames_written += 1
                    frames.append({"frame_id": packet.frame_id, "t_capture_ns": packet.t_capture_ns,
                                   "video_index": index, "label_id": packet.label.gesture_id,
                                   "repetition": packet.label.repetition, "phase": packet.label.phase})
                else:
                    results.extend(self._rows(item[1], item[2]))
                if len(frames) >= self.CHUNK:
                    frame_writer.write_table(pa.Table.from_pylist(frames, FRAME_SCHEMA))
                    frames.clear()
                if len(results) >= self.CHUNK:
                    result_writer.write_table(pa.Table.from_pylist(results, RESULT_SCHEMA))
                    results.clear()
        except Exception as error:     # surfaced to the UI; keep what was written
            self.error = str(error)
            while self._queue.get() is not None:
                pass
        finally:
            if frames:
                frame_writer.write_table(pa.Table.from_pylist(frames, FRAME_SCHEMA))
            if results:
                result_writer.write_table(pa.Table.from_pylist(results, RESULT_SCHEMA))
            frame_writer.close()
            result_writer.close()
            if video is not None:
                video.release()
            seconds = (last_ns - first_ns) / 1e9
            self.manifest.update(frames=self.frames_written, dropped_by_writer=self.dropped,
                                 duration_s=seconds, error=self.error,
                                 recorded_fps=(self.frames_written - 1) / seconds if seconds else None)
            (self.folder / "manifest.json").write_text(json.dumps(self.manifest, indent=2))
            if self.also_csv:
                for name in ("frames", "landmarks"):
                    export_csv(self.folder / f"{name}.parquet", self.folder / f"{name}.csv")

    def _open_video(self, size: tuple[int, int], camera: dict) -> cv2.VideoWriter:
        name, code = ("video.avi", "FFV1") if self.lossless else ("video.mp4", "mp4v")
        fps = camera.get("fps") or 30.0
        writer = cv2.VideoWriter(str(self.folder / name), cv2.VideoWriter_fourcc(*code), fps, size)
        if not writer.isOpened():
            raise RuntimeError(f"Cannot open video writer ({code})")
        self.manifest["video"] = name
        return writer

    def _rows(self, result: ResultPacket, normalized: list[np.ndarray]) -> list[dict]:
        ids = [g.id for g in self.profile.gestures]
        frame = result.frame
        base = {"frame_id": frame.frame_id, "t_capture_ns": frame.t_capture_ns,
                "t_done_ns": result.t_done_ns, "label_id": frame.label.gesture_id,
                "repetition": frame.label.repetition, "phase": frame.label.phase,
                "pred_id": ids[result.class_index] if 0 <= result.class_index < len(ids) else -1,
                "raw_pred_id": ids[result.raw_index] if 0 <= result.raw_index < len(ids) else -1,
                "confidence": result.confidence,
                "probs": None if result.probs is None else result.probs.tolist(),
                "landmark_ms": result.landmark_ms, "inference_ms": result.inference_ms}
        if not result.hands:      # keep the row so missed detections stay visible
            return [{**base, "hand_index": -1, "handedness": "", "chirality": "", "score": 0.0,
                     "img": None, "world": None, "norm": None}]
        return [{**base, "hand_index": i, "handedness": h.handedness, "chirality": h.image_chirality,
                 "score": h.score, "img": h.image.ravel().tolist(), "world": h.world.ravel().tolist(),
                 "norm": n.astype(np.float32).ravel().tolist()}
                for i, (h, n) in enumerate(zip(result.hands, normalized))]


def export_csv(parquet_path: Path, csv_path: Path) -> None:
    table = pq.read_table(parquet_path)
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(table.column_names)
        for row in table.to_pylist():
            writer.writerow([json.dumps(v) if isinstance(v, list) else v for v in row.values()])
