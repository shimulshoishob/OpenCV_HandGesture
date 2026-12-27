"""ONNX Runtime wrapper with automatic execution-provider selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

PROVIDER_PRIORITY = ("CoreMLExecutionProvider", "CUDAExecutionProvider",
                     "DmlExecutionProvider", "CPUExecutionProvider")


def available_providers() -> list[str]:
    present = set(ort.get_available_providers())
    return [p for p in PROVIDER_PRIORITY if p in present]


class OnnxModel:
    """Single-input ONNX model returning class probabilities."""

    def __init__(self, path: Path, provider: str = "auto", threads: int = 1) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        chosen = available_providers() if provider == "auto" else [provider]
        if "CPUExecutionProvider" not in chosen:
            chosen.append("CPUExecutionProvider")
        try:
            self.session = ort.InferenceSession(str(path), options, providers=chosen)
            self._warmup()
        except Exception:
            self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            self._warmup()
        self.provider = self.session.get_providers()[0]
        self.path = Path(path)

    def _warmup(self) -> None:
        meta = self.session.get_inputs()[0]
        self.input_name = meta.name
        self.dtype = np.float16 if "float16" in meta.type else np.float32
        self.shape = [d if isinstance(d, int) and d > 0 else 1 for d in meta.shape]
        self.session.run(None, {self.input_name: np.zeros(self.shape, self.dtype)})

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Run one sample (with batch axis) and return a 1-D probability vector."""
        outputs = self.session.run(None, {self.input_name: x.astype(self.dtype, copy=False)})
        scores = np.asarray(outputs[-1], dtype=np.float32)[0]     # sklearn graphs put probabilities last
        if scores.min() < 0 or abs(float(scores.sum()) - 1) > 1e-2:
            scores = np.exp(scores - scores.max())
            scores /= scores.sum()
        return scores
