"""Convert models to ONNX and derive FP16 / INT8 variants."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import onnx

log = logging.getLogger(__name__)


def export_sklearn(model, n_features: int, path: Path) -> Path:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    proto = convert_sklearn(model, initial_types=[("x", FloatTensorType([1, n_features]))],
                            options={id(estimator): {"zipmap": False}})
    path.write_bytes(proto.SerializeToString())
    return path


def export_lightgbm(model, n_features: int, path: Path) -> Path:
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType

    proto = convert_lightgbm(model, initial_types=[("x", FloatTensorType([1, n_features]))], zipmap=False)
    onnx.save(proto, str(path))
    return path


def export_torch(module, example_shape: tuple[int, ...], path: Path) -> Path:
    import torch

    module.eval().cpu()
    torch.onnx.export(module, torch.zeros(example_shape), str(path), input_names=["x"],
                      output_names=["logits"], opset_version=17, dynamo=False)
    return path


def make_variants(path: Path) -> dict[str, Path]:
    """Write fp16/int8 siblings of ``path``; variants that fail to load are skipped."""
    from .runtime import OnnxModel

    variants = {"fp32": path}
    fp16 = path.with_name(path.stem + "_fp16.onnx")
    int8 = path.with_name(path.stem + "_int8.onnx")

    def to_fp16() -> None:
        from onnxconverter_common import float16
        onnx.save(float16.convert_float_to_float16(onnx.load(str(path)), keep_io_types=True), str(fp16))

    def to_int8() -> None:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        ops = {n.op_type for n in onnx.load(str(path)).graph.node}
        if not ops & {"MatMul", "Gemm", "Conv"}:
            raise ValueError("no quantisable operators (tree ensemble)")
        quantize_dynamic(str(path), str(int8), weight_type=QuantType.QUInt8)

    for name, target, convert in (("fp16", fp16, to_fp16), ("int8", int8, to_int8)):
        try:
            convert()
            model = OnnxModel(target, "CPUExecutionProvider")
            model(np.zeros(model.shape, np.float32))
            variants[name] = target
        except Exception as error:
            log.info("%s variant skipped: %s", name, error)
            target.unlink(missing_ok=True)
    return variants
