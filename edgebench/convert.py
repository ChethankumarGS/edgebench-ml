"""PyTorch -> ONNX export and ONNX dynamic INT8 quantization."""
from pathlib import Path

import torch


def export_onnx(model, example, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, example, str(path),
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    return path


def quantize_int8(onnx_path: Path, out_path: Path) -> Path:
    """Dynamic weight quantization (INT8) with onnxruntime.

    Only MatMul/Gemm nodes are quantized: ONNX Runtime CPU has no ConvInteger kernel,
    so Conv layers of the CNN stay FP32.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic
    out_path = Path(out_path)
    quantize_dynamic(str(onnx_path), str(out_path), weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gemm"])
    return out_path
