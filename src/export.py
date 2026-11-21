"""ONNX export and optional ONNX Runtime dynamic INT8 quantization helpers."""

from pathlib import Path
import sys
from typing import Dict
import numpy as np
import torch
import torch.nn as nn

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def export_onnx_model(model: nn.Module, output_path: str, input_dim: int, seq_len: int = 30) -> str:
    """Exports a CPU model with dynamic batch/time axes and returns its path."""
    model = model.cpu().eval()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sample = torch.zeros(1, seq_len, input_dim, dtype=torch.float32)
    # The TorchScript exporter honours dynamic_axes and writes shape metadata that ONNX
    # Runtime quantization accepts. PyTorch's fused Transformer fast path has no ONNX
    # symbolic, so it is disabled while tracing.
    fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad():
            torch.onnx.export(
                model, sample, str(destination), input_names=["keypoints"], output_names=["logits"],
                dynamic_axes={"keypoints": {0: "batch", 1: "frames"}, "logits": {0: "batch"},},
                opset_version=18, dynamo=False,
            )
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
    return str(destination)


def quantize_onnx_dynamic(onnx_path: str, output_path: str) -> Dict[str, str]:
    """Dynamically quantizes ONNX weights to INT8 when onnxruntime is installed."""
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as error:
        raise RuntimeError("ONNX Runtime is optional; install onnx and onnxruntime to quantize exports.") from error
    quantize_dynamic(onnx_path, output_path, weight_type=QuantType.QInt8)
    return {"onnx_path": onnx_path, "quantized_path": output_path}


class ONNXRuntimeClassifier:
    """CPU ONNX Runtime session exposing a scikit-learn style predict() for the latency profiler."""

    def __init__(self, onnx_path: str):
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("ONNX Runtime is optional; install onnxruntime to run exported models.") from error
        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    def predict(self, keypoints: np.ndarray) -> np.ndarray:
        keypoints = np.asarray(keypoints, dtype=np.float32)
        if keypoints.ndim == 2:
            keypoints = keypoints[None]
        return self.session.run(["logits"], {"keypoints": keypoints})[0]


@torch.no_grad()
def compare_with_pytorch(model: nn.Module, runtime: ONNXRuntimeClassifier, keypoints: np.ndarray) -> Dict[str, float]:
    """Measures logit deviation and Top-1 agreement between PyTorch and an ONNX runtime."""
    model = model.cpu().eval()
    reference = model(torch.from_numpy(np.asarray(keypoints, dtype=np.float32))).numpy()
    candidate = runtime.predict(keypoints)
    return {
        "max_abs_logit_diff": float(np.max(np.abs(reference - candidate))),
        "top_1_agreement": float(np.mean(reference.argmax(1) == candidate.argmax(1))),
    }
