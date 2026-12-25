"""Export PyTorch CharCNN to CPU-compatible ONNX and verify numerical parity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from linkshield_ml.models.char_cnn import CharCNN, predict_char_cnn


def export_char_cnn_to_onnx(
    model: CharCNN,
    output_path: str | Path,
    *,
    sequence_length: int = 256,
    opset_version: int = 18,
) -> Path:
    """Export a trained CharCNN model to a single self-contained ONNX file."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    dummy_input = torch.zeros((2, sequence_length), dtype=torch.long)

    # Export with dynamic batch axis and fixed sequence_length
    torch.onnx.export(
        model,
        (dummy_input,),
        str(out_path),
        input_names=["input_ids"],
        output_names=["probability"],
        dynamic_axes={
            "input_ids": {0: "batch_size"},
            "probability": {0: "batch_size"},
        },
        opset_version=opset_version,
        dynamo=False,
    )

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)
    return out_path


def run_onnx_inference(
    onnx_path: str | Path,
    X_ids: np.ndarray,
) -> np.ndarray:
    """Run CPU-only ONNX Runtime inference on encoded character IDs."""
    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: np.asarray(X_ids, dtype=np.int64)})
    return np.asarray(outputs[0], dtype=np.float64).reshape(-1)


def verify_onnx_parity(
    model: CharCNN,
    onnx_path: str | Path,
    sample_ids: np.ndarray,
    *,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Assert numerical parity between PyTorch and ONNX Runtime CPU outputs."""
    pt_probs = predict_char_cnn(model, sample_ids)
    ort_probs = run_onnx_inference(onnx_path, sample_ids)

    max_abs_diff = float(np.max(np.abs(pt_probs - ort_probs))) if len(pt_probs) > 0 else 0.0
    parity_ok = bool(np.allclose(pt_probs, ort_probs, atol=atol, rtol=1e-4))
    if not parity_ok:
        raise AssertionError(
            f"ONNX parity check failed: max_abs_diff={max_abs_diff:.8f} > atol={atol}"
        )

    return {
        "samples_checked": int(len(sample_ids)),
        "max_abs_diff": round(max_abs_diff, 8),
        "atol": atol,
        "parity_ok": parity_ok,
    }
