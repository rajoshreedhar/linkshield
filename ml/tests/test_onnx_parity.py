"""Unit tests for CharCNN ONNX export, ONNX Runtime parity, and manifest checksums."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from linkshield_ml.export import (
    export_char_cnn_to_onnx,
    run_onnx_inference,
    verify_artifact_manifest,
    verify_onnx_parity,
)
from linkshield_ml.models.char_cnn import CharCNN, CharTokenizer


def test_onnx_export_and_pytorch_parity(tmp_path: Path) -> None:
    tokenizer = CharTokenizer(sequence_length=256)
    model = CharCNN(vocab_size=tokenizer.vocab_size)
    model.eval()

    onnx_path = export_char_cnn_to_onnx(
        model,
        tmp_path / "test_cnn.onnx",
        sequence_length=256,
    )
    assert onnx_path.exists()

    urls = [
        "https://example.com/login",
        "http://paypal.com@192.168.1.5:8080/verify?token=abc",
        "https://xn--80ak6aa92e.com/signin",
    ]
    sample_ids = tokenizer.encode_batch(urls)
    parity = verify_onnx_parity(model, onnx_path, sample_ids, atol=1e-5)
    assert parity["parity_ok"] is True
    assert parity["max_abs_diff"] < 1e-5

    # Dynamic batch size check (batch=1)
    single = run_onnx_inference(onnx_path, sample_ids[:1])
    assert single.shape == (1,)
    assert 0.0 <= float(single[0]) <= 1.0


def test_production_manifest_if_present() -> None:
    manifest_path = Path(__file__).resolve().parents[1] / "artifacts" / "manifest.json"
    if manifest_path.exists():
        manifest = verify_artifact_manifest(manifest_path)
        assert manifest["model_version"] == "1.0.0"
        assert "cnn/linkshield_cnn.onnx" in manifest["checksums"]
