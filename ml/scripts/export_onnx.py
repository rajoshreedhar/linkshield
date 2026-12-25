"""Export trained CharCNN to ONNX, verify PyTorch parity, and build manifest.json."""

from __future__ import annotations

import json
from pathlib import Path
import torch
import yaml

from linkshield_ml.datasets.loader import load_dataset
from linkshield_ml.export.artifact_manifest import (
    build_artifact_manifest,
    verify_artifact_manifest,
)
from linkshield_ml.export.onnx_export import export_char_cnn_to_onnx, verify_onnx_parity
from linkshield_ml.models.char_cnn import CharCNN, CharTokenizer


def main() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    ds_cfg = yaml.safe_load((ml_root / "configs" / "dataset.yaml").read_text(encoding="utf-8"))
    cnn_cfg = yaml.safe_load((ml_root / "configs" / "cnn.yaml").read_text(encoding="utf-8"))
    lgb_cfg = yaml.safe_load((ml_root / "configs" / "lightgbm.yaml").read_text(encoding="utf-8"))
    ens_cfg = yaml.safe_load((ml_root / "configs" / "ensemble.yaml").read_text(encoding="utf-8"))

    artifacts_dir = ml_root / "artifacts"
    cnn_dir = artifacts_dir / "cnn"
    tokenizer = CharTokenizer.load(cnn_dir / "vocabulary.json")
    checkpoint = torch.load(cnn_dir / "model.pt", map_location="cpu", weights_only=True)

    model = CharCNN(**checkpoint["architecture"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    onnx_path = export_char_cnn_to_onnx(
        model,
        cnn_dir / "linkshield_cnn.onnx",
        sequence_length=tokenizer.sequence_length,
    )

    df = load_dataset(ml_root / ds_cfg["output_path"])
    sample_urls = df["url"].astype(str).head(64).tolist()
    sample_ids = tokenizer.encode_batch(sample_urls)
    parity = verify_onnx_parity(model, onnx_path, sample_ids, atol=1e-5)
    (cnn_dir / "onnx_parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")

    ens_meta = json.loads((artifacts_dir / "ensemble_config.json").read_text(encoding="utf-8"))
    manifest = build_artifact_manifest(
        artifacts_dir,
        model_version=str(ens_cfg["model_version"]),
        feature_version=str(ens_cfg["feature_version"]),
        dataset_version=str(ds_cfg["dataset_version"]),
        ensemble_weight=float(ens_meta["alpha"]),
        sequence_length=tokenizer.sequence_length,
        seed=int(ens_cfg["seed"]),
        validation_strategy="stratified_group_kfold",
        training_config={
            "lightgbm": lgb_cfg,
            "cnn": cnn_cfg,
            "ensemble": ens_cfg,
        },
    )
    verify_artifact_manifest(artifacts_dir / "manifest.json")

    print(
        f"Exported ONNX -> {onnx_path} (max_abs_diff={parity['max_abs_diff']:.8f}) "
        f"and verified manifest.json ({len(manifest['checksums'])} checksums)."
    )


if __name__ == "__main__":
    main()
