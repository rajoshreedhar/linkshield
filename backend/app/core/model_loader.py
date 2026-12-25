"""Startup-only artifact loader with SHA-256 verification and ONNX Runtime initialization."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import onnxruntime as ort
import shap

from linkshield_ml.export.artifact_manifest import verify_artifact_manifest
from linkshield_ml.features.feature_pipeline import FeaturePipeline
from linkshield_ml.models.calibration import ProbabilityCalibrator
from linkshield_ml.models.char_cnn import CharTokenizer
from linkshield_ml.models.lightgbm_model import load_lightgbm_booster
from linkshield_ml.models.thresholds import load_thresholds


@dataclass
class ModelBundle:
    """Immutable runtime bundle loaded once at FastAPI startup."""

    manifest: dict[str, Any]
    model_version: str
    feature_version: str
    ensemble_weight: float
    feature_pipeline: FeaturePipeline
    feature_descriptions: dict[str, str]
    lightgbm_booster: lgb.Booster
    tree_explainer: shap.TreeExplainer
    onnx_session: ort.InferenceSession
    onnx_input_name: str
    char_tokenizer: CharTokenizer
    lgb_calibrator: ProbabilityCalibrator
    cnn_calibrator: ProbabilityCalibrator
    ensemble_calibrator: ProbabilityCalibrator
    thresholds: dict[str, Any]
    audit_report: dict[str, Any]


def load_model_bundle(artifact_dir: str | Path) -> ModelBundle:
    """Validate manifest checksums and load all required inference artifacts once."""
    root = Path(artifact_dir)
    manifest_path = root / "manifest.json"
    manifest = verify_artifact_manifest(manifest_path)

    schema_data = json.loads((root / manifest["feature_schema"]).read_text(encoding="utf-8"))
    feature_names = tuple(schema_data["feature_names"])
    feature_version = str(schema_data["feature_version"])
    if feature_version != str(manifest["feature_version"]):
        raise ValueError(
            f"Feature version mismatch: manifest={manifest['feature_version']} vs schema={feature_version}"
        )

    feature_pipeline = FeaturePipeline(
        feature_names=feature_names,
        feature_version=feature_version,
    )
    feature_descriptions = {
        str(k): str(v) for k, v in schema_data.get("descriptions", {}).items()
    }

    booster = load_lightgbm_booster(root / manifest["lightgbm_model"])
    tree_explainer = shap.TreeExplainer(booster)

    onnx_session = ort.InferenceSession(
        str(root / manifest["cnn_model"]),
        providers=["CPUExecutionProvider"],
    )
    onnx_input_name = onnx_session.get_inputs()[0].name

    char_tokenizer = CharTokenizer.load(root / manifest["character_vocabulary"])
    if char_tokenizer.sequence_length != int(manifest["sequence_length"]):
        raise ValueError("Tokenizer sequence_length does not match manifest.")

    lgb_cal = ProbabilityCalibrator.load(root / manifest["lightgbm_calibration"])
    cnn_cal = ProbabilityCalibrator.load(root / manifest["cnn_calibration"])
    ens_cal = ProbabilityCalibrator.load(root / manifest["calibration"])
    thresholds = load_thresholds(root / manifest["thresholds"])
    audit_report = json.loads((root / manifest["audit_report"]).read_text(encoding="utf-8"))

    return ModelBundle(
        manifest=manifest,
        model_version=str(manifest["model_version"]),
        feature_version=feature_version,
        ensemble_weight=float(manifest["ensemble_weight"]),
        feature_pipeline=feature_pipeline,
        feature_descriptions=feature_descriptions,
        lightgbm_booster=booster,
        tree_explainer=tree_explainer,
        onnx_session=onnx_session,
        onnx_input_name=onnx_input_name,
        char_tokenizer=char_tokenizer,
        lgb_calibrator=lgb_cal,
        cnn_calibrator=cnn_cal,
        ensemble_calibrator=ens_cal,
        thresholds=thresholds,
        audit_report=audit_report,
    )
