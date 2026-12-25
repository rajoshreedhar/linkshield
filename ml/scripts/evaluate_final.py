"""Evaluate the verified production artifact bundle ONCE on the untouched group-disjoint test set."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import yaml

from linkshield_ml.datasets.loader import load_dataset
from linkshield_ml.evaluation.grouped_cv import split_dev_test_grouped
from linkshield_ml.evaluation.metrics import compute_classification_metrics
from linkshield_ml.export.artifact_manifest import verify_artifact_manifest
from linkshield_ml.export.onnx_export import run_onnx_inference
from linkshield_ml.features.feature_pipeline import FeaturePipeline
from linkshield_ml.models.calibration import ProbabilityCalibrator
from linkshield_ml.models.char_cnn import CharTokenizer
from linkshield_ml.models.ensemble import combine_probabilities
from linkshield_ml.models.lightgbm_model import load_lightgbm_booster, predict_lightgbm
from linkshield_ml.models.thresholds import classify_probability, load_thresholds


def main() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    ds_cfg = yaml.safe_load((ml_root / "configs" / "dataset.yaml").read_text(encoding="utf-8"))
    ens_cfg = yaml.safe_load((ml_root / "configs" / "ensemble.yaml").read_text(encoding="utf-8"))

    artifacts_dir = ml_root / "artifacts"
    manifest = verify_artifact_manifest(artifacts_dir / "manifest.json")

    df = load_dataset(ml_root / ds_cfg["output_path"])
    _dev_df, test_df, split_meta = split_dev_test_grouped(
        df,
        n_splits=int(ens_cfg["n_splits"]),
        test_fold_index=int(ens_cfg["test_fold_index"]),
        random_state=int(ens_cfg["seed"]),
    )

    schema = json.loads((artifacts_dir / manifest["feature_schema"]).read_text(encoding="utf-8"))
    pipeline = FeaturePipeline(
        feature_names=tuple(schema["feature_names"]),
        feature_version=str(schema["feature_version"]),
    )
    X_test = pipeline.transform_batch(test_df["url"].astype(str).tolist())
    y_test = test_df["label"].to_numpy(dtype=np.int64)

    booster = load_lightgbm_booster(artifacts_dir / manifest["lightgbm_model"])
    tokenizer = CharTokenizer.load(artifacts_dir / manifest["character_vocabulary"])
    X_test_ids = tokenizer.encode_batch(test_df["url"].astype(str).tolist())

    lgb_cal = ProbabilityCalibrator.load(artifacts_dir / manifest["lightgbm_calibration"])
    cnn_cal = ProbabilityCalibrator.load(artifacts_dir / manifest["cnn_calibration"])
    ens_cal = ProbabilityCalibrator.load(artifacts_dir / manifest["calibration"])
    thresholds = load_thresholds(artifacts_dir / manifest["thresholds"])

    lgb_probs = lgb_cal.predict(predict_lightgbm(booster, X_test))
    cnn_probs = cnn_cal.predict(run_onnx_inference(artifacts_dir / manifest["cnn_model"], X_test_ids))
    blended = combine_probabilities(lgb_probs, cnn_probs, float(manifest["ensemble_weight"]))
    final_probs = ens_cal.predict(blended)

    t_susp = float(thresholds["suspicious"])
    t_high = float(thresholds["high_risk"])

    verdicts = [classify_probability(float(p), t_susp, t_high) for p in final_probs]
    verdict_counts = {
        "Safe": int(verdicts.count("Safe")),
        "Suspicious": int(verdicts.count("Suspicious")),
        "High Risk": int(verdicts.count("High Risk")),
    }

    report = {
        "model_version": manifest["model_version"],
        "feature_version": manifest["feature_version"],
        "dataset_version": manifest["dataset_version"],
        "disclaimer": (
            "Metrics below were measured on the untouched group-disjoint test partition of "
            f"'{manifest['dataset_version']}'. Synthetic dataset metrics verify pipeline correctness "
            "and must not be presented as real-world phishing detection performance."
        ),
        "split_metadata": split_meta,
        "thresholds": {
            "suspicious": t_susp,
            "high_risk": t_high,
            "limitations": thresholds.get("limitations", []),
        },
        "test_verdict_distribution": verdict_counts,
        "lightgbm_test_metrics": compute_classification_metrics(y_test, lgb_probs, threshold=t_susp),
        "cnn_onnx_test_metrics": compute_classification_metrics(y_test, cnn_probs, threshold=t_susp),
        "ensemble_test_metrics": compute_classification_metrics(y_test, final_probs, threshold=t_susp),
    }

    out_path = artifacts_dir / "final_test_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    m = report["ensemble_test_metrics"]
    print(
        f"Untouched group-disjoint final test -> PR-AUC={m['pr_auc']:.4f}, "
        f"ROC-AUC={m['roc_auc']:.4f}, Recall={m['recall']:.4f}, FPR={m['fpr']:.4f}, "
        f"Brier={m['brier_score']:.4f}, ECE={m['ece']:.4f}"
    )


if __name__ == "__main__":
    main()
