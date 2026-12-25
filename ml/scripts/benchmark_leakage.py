"""Benchmark random-split entity leakage vs entity-grouped evaluation."""

from __future__ import annotations

import json
from pathlib import Path
import yaml

from linkshield_ml.datasets.loader import load_dataset
from linkshield_ml.evaluation.grouped_cv import split_dev_test_grouped
from linkshield_ml.evaluation.leakage_audit import run_leakage_audit
from linkshield_ml.features.feature_pipeline import FeaturePipeline
from linkshield_ml.models.thresholds import load_thresholds


def main() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    ds_cfg = yaml.safe_load((ml_root / "configs" / "dataset.yaml").read_text(encoding="utf-8"))
    lgb_cfg = yaml.safe_load((ml_root / "configs" / "lightgbm.yaml").read_text(encoding="utf-8"))
    ens_cfg = yaml.safe_load((ml_root / "configs" / "ensemble.yaml").read_text(encoding="utf-8"))

    df = load_dataset(ml_root / ds_cfg["output_path"])
    dev_df, _test_df, _split_meta = split_dev_test_grouped(
        df,
        n_splits=int(ens_cfg["n_splits"]),
        test_fold_index=int(ens_cfg["test_fold_index"]),
        random_state=int(ens_cfg["seed"]),
    )

    pipeline = FeaturePipeline()
    X_dev = pipeline.transform_batch(dev_df["url"].astype(str).tolist())

    artifacts_dir = ml_root / "artifacts"
    thresholds = load_thresholds(artifacts_dir / "thresholds" / "production.json")
    ens_meta = json.loads((artifacts_dir / "ensemble_config.json").read_text(encoding="utf-8"))
    cal_report = json.loads(
        (artifacts_dir / "calibration" / "calibration_report.json").read_text(encoding="utf-8")
    )

    audit = run_leakage_audit(
        dev_df,
        X_dev,
        lgb_cfg,
        n_splits=int(ens_cfg["n_splits"]),
        random_state=int(ens_cfg["seed"]),
        threshold=float(thresholds["suspicious"]),
        model_version=str(ens_cfg["model_version"]),
        evaluation_dataset=str(ds_cfg["dataset_version"]),
        calibration_method=str(
            ens_meta.get("ensemble_calibration_method")
            if ens_meta.get("ensemble_calibration_method") != "identity"
            else cal_report["lightgbm"]["selected_method"]
        ),
    )

    out_path = artifacts_dir / "audit_metrics.json"
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"Leakage audit complete -> Random PR-AUC={audit['random_split']['pr_auc']:.4f} "
        f"(avg entity overlap={audit['leakage_audit']['random_split_overlap_count']}), "
        f"Grouped PR-AUC={audit['grouped_split']['pr_auc']:.4f} "
        f"(entity overlap={audit['leakage_audit']['grouped_split_overlap_count']})"
    )


if __name__ == "__main__":
    main()
