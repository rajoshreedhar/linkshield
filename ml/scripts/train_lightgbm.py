"""Train LightGBM with StratifiedGroupKFold on the development partition."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import yaml

from linkshield_ml.datasets.loader import load_dataset
from linkshield_ml.evaluation.grouped_cv import split_dev_test_grouped
from linkshield_ml.evaluation.metrics import compute_classification_metrics
from linkshield_ml.features.feature_pipeline import FeaturePipeline
from linkshield_ml.models.lightgbm_model import (
    save_lightgbm_artifacts,
    train_lightgbm_full,
    train_lightgbm_grouped_cv,
)


def main() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    ds_cfg = yaml.safe_load((ml_root / "configs" / "dataset.yaml").read_text(encoding="utf-8"))
    lgb_cfg = yaml.safe_load((ml_root / "configs" / "lightgbm.yaml").read_text(encoding="utf-8"))
    ens_cfg = yaml.safe_load((ml_root / "configs" / "ensemble.yaml").read_text(encoding="utf-8"))

    df = load_dataset(ml_root / ds_cfg["output_path"])
    dev_df, _test_df, split_meta = split_dev_test_grouped(
        df,
        n_splits=int(ens_cfg["n_splits"]),
        test_fold_index=int(ens_cfg["test_fold_index"]),
        random_state=int(ens_cfg["seed"]),
    )

    pipeline = FeaturePipeline()
    X_dev = pipeline.transform_batch(dev_df["url"].astype(str).tolist())
    y_dev = dev_df["label"].to_numpy(dtype=np.int64)

    oof_probs, fold_reports, _folds = train_lightgbm_grouped_cv(
        X_dev,
        y_dev,
        dev_df,
        lgb_cfg,
        n_splits=int(ens_cfg["n_splits"]),
        random_state=int(ens_cfg["seed"]),
    )

    oof_metrics = compute_classification_metrics(y_dev, oof_probs)
    mean_best_iter = max(
        50,
        int(round(float(np.mean([f["best_iteration"] for f in fold_reports])))),
    )

    final_model = train_lightgbm_full(
        X_dev,
        y_dev,
        lgb_cfg,
        n_estimators_override=mean_best_iter,
    )

    artifacts_dir = ml_root / "artifacts"
    save_lightgbm_artifacts(
        final_model,
        artifacts_dir / "lightgbm",
        feature_names=pipeline.feature_names,
        feature_version=pipeline.feature_version,
        fold_reports=fold_reports,
    )
    (artifacts_dir / "feature_schema.json").write_text(
        json.dumps(pipeline.to_schema_dict(), indent=2),
        encoding="utf-8",
    )

    interim_dir = ml_root / "data" / "interim"
    interim_dir.mkdir(parents=True, exist_ok=True)
    np.save(interim_dir / "lgb_oof.npy", oof_probs)
    (interim_dir / "split_metadata.json").write_text(
        json.dumps(split_meta, indent=2),
        encoding="utf-8",
    )

    print(
        f"LightGBM grouped OOF: PR-AUC={oof_metrics['pr_auc']:.4f}, "
        f"ROC-AUC={oof_metrics['roc_auc']:.4f}, Brier={oof_metrics['brier_score']:.4f}, "
        f"mean_best_iter={mean_best_iter}"
    )


if __name__ == "__main__":
    main()
