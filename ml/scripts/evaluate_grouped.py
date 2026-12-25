"""Generate consolidated entity-grouped cross-validation evaluation report."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import yaml

from linkshield_ml.datasets.loader import load_dataset
from linkshield_ml.evaluation.grouped_cv import split_dev_test_grouped
from linkshield_ml.evaluation.metrics import compute_classification_metrics
from linkshield_ml.models.thresholds import load_thresholds


def main() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    ds_cfg = yaml.safe_load((ml_root / "configs" / "dataset.yaml").read_text(encoding="utf-8"))
    ens_cfg = yaml.safe_load((ml_root / "configs" / "ensemble.yaml").read_text(encoding="utf-8"))

    df = load_dataset(ml_root / ds_cfg["output_path"])
    dev_df, _test_df, split_meta = split_dev_test_grouped(
        df,
        n_splits=int(ens_cfg["n_splits"]),
        test_fold_index=int(ens_cfg["test_fold_index"]),
        random_state=int(ens_cfg["seed"]),
    )
    y_dev = dev_df["label"].to_numpy(dtype=np.int64)

    interim_dir = ml_root / "data" / "interim"
    artifacts_dir = ml_root / "artifacts"
    thresholds = load_thresholds(artifacts_dir / "thresholds" / "production.json")
    t_susp = float(thresholds["suspicious"])

    lgb_cal = np.load(interim_dir / "lgb_oof_cal.npy")
    cnn_cal = np.load(interim_dir / "cnn_oof_cal.npy")
    ens_cal = np.load(interim_dir / "ensemble_oof_cal.npy")

    report = {
        "model_version": ens_cfg["model_version"],
        "dataset_version": ds_cfg["dataset_version"],
        "split_metadata": split_meta,
        "operating_thresholds": {
            "suspicious": thresholds["suspicious"],
            "high_risk": thresholds["high_risk"],
        },
        "models_grouped_oof": {
            "lightgbm_calibrated": compute_classification_metrics(y_dev, lgb_cal, threshold=t_susp),
            "char_cnn_calibrated": compute_classification_metrics(y_dev, cnn_cal, threshold=t_susp),
            "ensemble_calibrated": compute_classification_metrics(y_dev, ens_cal, threshold=t_susp),
        },
    }
    out_path = artifacts_dir / "grouped_cv_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved grouped CV evaluation report -> {out_path}")


if __name__ == "__main__":
    main()
