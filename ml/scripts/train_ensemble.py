"""Select ensemble weight, calibrate ensemble probabilities, and select low-FPR thresholds."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import yaml

from linkshield_ml.datasets.loader import load_dataset
from linkshield_ml.evaluation.grouped_cv import get_grouped_cv_splits, split_dev_test_grouped
from linkshield_ml.evaluation.metrics import compute_classification_metrics
from linkshield_ml.models.calibration import ProbabilityCalibrator, fit_and_select_calibrator
from linkshield_ml.models.ensemble import combine_probabilities, select_ensemble_alpha
from linkshield_ml.models.thresholds import save_thresholds, select_low_fpr_thresholds


def main() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    ds_cfg = yaml.safe_load((ml_root / "configs" / "dataset.yaml").read_text(encoding="utf-8"))
    ens_cfg = yaml.safe_load((ml_root / "configs" / "ensemble.yaml").read_text(encoding="utf-8"))

    df = load_dataset(ml_root / ds_cfg["output_path"])
    dev_df, _test_df, _split_meta = split_dev_test_grouped(
        df,
        n_splits=int(ens_cfg["n_splits"]),
        test_fold_index=int(ens_cfg["test_fold_index"]),
        random_state=int(ens_cfg["seed"]),
    )
    y_dev = dev_df["label"].to_numpy(dtype=np.int64)
    folds = get_grouped_cv_splits(
        dev_df,
        n_splits=int(ens_cfg["n_splits"]),
        random_state=int(ens_cfg["seed"]),
    )

    interim_dir = ml_root / "data" / "interim"
    lgb_oof_cal = np.load(interim_dir / "lgb_oof_cal.npy")
    cnn_oof_cal = np.load(interim_dir / "cnn_oof_cal.npy")

    alpha, alpha_report = select_ensemble_alpha(
        lgb_oof_cal,
        cnn_oof_cal,
        y_dev,
        grid_steps=int(ens_cfg.get("alpha_grid_steps", 21)),
    )
    blended_oof = combine_probabilities(lgb_oof_cal, cnn_oof_cal, alpha)

    # Evaluate ensemble calibration independently on group-disjoint dev OOF
    ens_cal, ens_oof_cal, ens_cal_report = fit_and_select_calibrator(blended_oof, y_dev, folds=folds)
    uncal_brier = ens_cal_report["comparison"]["uncalibrated"]["brier_score"]
    cal_brier = ens_cal_report["comparison"][ens_cal.method]["brier_score"]

    if cal_brier <= uncal_brier:
        final_ens_cal = ens_cal
        final_oof_probs = ens_oof_cal
        applied_post_cal = True
    else:
        final_ens_cal = ProbabilityCalibrator(method="identity", params={})
        final_oof_probs = blended_oof
        applied_post_cal = False

    thr_cfg = ens_cfg["thresholds"]
    thresholds = select_low_fpr_thresholds(
        y_dev,
        final_oof_probs,
        suspicious_max_fpr=float(thr_cfg["suspicious_max_fpr"]),
        high_risk_max_fpr=float(thr_cfg["high_risk_max_fpr"]),
        min_recall_objective=float(thr_cfg["min_recall_objective"]),
    )

    artifacts_dir = ml_root / "artifacts"
    final_ens_cal.save(artifacts_dir / "calibration" / "ensemble.json")
    save_thresholds(thresholds, artifacts_dir / "thresholds" / "production.json")

    ens_oof_metrics = compute_classification_metrics(
        y_dev, final_oof_probs, threshold=thresholds["suspicious"]
    )
    (artifacts_dir / "ensemble_config.json").write_text(
        json.dumps(
            {
                "alpha": alpha,
                "post_calibration_applied": applied_post_cal,
                "ensemble_calibration_method": final_ens_cal.method,
                "alpha_selection": alpha_report,
                "ensemble_calibration_report": ens_cal_report,
                "oof_metrics_at_suspicious_threshold": ens_oof_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    np.save(interim_dir / "ensemble_oof_cal.npy", final_oof_probs)

    print(
        f"Ensemble alpha={alpha:.2f} (post_cal={final_ens_cal.method}) -> "
        f"T_suspicious={thresholds['suspicious']:.4f}, T_high_risk={thresholds['high_risk']:.4f}, "
        f"OOF PR-AUC={ens_oof_metrics['pr_auc']:.4f}, Brier={ens_oof_metrics['brier_score']:.4f}"
    )


if __name__ == "__main__":
    main()
