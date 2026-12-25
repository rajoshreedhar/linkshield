"""Calibrate LightGBM and CharCNN probabilities using group-disjoint dev OOF predictions."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import yaml

from linkshield_ml.datasets.loader import load_dataset
from linkshield_ml.evaluation.grouped_cv import get_grouped_cv_splits, split_dev_test_grouped
from linkshield_ml.models.calibration import fit_and_select_calibrator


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
    lgb_oof = np.load(interim_dir / "lgb_oof.npy")
    cnn_oof = np.load(interim_dir / "cnn_oof.npy")

    lgb_cal, lgb_oof_cal, lgb_report = fit_and_select_calibrator(lgb_oof, y_dev, folds=folds)
    cnn_cal, cnn_oof_cal, cnn_report = fit_and_select_calibrator(cnn_oof, y_dev, folds=folds)

    cal_dir = ml_root / "artifacts" / "calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    lgb_cal.save(cal_dir / "lightgbm.json")
    cnn_cal.save(cal_dir / "cnn.json")
    (cal_dir / "calibration_report.json").write_text(
        json.dumps({"lightgbm": lgb_report, "cnn": cnn_report}, indent=2),
        encoding="utf-8",
    )

    np.save(interim_dir / "lgb_oof_cal.npy", lgb_oof_cal)
    np.save(interim_dir / "cnn_oof_cal.npy", cnn_oof_cal)

    print(
        f"Calibration selected -> LightGBM: {lgb_cal.method} "
        f"(Brier={lgb_report['comparison'][lgb_cal.method]['brier_score']:.4f}), "
        f"CNN: {cnn_cal.method} "
        f"(Brier={cnn_report['comparison'][cnn_cal.method]['brier_score']:.4f})"
    )


if __name__ == "__main__":
    main()
