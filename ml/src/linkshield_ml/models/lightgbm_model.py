"""LightGBM structured lexical model with domain-grouped CV and artifact persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from linkshield_ml.evaluation.grouped_cv import GroupedFoldInfo, get_grouped_cv_splits
from linkshield_ml.evaluation.metrics import compute_classification_metrics
from linkshield_ml.features.feature_schema import FEATURE_NAMES, FEATURE_VERSION


def _sanitize_lgb_params(params: dict[str, Any]) -> dict[str, Any]:
    """Return LightGBM classifier parameters with safe defaults."""
    clean = dict(params)
    clean.setdefault("objective", "binary")
    clean.setdefault("random_state", 42)
    clean.setdefault("verbose", -1)
    return clean


def train_lightgbm_grouped_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    df_meta: pd.DataFrame,
    params: dict[str, Any],
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, list[dict[str, Any]], list[GroupedFoldInfo]]:
    """Train LightGBM across StratifiedGroupKFold and return out-of-fold probabilities."""
    folds = get_grouped_cv_splits(df_meta, n_splits=n_splits, random_state=random_state)
    oof_probs = np.zeros(len(X), dtype=np.float64)
    fold_reports: list[dict[str, Any]] = []
    lgb_params = _sanitize_lgb_params(params)

    for fold in folds:
        X_train = X.iloc[fold.train_idx]
        y_train = y[fold.train_idx]
        X_val = X.iloc[fold.val_idx]
        y_val = y[fold.val_idx]

        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        val_probs = model.predict_proba(X_val)[:, 1]
        oof_probs[fold.val_idx] = val_probs

        metrics = compute_classification_metrics(y_val, val_probs)
        fold_reports.append(
            {
                "fold": fold.fold,
                "train_size": fold.train_size,
                "val_size": fold.val_size,
                "train_unique_entities": fold.train_unique_entities,
                "val_unique_entities": fold.val_unique_entities,
                "train_positive_rate": fold.train_positive_rate,
                "val_positive_rate": fold.val_positive_rate,
                "best_iteration": int(model.best_iteration_ or lgb_params.get("n_estimators", 300)),
                "metrics": metrics,
            }
        )

    return oof_probs, fold_reports, folds


def train_lightgbm_full(
    X: pd.DataFrame,
    y: np.ndarray,
    params: dict[str, Any],
    *,
    n_estimators_override: int | None = None,
) -> lgb.LGBMClassifier:
    """Train the final LightGBM model on the full development partition."""
    lgb_params = _sanitize_lgb_params(params)
    if n_estimators_override is not None and n_estimators_override > 0:
        lgb_params["n_estimators"] = int(n_estimators_override)
    model = lgb.LGBMClassifier(**lgb_params)
    model.fit(X, y)
    return model


def save_lightgbm_artifacts(
    model: lgb.LGBMClassifier,
    artifact_dir: Path,
    *,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
    feature_version: str = FEATURE_VERSION,
    fold_reports: list[dict[str, Any]] | None = None,
) -> Path:
    """Persist LightGBM Booster text model and feature metadata."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "model.txt"
    model.booster_.save_model(str(model_path))

    meta = {
        "feature_version": feature_version,
        "feature_names": list(feature_names),
        "n_features": len(feature_names),
        "best_iteration": int(getattr(model, "best_iteration_", 0) or model.n_estimators),
        "fold_reports": fold_reports or [],
    }
    (artifact_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return model_path


def load_lightgbm_booster(model_path: str | Path) -> lgb.Booster:
    """Load a persisted LightGBM Booster from its text artifact."""
    return lgb.Booster(model_file=str(model_path))


def predict_lightgbm(booster: lgb.Booster, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Predict raw binary probabilities using a loaded LightGBM Booster."""
    probs = booster.predict(X)
    return np.asarray(probs, dtype=np.float64)
