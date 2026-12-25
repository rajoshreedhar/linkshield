"""Unit tests for grouped CV, LightGBM, CharCNN, ensemble, and thresholding."""

from __future__ import annotations

import numpy as np

from linkshield_ml.datasets import GeneratorConfig, generate_synthetic_dataset
from linkshield_ml.evaluation import (
    compute_classification_metrics,
    get_grouped_cv_splits,
    split_dev_test_grouped,
)
from linkshield_ml.features import FeaturePipeline
from linkshield_ml.models import (
    CharTokenizer,
    classify_probability,
    combine_probabilities,
    predict_char_cnn,
    select_ensemble_alpha,
    select_low_fpr_thresholds,
    train_char_cnn,
    train_lightgbm_grouped_cv,
)


def test_grouped_split_and_cv_have_zero_entity_overlap() -> None:
    df = generate_synthetic_dataset(GeneratorConfig(seed=7, num_entities=80))
    dev_df, test_df, meta = split_dev_test_grouped(df, n_splits=5, random_state=42)
    assert meta["entity_overlap"] == 0
    assert set(dev_df["effective_entity"]).isdisjoint(set(test_df["effective_entity"]))

    folds = get_grouped_cv_splits(dev_df, n_splits=5, random_state=42)
    assert len(folds) == 5
    for fold in folds:
        train_e = set(dev_df.iloc[fold.train_idx]["effective_entity"])
        val_e = set(dev_df.iloc[fold.val_idx]["effective_entity"])
        assert train_e.isdisjoint(val_e)


def test_lightgbm_and_cnn_smoke_training() -> None:
    df = generate_synthetic_dataset(GeneratorConfig(seed=11, num_entities=60))
    pipeline = FeaturePipeline()
    X = pipeline.transform_batch(df["url"].astype(str).tolist())
    y = df["label"].to_numpy(dtype=np.int64)

    lgb_oof, reports, _ = train_lightgbm_grouped_cv(
        X,
        y,
        df,
        {"n_estimators": 40, "learning_rate": 0.1, "random_state": 42, "verbose": -1},
        n_splits=3,
        random_state=42,
    )
    assert lgb_oof.shape == (len(df),)
    assert len(reports) == 3
    metrics = compute_classification_metrics(y, lgb_oof)
    assert 0.5 < metrics["roc_auc"] <= 1.0

    tokenizer = CharTokenizer(sequence_length=128)
    X_ids = tokenizer.encode_batch(df["url"].astype(str).tolist())
    cnn = train_char_cnn(
        X_ids,
        y,
        {"epochs": 2, "batch_size": 64, "learning_rate": 0.002, "seed": 42},
        vocab_size=tokenizer.vocab_size,
    )
    cnn_probs = predict_char_cnn(cnn, X_ids)
    assert cnn_probs.shape == (len(df),)
    assert np.all((cnn_probs >= 0.0) & (cnn_probs <= 1.0))


def test_ensemble_alpha_and_threshold_classification() -> None:
    rng = np.random.default_rng(42)
    y = np.array([0] * 100 + [1] * 100)
    p_lgb = np.clip(np.where(y == 1, rng.normal(0.85, 0.12, 200), rng.normal(0.15, 0.12, 200)), 0.01, 0.99)
    p_cnn = np.clip(np.where(y == 1, rng.normal(0.75, 0.15, 200), rng.normal(0.25, 0.15, 200)), 0.01, 0.99)

    alpha, report = select_ensemble_alpha(p_lgb, p_cnn, y, grid_steps=11)
    assert 0.0 <= alpha <= 1.0
    assert report["selected_alpha"] == alpha

    blended = combine_probabilities(p_lgb, p_cnn, alpha)
    thr = select_low_fpr_thresholds(y, blended, suspicious_max_fpr=0.05, high_risk_max_fpr=0.01)
    assert thr["suspicious"] < thr["high_risk"]
    assert classify_probability(0.01, thr["suspicious"], thr["high_risk"]) == "Safe"
    assert classify_probability(0.99, thr["suspicious"], thr["high_risk"]) == "High Risk"
