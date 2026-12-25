"""Tests for LightGBM TreeSHAP feature attributions."""

from __future__ import annotations

from app.core.config import Settings
from app.core.model_loader import load_model_bundle
from app.core.security import validate_and_parse_url
from app.services.feature_service import extract_inference_inputs
from app.services.shap_service import compute_lightgbm_attributions


def test_shap_returns_top_k_valid_attributions() -> None:
    bundle = load_model_bundle(Settings().model_artifact_dir)
    parsed = validate_and_parse_url(
        "http://paypal.com@verify-account-9921.xyz:8080/login/confirm?token=abcd1234"
    )
    feature_df, raw_features, _token_ids, _summary = extract_inference_inputs(parsed, bundle)

    attrs = compute_lightgbm_attributions(feature_df, raw_features, bundle, top_k=6)
    assert len(attrs) == 6
    for attr in attrs:
        assert attr.feature in bundle.feature_pipeline.feature_names
        assert attr.direction in {"risk_increasing", "risk_decreasing"}
        assert len(attr.description) > 5
        if attr.impact >= 0:
            assert attr.direction == "risk_increasing"
        else:
            assert attr.direction == "risk_decreasing"

    # Sorted by descending |impact|
    mags = [abs(a.impact) for a in attrs]
    assert mags == sorted(mags, reverse=True)
