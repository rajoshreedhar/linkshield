"""Unit tests for deterministic lexical feature extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from linkshield_ml.features import (
    FEATURE_DESCRIPTIONS,
    FEATURE_NAMES,
    FeaturePipeline,
    extract_feature_frame,
    extract_feature_vector,
    extract_lexical_features,
    extract_summary_features,
    shannon_entropy,
)


def test_feature_schema_matches_yaml_config() -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "features.yaml"
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    assert tuple(cfg["model_features"]) == FEATURE_NAMES
    assert set(FEATURE_NAMES) == set(FEATURE_DESCRIPTIONS.keys())


def test_feature_extraction_is_deterministic() -> None:
    url = "https://login.verify-account.example.com/auth/reset?token=abc123&next=%2Fhome"
    v1 = extract_feature_vector(url)
    v2 = extract_feature_vector(url)
    assert np.array_equal(v1, v2)
    assert v1.shape == (len(FEATURE_NAMES),)


def test_feature_values_for_suspicious_indicators() -> None:
    url = "http://paypal.com@192.168.1.50:8080/login/verify?password=secret&x=%20"
    feats = extract_lexical_features(url)
    assert feats["has_https"] == 0
    assert feats["has_non_standard_port"] == 1
    assert feats["has_ip_host"] == 1
    assert feats["has_userinfo"] == 1
    assert feats["brand_mismatch_indicator"] == 1
    assert feats["embedded_credential_indicator"] == 1
    assert feats["encoded_char_count"] == 1
    assert feats["suspicious_keyword_count"] >= 2


def test_summary_features_match_api_contract_keys() -> None:
    summary = extract_summary_features("https://bit.ly/3xYzAbC")
    expected_keys = {
        "effective_entity",
        "subdomain_count",
        "url_length",
        "domain_entropy",
        "path_entropy",
        "has_userinfo",
        "has_punycode",
        "has_ip_host",
        "is_shortener",
        "shared_hosting_indicator",
    }
    assert set(summary.keys()) == expected_keys
    assert summary["is_shortener"] is True
    assert summary["effective_entity"] == "bit.ly"


def test_feature_pipeline_batch_and_entropy() -> None:
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaa") == 0.0
    assert shannon_entropy("abcd") == 2.0

    pipeline = FeaturePipeline()
    df = pipeline.transform_batch(
        [
            "https://example.com/docs",
            "https://tenant.pages.dev/app",
        ]
    )
    assert list(df.columns) == list(FEATURE_NAMES)
    assert df.shape == (2, len(FEATURE_NAMES))
    assert df.loc[1, "shared_hosting_indicator"] == 1.0
    assert extract_feature_frame([]).empty
