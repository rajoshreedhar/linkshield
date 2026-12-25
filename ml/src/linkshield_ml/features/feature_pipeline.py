"""Shared deterministic feature pipeline for ML training and backend inference."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

from linkshield_ml.features.feature_schema import (
    FEATURE_DESCRIPTIONS,
    FEATURE_NAMES,
    FEATURE_VERSION,
)
from linkshield_ml.features.lexical_features import extract_lexical_features
from linkshield_ml.parsing.url_parser import ParsedURL, parse_url


def extract_feature_vector(
    url: str | ParsedURL,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
) -> np.ndarray:
    """Return a 1D float64 numpy vector in the exact versioned feature order."""
    raw = extract_lexical_features(url)
    return np.array([float(raw[name]) for name in feature_names], dtype=np.float64)


def extract_feature_frame(
    urls: Iterable[str],
    feature_names: tuple[str, ...] = FEATURE_NAMES,
) -> pd.DataFrame:
    """Extract a deterministic pandas DataFrame of lexical features for a batch of URLs."""
    rows = [extract_lexical_features(u) for u in urls]
    if not rows:
        return pd.DataFrame(columns=list(feature_names))
    df = pd.DataFrame(rows)
    return df[list(feature_names)].astype(np.float64)


def extract_summary_features(url: str | ParsedURL) -> dict[str, Any]:
    """Return the API-contract ``ExtractedFeatures`` summary dictionary for a URL."""
    parsed = url if isinstance(url, ParsedURL) else parse_url(url)
    lexical = extract_lexical_features(parsed)
    return {
        "effective_entity": parsed.effective_entity,
        "subdomain_count": int(lexical["subdomain_count"]),
        "url_length": int(lexical["url_length"]),
        "domain_entropy": round(float(lexical["domain_entropy"]), 4),
        "path_entropy": round(float(lexical["path_entropy"]), 4),
        "has_userinfo": bool(parsed.has_userinfo),
        "has_punycode": bool(parsed.has_punycode),
        "has_ip_host": bool(parsed.has_ip_host),
        "is_shortener": bool(lexical["is_shortener"]),
        "shared_hosting_indicator": bool(lexical["shared_hosting_indicator"]),
    }


class FeaturePipeline:
    """Stateful wrapper carrying feature schema version and ordered feature names."""

    def __init__(
        self,
        feature_names: tuple[str, ...] = FEATURE_NAMES,
        feature_version: str = FEATURE_VERSION,
    ) -> None:
        self.feature_names = tuple(feature_names)
        self.feature_version = feature_version

    def transform_one(self, url: str) -> tuple[ParsedURL, dict[str, float | int], np.ndarray]:
        """Parse and extract both dict and ordered numpy array for a single URL."""
        parsed = parse_url(url)
        feature_dict = extract_lexical_features(parsed)
        vector = np.array([float(feature_dict[name]) for name in self.feature_names], dtype=np.float64)
        return parsed, feature_dict, vector

    def transform_batch(self, urls: Iterable[str]) -> pd.DataFrame:
        """Transform a collection of URLs into an ordered feature DataFrame."""
        return extract_feature_frame(urls, feature_names=self.feature_names)

    def to_schema_dict(self) -> dict[str, Any]:
        """Serialize schema metadata for artifact manifests."""
        return {
            "feature_version": self.feature_version,
            "feature_count": len(self.feature_names),
            "feature_names": list(self.feature_names),
            "descriptions": {name: FEATURE_DESCRIPTIONS[name] for name in self.feature_names},
        }
