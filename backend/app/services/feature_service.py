"""Feature extraction service delegating to the shared linkshield_ml pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from linkshield_ml.features.feature_pipeline import extract_summary_features
from linkshield_ml.parsing.url_parser import ParsedURL

from app.core.model_loader import ModelBundle


def extract_inference_inputs(
    parsed: ParsedURL,
    bundle: ModelBundle,
) -> tuple[pd.DataFrame, dict[str, float | int], np.ndarray, dict[str, Any]]:
    """Extract LightGBM DataFrame, raw feature dict, CNN token IDs, and API summary features."""
    _, feature_dict, vector = bundle.feature_pipeline.transform_one(parsed.normalized_url)
    feature_df = pd.DataFrame([vector], columns=list(bundle.feature_pipeline.feature_names))
    token_ids = bundle.char_tokenizer.encode_batch([parsed.normalized_url])
    summary = extract_summary_features(parsed)
    return feature_df, feature_dict, token_ids, summary
