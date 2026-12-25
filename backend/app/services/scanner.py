"""End-to-end zero-network URL scan orchestrator."""

from __future__ import annotations

import logging
import time
import uuid

from linkshield_ml.parsing.text_extractor import extract_urls_from_text

from app.core.config import Settings
from app.core.exceptions import InvalidURLError
from app.core.logging import redact_url_for_logging
from app.core.model_loader import ModelBundle
from app.core.security import validate_and_parse_url
from app.explainers.llm_explainer import generate_gated_explanation
from app.schemas.scan import (
    ExtractedFeatures,
    ModelScores,
    ScanMetadata,
    ScanResponse,
    ScanTextResponse,
    Thresholds,
)
from app.services.ensemble_service import score_ensemble
from app.services.feature_service import extract_inference_inputs
from app.services.shap_service import compute_lightgbm_attributions
from app.services.threshold_service import evaluate_verdict

logger = logging.getLogger("linkshield")


def scan_url(raw_url: str, bundle: ModelBundle, settings: Settings) -> ScanResponse:
    """Execute deterministic zero-network lexical triage on a submitted URL."""
    start = time.perf_counter()

    parsed = validate_and_parse_url(raw_url, max_length=settings.max_url_length)
    feature_df, raw_features, token_ids, summary = extract_inference_inputs(parsed, bundle)
    scores = score_ensemble(feature_df, token_ids, bundle)
    verdict, t_susp, t_high = evaluate_verdict(scores.ensemble_prob, bundle)
    attributions = compute_lightgbm_attributions(
        feature_df,
        raw_features,
        bundle,
        top_k=settings.shap_top_k,
    )

    explanation, llm_invoked = generate_gated_explanation(
        verdict=verdict,
        risk_probability=scores.ensemble_prob,
        attributions=attributions,
        settings=settings,
    )

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    scan_id = f"scan_{uuid.uuid4().hex[:12]}"

    logger.info(
        "scan_completed",
        extra={
            "extra_fields": {
                "scan_id": scan_id,
                "redacted_url": redact_url_for_logging(parsed.normalized_url),
                "effective_entity": parsed.effective_entity,
                "verdict": verdict,
                "risk_probability": scores.ensemble_prob,
                "latency_ms": latency_ms,
                "llm_invoked": llm_invoked,
            }
        },
    )

    return ScanResponse(
        scan_id=scan_id,
        submitted_url=parsed.normalized_url,
        verdict=verdict,
        risk_probability=scores.ensemble_prob,
        confidence_label=scores.confidence_label,
        model_scores=ModelScores(
            lightgbm=scores.lightgbm_prob,
            cnn=scores.cnn_prob,
            ensemble=scores.ensemble_prob,
        ),
        thresholds=Thresholds(
            suspicious=round(t_susp, 4),
            high_risk=round(t_high, 4),
        ),
        features=ExtractedFeatures(**summary),
        attributions=attributions,
        explanation=explanation,
        metadata=ScanMetadata(
            model_version=bundle.model_version,
            feature_version=bundle.feature_version,
            llm_invoked=llm_invoked,
        ),
        latency_ms=latency_ms,
    )


_VERDICT_SEVERITY = {"Safe": 0, "Suspicious": 1, "High Risk": 2}


def scan_text_urls(
    raw_text: str,
    bundle: ModelBundle,
    settings: Settings,
    *,
    max_urls: int = 25,
) -> ScanTextResponse:
    """Safely extract URLs from pasted email/message text and triage each offline."""
    start = time.perf_counter()
    extracted = extract_urls_from_text(raw_text, max_urls=max_urls)

    results: list[ScanResponse] = []
    for candidate in extracted:
        try:
            results.append(scan_url(candidate, bundle, settings))
        except InvalidURLError:
            continue

    results.sort(key=lambda r: r.risk_probability, reverse=True)
    summary_counts = {
        "Safe": sum(1 for r in results if r.verdict == "Safe"),
        "Suspicious": sum(1 for r in results if r.verdict == "Suspicious"),
        "High Risk": sum(1 for r in results if r.verdict == "High Risk"),
    }
    highest_verdict = (
        max(results, key=lambda r: _VERDICT_SEVERITY[r.verdict]).verdict
        if results
        else None
    )

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return ScanTextResponse(
        extracted_count=len(extracted),
        scanned_count=len(results),
        highest_verdict=highest_verdict,
        summary_counts=summary_counts,
        results=results,
        latency_ms=latency_ms,
    )
