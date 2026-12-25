"""POST /scan-url route."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.dependencies import get_app_settings, get_model_bundle
from app.core.config import Settings
from app.core.model_loader import ModelBundle
from app.schemas.scan import (
    ScanRequest,
    ScanResponse,
    ScanTextRequest,
    ScanTextResponse,
)
from app.services.scanner import scan_text_urls, scan_url

router = APIRouter(tags=["scanner"])


@router.post("/scan-url", response_model=ScanResponse)
def scan_url_endpoint(
    payload: ScanRequest,
    bundle: ModelBundle = Depends(get_model_bundle),
    settings: Settings = Depends(get_app_settings),
) -> ScanResponse:
    """Score a submitted URL using zero-network lexical inference."""
    return scan_url(payload.url, bundle, settings)


@router.post("/scan-text", response_model=ScanTextResponse)
def scan_text_endpoint(
    payload: ScanTextRequest,
    bundle: ModelBundle = Depends(get_model_bundle),
    settings: Settings = Depends(get_app_settings),
) -> ScanTextResponse:
    """Extract and triage all URLs from pasted email or message text offline."""
    return scan_text_urls(
        payload.text,
        bundle,
        settings,
        max_urls=payload.max_urls,
    )
