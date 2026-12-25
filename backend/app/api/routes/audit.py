"""GET /audit-metrics route."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.dependencies import get_model_bundle
from app.core.model_loader import ModelBundle
from app.schemas.audit import AuditMetricsResponse
from app.services.audit_service import get_audit_metrics

router = APIRouter(tags=["audit"])


@router.get("/audit-metrics", response_model=AuditMetricsResponse)
def audit_metrics_endpoint(
    bundle: ModelBundle = Depends(get_model_bundle),
) -> AuditMetricsResponse:
    """Serve the precomputed versioned random-vs-grouped leakage audit report."""
    return get_audit_metrics(bundle)
