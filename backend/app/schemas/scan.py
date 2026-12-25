"""Pydantic v2 schemas for POST /scan-url matching Section 3.1 contract."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ScanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = Field(min_length=1, max_length=2048)


class ModelScores(BaseModel):
    lightgbm: float = Field(ge=0.0, le=1.0)
    cnn: float = Field(ge=0.0, le=1.0)
    ensemble: float = Field(ge=0.0, le=1.0)


class Thresholds(BaseModel):
    suspicious: float = Field(ge=0.0, le=1.0)
    high_risk: float = Field(ge=0.0, le=1.0)


class ExtractedFeatures(BaseModel):
    effective_entity: str
    subdomain_count: int
    url_length: int
    domain_entropy: float
    path_entropy: float
    has_userinfo: bool
    has_punycode: bool
    has_ip_host: bool
    is_shortener: bool
    shared_hosting_indicator: bool


class Attribution(BaseModel):
    feature: str
    value: float | int | str | bool
    impact: float
    direction: Literal["risk_increasing", "risk_decreasing"]
    description: str


class Explanation(BaseModel):
    status: Literal["generated", "fallback", "not_required", "unavailable"]
    text: str | None
    provider: str | None


class ScanMetadata(BaseModel):
    model_version: str
    feature_version: str
    llm_invoked: bool


class ScanResponse(BaseModel):
    scan_id: str
    submitted_url: str
    verdict: Literal["Safe", "Suspicious", "High Risk"]
    risk_probability: float = Field(ge=0.0, le=1.0)
    confidence_label: Literal["Low", "Moderate", "High"]
    model_scores: ModelScores
    thresholds: Thresholds
    features: ExtractedFeatures
    attributions: list[Attribution]
    explanation: Explanation
    metadata: ScanMetadata
    latency_ms: float = Field(ge=0.0)


class ScanTextRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=20000)
    max_urls: int = Field(default=25, ge=1, le=50)


class ScanTextResponse(BaseModel):
    extracted_count: int = Field(ge=0)
    scanned_count: int = Field(ge=0)
    highest_verdict: Literal["Safe", "Suspicious", "High Risk"] | None
    summary_counts: dict[str, int]
    results: list[ScanResponse]
    latency_ms: float = Field(ge=0.0)
