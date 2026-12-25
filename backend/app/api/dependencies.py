"""FastAPI dependencies providing the startup-loaded ModelBundle and Settings."""

from __future__ import annotations

from fastapi import Request

from app.core.config import Settings, get_settings
from app.core.exceptions import ModelUnavailableError
from app.core.model_loader import ModelBundle


def get_model_bundle(request: Request) -> ModelBundle:
    """Return the startup-loaded ModelBundle or raise HTTP 503 if unavailable."""
    bundle = getattr(request.app.state, "model_bundle", None)
    if bundle is None:
        raise ModelUnavailableError("Inference models failed to load or are unavailable.")
    return bundle


def get_app_settings(request: Request) -> Settings:
    """Return application settings attached to app state or default cached settings."""
    return getattr(request.app.state, "settings", None) or get_settings()
