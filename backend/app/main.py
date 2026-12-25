"""LinkShield FastAPI application entry point with startup-only artifact loading."""

from __future__ import annotations

from contextlib import asynccontextmanager
import uuid

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import audit, scan
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.model_loader import load_model_bundle


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the LinkShield FastAPI application."""
    app_settings = settings or get_settings()
    logger = configure_logging()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.settings = app_settings
        bundle = load_model_bundle(app_settings.model_artifact_dir)
        application.state.model_bundle = bundle
        logger.info(
            "models_loaded",
            extra={
                "extra_fields": {
                    "model_version": bundle.model_version,
                    "feature_version": bundle.feature_version,
                    "ensemble_weight": bundle.ensemble_weight,
                }
            },
        )
        yield
        application.state.model_bundle = None

    application = FastAPI(
        title="LinkShield API",
        description="Zero-hour lexical phishing URL triage engine with zero target-network interaction.",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @application.middleware("http")
    async def attach_request_id(request: Request, call_next) -> Response:
        request.state.request_id = f"req_{uuid.uuid4().hex[:12]}"
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    register_exception_handlers(application)
    application.include_router(scan.router)
    application.include_router(audit.router)

    @application.get("/health")
    def health_check(request: Request) -> JSONResponse:
        bundle = getattr(request.app.state, "model_bundle", None)
        if (
            bundle is None
            or bundle.onnx_session is None
            or bundle.lightgbm_booster is None
            or not bundle.feature_pipeline.feature_names
        ):
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unhealthy",
                    "model_loaded": False,
                    "model_version": None,
                },
            )
        return JSONResponse(
            status_code=200,
            content={
                "status": "healthy",
                "model_loaded": True,
                "model_version": bundle.model_version,
            },
        )

    return application


app = create_app()
