"""Structured API exceptions matching the Section 3.4 error contract."""

from __future__ import annotations

import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class LinkShieldError(Exception):
    """Base structured API error."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class InvalidURLError(LinkShieldError):
    """Raised when a submitted URL fails offline lexical validation."""

    def __init__(self, message: str = "The submitted input could not be parsed as a valid URL.") -> None:
        super().__init__(code="INVALID_URL", message=message, status_code=400)


class ModelUnavailableError(LinkShieldError):
    """Raised when required model artifacts are not loaded or healthy."""

    def __init__(self, message: str = "Inference models are currently unavailable.") -> None:
        super().__init__(code="MODEL_UNAVAILABLE", message=message, status_code=503)


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:12]}")


def register_exception_handlers(app: FastAPI) -> None:
    """Register global structured error handlers without exposing internal paths or secrets."""

    @app.exception_handler(LinkShieldError)
    async def _handle_linkshield_error(request: Request, exc: LinkShieldError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "request_id": _request_id(request),
                }
            },
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Request payload failed schema validation.",
                    "request_id": _request_id(request),
                }
            },
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "INTERNAL_ERROR",
                    "message": "An unexpected internal error occurred.",
                    "request_id": _request_id(request),
                }
            },
        )
