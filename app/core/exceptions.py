"""
Custom exception hierarchy and FastAPI exception handlers.

All handlers return the same JSON envelope so clients have a single contract:

    {
        "error": {
            "code":       "SNAKE_CASE_CONSTANT",
            "message":    "Human-readable description",
            "request_id": "uuid",
            "details":    <optional, structure varies by error type>
        }
    }

Register the handlers in main.py via app.add_exception_handler().
"""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = structlog.get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Exception hierarchy
# ─────────────────────────────────────────────────────────────────────────────

class ShadowPlatformError(Exception):
    """Base class for all application-defined exceptions.

    Subclasses set class-level ``status_code`` and ``code`` so that the handler
    can build a response without any extra mapping logic.
    """

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    code: str = "INTERNAL_ERROR"

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class LLMUpstreamError(ShadowPlatformError):
    """The primary LLM returned an unrecoverable error after all retries."""

    status_code = status.HTTP_502_BAD_GATEWAY
    code = "LLM_UPSTREAM_ERROR"


class RateLimitError(LLMUpstreamError):
    """The primary LLM is rate-limiting this client (upstream 429)."""

    status_code = status.HTTP_429_TOO_MANY_REQUESTS
    code = "RATE_LIMIT_ERROR"


class RouterNotStartedError(ShadowPlatformError):
    """ShadowRouter.route() was called before the lifespan started it."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "ROUTER_NOT_STARTED"


class ConfigurationError(ShadowPlatformError):
    """Invalid or missing configuration detected at startup."""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    code = "CONFIGURATION_ERROR"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "")


def _error_envelope(
    code: str,
    message: str,
    request_id: str,
    details: Any = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "code": code,
        "message": message,
        "request_id": request_id,
    }
    if details is not None:
        body["details"] = details
    return {"error": body}


# ─────────────────────────────────────────────────────────────────────────────
# Exception handlers
# ─────────────────────────────────────────────────────────────────────────────

async def shadow_platform_error_handler(
    request: Request, exc: ShadowPlatformError
) -> JSONResponse:
    """Handle all ShadowPlatformError subclasses with their declared status code."""
    logger.warning(
        "app_error",
        code=exc.code,
        message=exc.message,
        request_id=_get_request_id(request),
        status_code=exc.status_code,
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=_error_envelope(exc.code, exc.message, _get_request_id(request), exc.details),
    )


async def http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    """Override Starlette's default HTTPException format to match our envelope."""
    logger.info(
        "http_exception",
        status_code=exc.status_code,
        detail=exc.detail,
        request_id=_get_request_id(request),
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=_error_envelope(
            f"HTTP_{exc.status_code}",
            str(exc.detail),
            _get_request_id(request),
        ),
    )


async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Format Pydantic validation errors as a structured field-error list."""
    field_errors = [
        {
            "field": ".".join(str(loc) for loc in err["loc"]),
            "message": err["msg"],
        }
        for err in exc.errors()
    ]
    logger.info(
        "validation_error",
        request_id=_get_request_id(request),
        path=request.url.path,
        field_count=len(field_errors),
    )
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=_error_envelope(
            "VALIDATION_ERROR",
            "Request validation failed",
            _get_request_id(request),
            details=field_errors,
        ),
    )


async def unhandled_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Last-resort handler — catches everything not caught above."""
    logger.error(
        "unhandled_exception",
        error=str(exc),
        error_type=type(exc).__name__,
        request_id=_get_request_id(request),
        exc_info=True,
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=_error_envelope(
            "INTERNAL_ERROR",
            "Internal server error",
            _get_request_id(request),
        ),
    )
