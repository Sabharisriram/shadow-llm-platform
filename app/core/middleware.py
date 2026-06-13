"""
Request-lifecycle middleware.

Registration order in main.py matters — Starlette wraps middleware as an onion,
so the LAST add_middleware() call becomes the outermost layer (runs first).
Correct order for add_middleware calls:

    app.add_middleware(CORSMiddleware, ...)       # innermost — runs last
    app.add_middleware(RequestTimingMiddleware)   # middle
    app.add_middleware(RequestIDMiddleware)       # outermost — runs first

This ensures every request has an ID before timing starts, and both are
available to all handlers and the CORS middleware.
"""

import time
import uuid

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

logger = structlog.get_logger(__name__)

_HEADER_REQUEST_ID = "X-Request-ID"
_HEADER_PROCESS_TIME = "X-Process-Time-Ms"


class RequestIDMiddleware(BaseHTTPMiddleware):
    """
    Attach a unique ID to every request/response pair.

    Behaviour:
    - If the caller sends ``X-Request-ID``, that value is reused so requests
      can be correlated across service boundaries (e.g. API gateway → this service).
    - Otherwise a fresh UUID4 is generated.
    - The ID is stored on ``request.state.request_id``.
    - It is bound into structlog's context-var store so every log line emitted
      during this request automatically carries ``request_id=...`` without any
      explicit passing.
    - It is echoed back in the ``X-Request-ID`` response header.
    """

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = request.headers.get(_HEADER_REQUEST_ID) or str(uuid.uuid4())
        request.state.request_id = request_id

        # Reset any context left from a previous request that might be
        # sharing this coroutine (edge case in some test harnesses).
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        response = await call_next(request)
        response.headers[_HEADER_REQUEST_ID] = request_id
        return response


class RequestTimingMiddleware(BaseHTTPMiddleware):
    """
    Measure total wall-clock time for each request.

    Adds ``X-Process-Time-Ms`` to the response headers (rounded to 2 d.p.)
    and emits a single structured access-log line per request at INFO level.
    The log line includes method, path, status code, and duration so it can
    be used as a primary access log in production without an additional
    Nginx/Caddy layer.
    """

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        start = time.monotonic()
        response = await call_next(request)
        duration_ms = round((time.monotonic() - start) * 1000, 2)

        response.headers[_HEADER_PROCESS_TIME] = str(duration_ms)

        logger.info(
            "access",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=duration_ms,
            # request_id is already in structlog context from RequestIDMiddleware;
            # including it here explicitly makes this log line self-contained.
            request_id=getattr(request.state, "request_id", ""),
        )
        return response
