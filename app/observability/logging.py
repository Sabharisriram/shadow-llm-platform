"""Centralised structlog configuration.

Call ``configure_logging(settings)`` once at application startup (in the
lifespan). Every log line emitted afterwards automatically includes:
  - request_id   (injected per-request by RequestIDMiddleware via contextvars)
  - env          (application environment — development / staging / production)
  - service      (otel_service_name from settings)
  - log_level    (the Python log level name)
  - timestamp    (ISO-8601 UTC)
"""

from __future__ import annotations

import logging
from typing import Any

import structlog
from structlog.types import EventDict, Processor

from app.config.settings import Settings


def configure_logging(settings: Settings) -> None:
    """Configure structlog for the application environment.

    - Production  → JSON renderer (structured for log-aggregation pipelines).
    - Development → coloured ConsoleRenderer (human-readable in the terminal).
    """
    log_level = logging.getLevelName(settings.app_log_level)
    logging.basicConfig(level=log_level, format="%(message)s")

    _app_env = settings.app_env
    _service_name = settings.otel_service_name

    def _inject_service_context(
        _logger: Any, _method: str, event_dict: EventDict
    ) -> EventDict:
        """Stamp every log record with environment and service name.

        Uses setdefault so callers can override these fields if needed.
        """
        event_dict.setdefault("env", _app_env)
        event_dict.setdefault("service", _service_name)
        return event_dict

    renderer: Processor = (
        structlog.processors.JSONRenderer()
        if settings.is_production
        else structlog.dev.ConsoleRenderer(colors=True)
    )

    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        processors=[
            # Merge request_id (and any other contextvars) set by middleware.
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _inject_service_context,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        logger_factory=structlog.PrintLoggerFactory(),
        # Cache the bound logger on first use; safe because the processor chain
        # is fixed after configure() is called once at startup.
        cache_logger_on_first_use=True,
    )
