"""OpenTelemetry tracing setup.

Call ``setup_tracing(settings)`` once from the app lifespan. After that,
any module can call ``get_tracer()`` to obtain a tracer and create spans.

The global tracer provider is configured with:
  - A BatchSpanProcessor for low-overhead async export.
  - An OTLP gRPC exporter pointed at ``otel_exporter_otlp_endpoint``.
  - Resource attributes for service.name and deployment.environment so spans
    can be filtered by environment in Jaeger / Grafana Tempo.
"""

from __future__ import annotations

import structlog
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from app.config.settings import Settings

logger = structlog.get_logger(__name__)

_TRACER_NAME = "shadow-llm-platform"


def setup_tracing(settings: Settings) -> None:
    """Initialise the global OTel tracer provider with an OTLP gRPC exporter."""
    resource = Resource.create(
        {
            "service.name": settings.otel_service_name,
            "deployment.environment": settings.app_env,
        }
    )
    exporter = OTLPSpanExporter(endpoint=settings.otel_exporter_otlp_endpoint)
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    logger.info(
        "tracing_configured",
        endpoint=settings.otel_exporter_otlp_endpoint,
        service=settings.otel_service_name,
    )


def get_tracer(name: str = _TRACER_NAME) -> trace.Tracer:
    """Return an OTel tracer for the given instrumentation scope name."""
    return trace.get_tracer(name)
