"""Prometheus metrics exported at /metrics.

All metrics use consistent label names so Grafana dashboards can join them
without label aliasing:
  model  — the LLM model string (e.g. "claude-sonnet-4-6")
  side   — "primary" or "shadow"
  status — "success" or "error"
"""

from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from starlette.types import ASGIApp

# ── Latency ──────────────────────────────────────────────────────────────────

SHADOW_LATENCY_MS = Histogram(
    "shadow_latency_ms",
    "Wall-clock latency for primary and shadow LLM calls in milliseconds",
    labelnames=["model", "side"],
    # Buckets cover the range from a fast cached response (~50 ms) to the
    # maximum allowed timeout (30 s). The dense region 250–2500 ms is where
    # most production LLM calls land.
    buckets=[50, 100, 250, 500, 1_000, 2_500, 5_000, 10_000, 30_000],
)

# ── Request counters ──────────────────────────────────────────────────────────

SHADOW_REQUESTS_TOTAL = Counter(
    "shadow_requests_total",
    "Total LLM requests processed by the shadow router",
    labelnames=["model", "status"],
)

# ── Traffic configuration ─────────────────────────────────────────────────────

SHADOW_TRAFFIC_PERCENT = Gauge(
    "shadow_traffic_percent",
    "Current percentage of live traffic mirrored to the shadow model",
)

# ── Comparison scores ─────────────────────────────────────────────────────────

SEMANTIC_SIMILARITY_SCORE = Histogram(
    "semantic_similarity_score",
    "Cosine similarity between primary and shadow LLM responses",
    # Fine-grained buckets around the 0.75 divergence threshold so the
    # drop-off is visible in Grafana without aggregation artifacts.
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0],
)

SIGNIFICANT_DIVERGENCE_TOTAL = Counter(
    "significant_divergence_total",
    "Shadow runs with semantic similarity below the 0.75 divergence threshold",
    labelnames=["primary_model", "shadow_model"],
)


# ── ASGI app for mounting ────────────────────────────────────────────────────

def metrics_asgi_app() -> ASGIApp:
    """Return the Prometheus ASGI app. Mount at /metrics in the FastAPI app."""
    return make_asgi_app()
