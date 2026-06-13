import asyncio
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import redis.asyncio as aioredis
import structlog
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.comparator.engine import ComparatorEngine
from app.config.settings import Settings, get_settings
from app.core.exceptions import (
    ShadowPlatformError,
    http_exception_handler,
    shadow_platform_error_handler,
    unhandled_exception_handler,
    validation_error_handler,
)
from app.core.middleware import RequestIDMiddleware, RequestTimingMiddleware
from app.core.promotion_engine import PromotionEngine
from app.observability.logging import configure_logging
from app.observability.metrics import metrics_asgi_app
from app.observability.tracing import setup_tracing
from app.traffic_splitter.router import ShadowRouter
from app.traffic_splitter.strategies import ConservativeStrategy

logger = structlog.get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Lifespan — initialise and tear down all shared resources
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    settings: Settings = get_settings()

    # Logging must be configured first so every subsequent log line is
    # correctly formatted and includes env/service context.
    configure_logging(settings)

    # Tracing: set up the global OTel provider before any span is created.
    setup_tracing(settings)

    # ── Redis connection pool ─────────────────────────────────────────
    redis_client: aioredis.Redis = aioredis.from_url(
        settings.redis_url,
        encoding="utf-8",
        decode_responses=True,
    )
    app.state.redis = redis_client

    # ── Comparator: load ML models once per process ───────────────────
    # sentence-transformers model download happens here on first startup.
    comparator = ComparatorEngine()
    app.state.comparator = comparator

    # ── ShadowRouter (httpx pools + wired comparator) ─────────────────
    shadow_router = ShadowRouter(settings, comparator=comparator)
    await shadow_router.start()
    app.state.shadow_router = shadow_router

    # ── Promotion engine — background asyncio task ────────────────────
    promotion_engine = PromotionEngine(
        shadow_router=shadow_router,
        strategy=ConservativeStrategy(),
        interval_seconds=300,
    )
    promotion_task = asyncio.create_task(
        promotion_engine.run(), name="promotion-engine"
    )
    app.state.promotion_task = promotion_task

    logger.info(
        "startup_complete",
        env=settings.app_env,
        primary_model=settings.primary_llm_model,
        shadow_model=settings.shadow_llm_model,
        shadow_traffic_pct=settings.shadow_traffic_percent,
        shadow_async=settings.shadow_async_mode,
    )

    yield

    # ── Teardown in reverse order ─────────────────────────────────────
    # Cancel the promotion loop first so it doesn't try to write to the DB
    # while the session factory is being torn down.
    promotion_task.cancel()
    await asyncio.gather(promotion_task, return_exceptions=True)

    await shadow_router.stop()
    await comparator.aclose()
    await redis_client.aclose()
    logger.info("shutdown_complete")


# ─────────────────────────────────────────────────────────────────────────────
# App factory
# ─────────────────────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="Shadow LLM Platform",
        description=(
            "Mirror live LLM traffic to a shadow model and compare responses "
            "before cutover. Zero user impact — shadow calls are async and fire-and-forget."
        ),
        version="0.1.0",
        docs_url=None if settings.is_production else "/docs",
        redoc_url=None if settings.is_production else "/redoc",
        openapi_url=None if settings.is_production else "/openapi.json",
        lifespan=lifespan,
    )

    # ── Exception handlers ────────────────────────────────────────────
    app.add_exception_handler(ShadowPlatformError, shadow_platform_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, validation_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, unhandled_exception_handler)

    # ── Middleware (outermost-last) ────────────────────────────────────
    # Runtime order: RequestID → RequestTiming → CORS → handler
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://localhost:8000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestTimingMiddleware)
    app.add_middleware(RequestIDMiddleware)

    # ── Prometheus metrics endpoint ───────────────────────────────────
    # Mounted as a sub-application so it bypasses FastAPI middleware and
    # never shows up in OpenAPI docs or adds middleware overhead.
    app.mount("/metrics", metrics_asgi_app())

    # ── API routers ───────────────────────────────────────────────────
    # Deferred imports prevent circular dependencies.
    from app.api.v1.routes import experiments, health, shadow

    app.include_router(health.router, tags=["health"])
    app.include_router(shadow.router, prefix="/v1/shadow", tags=["shadow"])
    app.include_router(experiments.router, prefix="/v1/experiments", tags=["experiments"])

    return app


app = create_app()
