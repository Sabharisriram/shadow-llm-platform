import structlog
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.database.session import get_engine
from app.traffic_splitter.router import ShadowRouter

logger = structlog.get_logger(__name__)
router = APIRouter()


@router.get(
    "/health",
    summary="Liveness probe",
    response_description="Returns 200 while the process is alive",
)
async def liveness() -> dict[str, str]:
    """
    Kubernetes liveness probe — returns 200 as long as the process is running.
    Kubernetes will restart the pod if this endpoint stops responding.
    No dependency checks here: a healthy process that can't reach Postgres
    should not be restarted, it should be marked not-ready (see /ready).
    """
    return {"status": "ok"}


@router.get(
    "/ready",
    summary="Readiness probe",
    response_description="Returns 200 when all backing services are reachable, 503 otherwise",
)
async def readiness(request: Request) -> JSONResponse:
    """
    Kubernetes readiness probe — returns 200 only when all downstream
    dependencies are reachable. Kubernetes stops sending traffic to pods
    that return a non-2xx here.

    Checks:
      - Postgres: executes ``SELECT 1`` on the shared async engine.
      - Redis: sends a PING to the shared client.
      - ShadowRouter: verifies the HTTP clients were initialised by lifespan.
    """
    checks: dict[str, str] = {}

    # ── Postgres ──────────────────────────────────────────────────────
    try:
        async with get_engine().connect() as conn:
            await conn.execute(text("SELECT 1"))
        checks["postgres"] = "ok"
    except Exception as exc:
        logger.warning("readiness_check_failed", service="postgres", error=str(exc))
        checks["postgres"] = "error"

    # ── Redis ─────────────────────────────────────────────────────────
    try:
        redis = request.app.state.redis
        await redis.ping()
        checks["redis"] = "ok"
    except Exception as exc:
        logger.warning("readiness_check_failed", service="redis", error=str(exc))
        checks["redis"] = "error"

    # ── ShadowRouter ──────────────────────────────────────────────────
    # We access the private attribute deliberately: there is no public
    # "is_started" method and we don't want to add one just for health checks.
    try:
        shadow_router: ShadowRouter = request.app.state.shadow_router
        if shadow_router._primary_client is None:
            raise RuntimeError("primary_client is None — router not started")
        checks["shadow_router"] = "ok"
    except Exception as exc:
        logger.warning("readiness_check_failed", service="shadow_router", error=str(exc))
        checks["shadow_router"] = "error"

    overall = "ok" if all(v == "ok" for v in checks.values()) else "degraded"
    http_status = 200 if overall == "ok" else 503

    if overall != "ok":
        logger.warning("readiness_degraded", checks=checks)

    return JSONResponse(
        status_code=http_status,
        content={"status": overall, "checks": checks},
    )
