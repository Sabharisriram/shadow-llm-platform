import uuid
from datetime import datetime

import structlog
from fastapi import APIRouter, Query, status
from pydantic import BaseModel, ConfigDict
from typing import Annotated

from fastapi import Depends

from app.core.dependencies import DbSessionDep, ShadowRouterDep
from app.core.exceptions import LLMUpstreamError, RouterNotStartedError
from app.database.repositories.shadow_log import ShadowLogRepository
from app.traffic_splitter.models import LLMRequest, LLMUsage
from app.traffic_splitter.router import ShadowRouter

logger = structlog.get_logger(__name__)
router = APIRouter()


# ─────────────────────────────────────────────────────────────────────────────
# Response schema
# ─────────────────────────────────────────────────────────────────────────────

class ChatResponse(BaseModel):
    """What the caller receives after a successful shadow-routed chat request."""

    request_id: str
    model: str
    content: str
    usage: LLMUsage
    stop_reason: str | None
    shadowed: bool
    latency_ms: float


class ShadowRunResponse(BaseModel):
    """One row from the shadow_runs table, returned by GET /v1/shadow/runs."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    request_id: str
    experiment_id: uuid.UUID | None
    primary_output: str
    shadow_output: str
    primary_model: str
    shadow_model: str
    primary_latency_ms: float
    shadow_latency_ms: float
    latency_delta_ms: float
    primary_cost_usd: float
    shadow_cost_usd: float
    cost_delta_usd: float
    semantic_similarity: float
    lexical_bleu: float
    significant_divergence: bool
    created_at: datetime


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Send a chat request through the primary LLM (optionally shadowed)",
    responses={
        502: {"description": "Primary LLM returned an unrecoverable error"},
        503: {"description": "ShadowRouter is not yet started"},
        422: {"description": "Request body failed validation"},
    },
)
async def chat(
    body: LLMRequest,
    shadow_router: ShadowRouterDep,
) -> ChatResponse:
    """
    Route a chat request through the configured primary LLM and return its
    response immediately.

    A configurable percentage of requests (``SHADOW_TRAFFIC_PERCENT``) are
    **also** forwarded asynchronously to the shadow model — the shadow call
    is fully decoupled from this response and will never delay it.

    The ``model`` field is intentionally absent from the request body. The
    router injects the correct primary/shadow model names so clients remain
    decoupled from which model is currently active on either side.
    """
    try:
        result = await shadow_router.route(body)
    except RuntimeError as exc:
        # ShadowRouter.route() raises RuntimeError if called before start().
        raise RouterNotStartedError(str(exc)) from exc
    except Exception as exc:
        # Any other exception is a primary-side failure — surface as 502 so
        # clients can distinguish "our server crashed" (5xx) from "upstream
        # LLM failed" (502) and apply appropriate retry/fallback logic.
        raise LLMUpstreamError(
            f"Primary LLM call failed: {exc}",
            details={"error_type": type(exc).__name__},
        ) from exc

    logger.info(
        "chat_complete",
        request_id=result.request_id,
        model=result.primary_response.model,
        input_tokens=result.primary_response.usage.input_tokens,
        output_tokens=result.primary_response.usage.output_tokens,
        shadowed=result.shadowed,
        latency_ms=round(result.primary_latency_ms, 2),
    )

    return ChatResponse(
        request_id=result.request_id,
        model=result.primary_response.model,
        content=result.primary_response.text,
        usage=result.primary_response.usage,
        stop_reason=result.primary_response.stop_reason,
        shadowed=result.shadowed,
        latency_ms=round(result.primary_latency_ms, 2),
    )


@router.get(
    "/runs",
    response_model=list[ShadowRunResponse],
    status_code=status.HTTP_200_OK,
    summary="List recent shadow runs with comparison metrics",
)
async def list_runs(
    session: DbSessionDep,
    limit: int = Query(default=20, ge=1, le=100, description="Maximum runs to return"),
) -> list[ShadowRunResponse]:
    """Return the most recent shadow run comparison records, newest first."""
    repo = ShadowLogRepository(session)
    runs = await repo.get_recent_runs(limit)
    return [ShadowRunResponse.model_validate(r) for r in runs]
