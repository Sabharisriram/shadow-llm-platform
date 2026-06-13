"""
Core traffic-splitting logic.

Flow per request:
  1. Always call the primary LLM synchronously and return its response.
  2. Decide whether to shadow (random sample against shadow_traffic_percent).
  3. If shadowing, fire an asyncio task that:
       a. Calls the shadow LLM.
       b. Runs the ComparatorEngine to score the response pair.
       c. Persists the ComparisonResult via ShadowLogRepository.
       d. Records Prometheus metrics and an OTel span.

Shadow errors are swallowed so they can never degrade the primary response.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from typing import Any

import httpx
import structlog
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.comparator.engine import ComparatorEngine
from app.config.settings import Settings
from app.database.repositories.shadow_log import ShadowLogRepository
from app.database.session import get_session_factory
from app.observability.metrics import (
    SEMANTIC_SIMILARITY_SCORE,
    SHADOW_LATENCY_MS,
    SHADOW_REQUESTS_TOTAL,
    SHADOW_TRAFFIC_PERCENT,
    SIGNIFICANT_DIVERGENCE_TOTAL,
)
from app.observability.tracing import get_tracer
from app.traffic_splitter.models import (
    LLMContent,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    ShadowCallResult,
)

logger = structlog.get_logger(__name__)

# Status codes that indicate a transient upstream failure worth retrying.
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class _RetryableHTTPError(Exception):
    """Raised internally so tenacity retries on specific HTTP status codes."""

    def __init__(self, status_code: int, label: str) -> None:
        super().__init__(f"{label} returned HTTP {status_code}")
        self.status_code = status_code


_RETRYABLE_EXCEPTIONS = (
    httpx.TimeoutException,
    httpx.ConnectError,
    httpx.RemoteProtocolError,
    _RetryableHTTPError,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_client(base_url: str, headers: dict[str, str], timeout_s: int) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=base_url,
        headers=headers,
        timeout=httpx.Timeout(timeout=float(timeout_s), connect=10.0),
        limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
    )


def _build_payload(provider: str, request: LLMRequest, model: str) -> dict[str, Any]:
    """Return a provider-appropriate request payload."""
    if provider == "openrouter":
        return {
            "model": model,
            "messages": [m.model_dump() for m in request.messages],
            "max_tokens": request.max_tokens,
        }
    # Anthropic: forward all fields except `model` (injected separately above).
    return {"model": model, **request.model_dump(exclude_none=True, exclude={"model"})}


def _parse_response(
    data: dict[str, Any], model_fallback: str, provider: str = "anthropic"
) -> LLMResponse:
    """Parse a raw JSON response into a normalised LLMResponse.

    Handles both Anthropic format (content[0].text, input_tokens/output_tokens)
    and the OpenAI-compatible format used by OpenRouter
    (choices[0].message.content, prompt_tokens/completion_tokens).
    """
    if provider == "openrouter":
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        raw_text = message.get("content") or ""
        raw_usage = data.get("usage") or {}
        return LLMResponse(
            id=data.get("id", ""),
            model=data.get("model", model_fallback),
            content=[LLMContent(type="text", text=raw_text if isinstance(raw_text, str) else "")],
            usage=LLMUsage(
                input_tokens=raw_usage.get("prompt_tokens", 0),
                output_tokens=raw_usage.get("completion_tokens", 0),
            ),
            stop_reason=choice.get("finish_reason"),
        )
    # Anthropic format
    raw_usage = data.get("usage", {})
    raw_content = data.get("content", [])
    return LLMResponse(
        id=data.get("id", ""),
        model=data.get("model", model_fallback),
        content=[LLMContent(**block) for block in raw_content],
        usage=LLMUsage(
            input_tokens=raw_usage.get("input_tokens", 0),
            output_tokens=raw_usage.get("output_tokens", 0),
        ),
        stop_reason=data.get("stop_reason"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# ShadowRouter
# ─────────────────────────────────────────────────────────────────────────────

class ShadowRouter:
    """Manages HTTP clients for primary and shadow LLMs and routes requests.

    Lifecycle::

        router = ShadowRouter(settings, comparator=engine)
        await router.start()
        result = await router.route(llm_request)
        await router.stop()
    """

    def __init__(
        self,
        settings: Settings,
        comparator: ComparatorEngine | None = None,
    ) -> None:
        self._settings = settings
        self._comparator = comparator
        self._primary_client: httpx.AsyncClient | None = None
        self._shadow_client: httpx.AsyncClient | None = None
        # Strong references to in-flight shadow tasks prevent premature GC.
        self._pending_shadow_tasks: set[asyncio.Task[None]] = set()
        # Runtime override for traffic percent; takes precedence over settings.
        self._traffic_percent_override: float | None = None

    # ── Lifecycle ─────────────────────────────────────────────────────

    async def start(self) -> None:
        self._primary_client = _build_client(
            base_url=self._settings.primary_llm_base_url,
            headers=self._settings.primary_llm_headers,
            timeout_s=self._settings.shadow_timeout_seconds,
        )
        self._shadow_client = _build_client(
            base_url=self._settings.shadow_llm_base_url,
            headers=self._settings.shadow_llm_headers,
            timeout_s=self._settings.shadow_timeout_seconds,
        )
        # Initialise the Prometheus gauge with the configured value.
        SHADOW_TRAFFIC_PERCENT.set(self._settings.shadow_traffic_percent)
        logger.info(
            "shadow_router_started",
            primary=self._settings.primary_llm_model,
            shadow=self._settings.shadow_llm_model,
            traffic_pct=self._settings.shadow_traffic_percent,
        )

    async def stop(self) -> None:
        if self._pending_shadow_tasks:
            logger.info(
                "draining_shadow_tasks", count=len(self._pending_shadow_tasks)
            )
            await asyncio.gather(*self._pending_shadow_tasks, return_exceptions=True)

        if self._primary_client:
            await self._primary_client.aclose()
        if self._shadow_client:
            await self._shadow_client.aclose()

        logger.info("shadow_router_stopped")

    # ── Runtime configuration ─────────────────────────────────────────

    @property
    def current_traffic_percent(self) -> float:
        """The effective traffic split percentage currently in use."""
        if self._traffic_percent_override is not None:
            return self._traffic_percent_override
        return self._settings.shadow_traffic_percent

    def update_traffic_percent(self, percent: float) -> None:
        """Override the traffic split percentage without restarting the router.

        Updates the in-memory value immediately and syncs the Prometheus gauge
        so the change is visible in Grafana within the next scrape interval.
        """
        self._traffic_percent_override = percent
        SHADOW_TRAFFIC_PERCENT.set(percent)
        logger.info("traffic_percent_updated", percent=percent)

    # ── Internal LLM call ─────────────────────────────────────────────

    async def _call_llm(
        self,
        client: httpx.AsyncClient,
        request: LLMRequest,
        model: str,
        label: str,
        provider: str = "anthropic",
    ) -> tuple[LLMResponse, float]:
        """Call an LLM API endpoint with automatic retry on transient failures.

        Dispatches to the correct endpoint and payload format based on provider:
          - "openrouter" → POST /v1/chat/completions, OpenAI message format
          - "anthropic"  → POST /v1/messages, Anthropic format (default)

        Returns the parsed response and wall-clock latency in milliseconds.
        """
        endpoint = "/v1/chat/completions" if provider == "openrouter" else "/v1/messages"
        payload = _build_payload(provider, request, model)
        start = time.monotonic()

        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(_RETRYABLE_EXCEPTIONS),
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=8.0),
            reraise=True,
        ):
            with attempt:
                resp = await client.post(endpoint, json=payload)
                if resp.status_code in _RETRYABLE_STATUS_CODES:
                    raise _RetryableHTTPError(resp.status_code, label)
                resp.raise_for_status()

        latency_ms = (time.monotonic() - start) * 1000
        return _parse_response(resp.json(), model_fallback=model, provider=provider), latency_ms

    # ── Shadow background task ────────────────────────────────────────

    async def _run_shadow_task(
        self,
        request_id: str,
        request: LLMRequest,
        primary_response: LLMResponse,
        primary_latency_ms: float,
    ) -> None:
        log = logger.bind(request_id=request_id, role="shadow")
        shadow_model = self._settings.shadow_llm_model

        with get_tracer().start_as_current_span("shadow_run") as span:
            span.set_attribute("request_id", request_id)
            span.set_attribute("primary_model", primary_response.model)
            span.set_attribute("shadow_model", shadow_model)

            try:
                assert self._shadow_client is not None  # guaranteed by start()
                shadow_response, shadow_latency_ms = await self._call_llm(
                    client=self._shadow_client,
                    request=request,
                    model=shadow_model,
                    label="shadow",
                    provider=self._settings.shadow_llm_provider,
                )

                SHADOW_LATENCY_MS.labels(
                    model=shadow_response.model, side="shadow"
                ).observe(shadow_latency_ms)
                SHADOW_REQUESTS_TOTAL.labels(
                    model=shadow_response.model, status="success"
                ).inc()

                log.info(
                    "shadow_call_complete",
                    model=shadow_response.model,
                    latency_ms=round(shadow_latency_ms, 2),
                    input_tokens=shadow_response.usage.input_tokens,
                    output_tokens=shadow_response.usage.output_tokens,
                    stop_reason=shadow_response.stop_reason,
                )

                if self._comparator is None:
                    return

                # ── Comparison ──────────────────────────────────────────
                result = await self._comparator.compare(
                    primary=primary_response,
                    shadow=shadow_response,
                    request=request,
                    primary_latency_ms=primary_latency_ms,
                    shadow_latency_ms=shadow_latency_ms,
                )

                span.set_attribute(
                    "semantic_score", result.scores.semantic_similarity
                )
                span.set_attribute(
                    "significant_divergence", result.significant_divergence
                )

                SEMANTIC_SIMILARITY_SCORE.observe(result.scores.semantic_similarity)
                if result.significant_divergence:
                    SIGNIFICANT_DIVERGENCE_TOTAL.labels(
                        primary_model=result.primary_model,
                        shadow_model=result.shadow_model,
                    ).inc()

                # ── Persistence ─────────────────────────────────────────
                prompt_json = json.dumps(
                    [m.model_dump() for m in request.messages]
                )
                async with get_session_factory()() as session:
                    repo = ShadowLogRepository(session)
                    await repo.save_run(
                        request_id=request_id,
                        prompt=prompt_json,
                        primary_output=primary_response.text,
                        shadow_output=shadow_response.text,
                        result=result,
                    )
                    await session.commit()

            except Exception as exc:
                SHADOW_REQUESTS_TOTAL.labels(
                    model=shadow_model, status="error"
                ).inc()
                span.record_exception(exc)
                log.warning(
                    "shadow_task_failed",
                    error=str(exc),
                    error_type=type(exc).__name__,
                )

    def _schedule_shadow(
        self,
        request_id: str,
        request: LLMRequest,
        primary_response: LLMResponse,
        primary_latency_ms: float,
    ) -> None:
        task = asyncio.create_task(
            self._run_shadow_task(
                request_id, request, primary_response, primary_latency_ms
            ),
            name=f"shadow-{request_id}",
        )
        self._pending_shadow_tasks.add(task)
        task.add_done_callback(self._pending_shadow_tasks.discard)

    # ── Public interface ──────────────────────────────────────────────

    def _should_shadow(self) -> bool:
        pct = (
            self._traffic_percent_override
            if self._traffic_percent_override is not None
            else self._settings.shadow_traffic_percent
        )
        return random.random() * 100 < pct

    async def route(
        self, request: LLMRequest, tags: dict[str, str] | None = None
    ) -> ShadowCallResult:
        """Route a request through the primary LLM and optionally shadow it.

        The primary response is always awaited before returning. The shadow
        call, when triggered, runs as a detached asyncio task and never delays
        the caller.

        Raises:
            RuntimeError: If called before start().
            httpx.HTTPError: On unrecoverable primary-side failures.
        """
        if self._primary_client is None or self._shadow_client is None:
            raise RuntimeError("ShadowRouter.start() must be called before route()")

        request_id = str(uuid.uuid4())
        log = logger.bind(request_id=request_id)

        primary_response, primary_latency_ms = await self._call_llm(
            client=self._primary_client,
            request=request,
            model=self._settings.primary_llm_model,
            label="primary",
            provider=self._settings.primary_llm_provider,
        )

        SHADOW_LATENCY_MS.labels(
            model=primary_response.model, side="primary"
        ).observe(primary_latency_ms)
        SHADOW_REQUESTS_TOTAL.labels(
            model=primary_response.model, status="success"
        ).inc()

        log.info(
            "primary_call_complete",
            model=primary_response.model,
            latency_ms=round(primary_latency_ms, 2),
            input_tokens=primary_response.usage.input_tokens,
            output_tokens=primary_response.usage.output_tokens,
            stop_reason=primary_response.stop_reason,
        )

        shadowed = self._should_shadow()
        if shadowed and self._settings.shadow_async_mode:
            self._schedule_shadow(
                request_id, request, primary_response, primary_latency_ms
            )
            log.debug("shadow_task_scheduled")

        return ShadowCallResult(
            request_id=request_id,
            primary_response=primary_response,
            primary_latency_ms=primary_latency_ms,
            shadowed=shadowed,
            tags=tags or {},
        )
