from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Final

import structlog

from app.comparator.metrics import (
    ComparisonResult,
    CostDelta,
    LatencyDelta,
    ScoreResult,
    TokenDelta,
    compute_cost,
)
from app.comparator.scorers import LexicalScorer, SemanticScorer
from app.traffic_splitter.models import LLMRequest, LLMResponse

logger = structlog.get_logger(__name__)

# Semantic similarity below this value is treated as a significant divergence.
_DIVERGENCE_THRESHOLD: Final[float] = 0.75


class ComparatorEngine:
    """Orchestrate scoring and metric calculation for primary/shadow response pairs.

    Instantiate once (e.g. in the app lifespan) and call ``compare()`` per
    shadow event. CPU-bound ML inference (embedding + BLEU) is offloaded to a
    private thread pool so the asyncio event loop is never blocked.
    """

    def __init__(self) -> None:
        self._semantic = SemanticScorer()
        self._lexical = LexicalScorer()
        # Two workers: one for each scorer running concurrently.
        self._executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="comparator"
        )

    async def compare(
        self,
        primary: LLMResponse,
        shadow: LLMResponse,
        request: LLMRequest,
        primary_latency_ms: float,
        shadow_latency_ms: float,
    ) -> ComparisonResult:
        """Score a primary/shadow response pair and return a fully populated result.

        Args:
            primary: Response returned by the primary (production) model.
            shadow:  Response returned by the shadow (candidate) model.
            request: The original LLM request that produced both responses.
            primary_latency_ms: Wall-clock time for the primary call in milliseconds.
            shadow_latency_ms:  Wall-clock time for the shadow call in milliseconds.

        Returns:
            A frozen :class:`ComparisonResult` with all metrics populated.
            ``significant_divergence`` is ``True`` when semantic similarity
            falls below :data:`_DIVERGENCE_THRESHOLD`.
        """
        primary_text = primary.text
        shadow_text = shadow.text

        loop = asyncio.get_running_loop()

        # Run both scorers concurrently; each blocks its own thread.
        semantic_score, lexical_score = await asyncio.gather(
            loop.run_in_executor(
                self._executor, self._semantic.score, primary_text, shadow_text
            ),
            loop.run_in_executor(
                self._executor, self._lexical.score, primary_text, shadow_text
            ),
        )

        result = ComparisonResult(
            primary_model=primary.model,
            shadow_model=shadow.model,
            latency=LatencyDelta(
                primary_ms=primary_latency_ms,
                shadow_ms=shadow_latency_ms,
            ),
            tokens=TokenDelta(
                primary_input=primary.usage.input_tokens,
                primary_output=primary.usage.output_tokens,
                shadow_input=shadow.usage.input_tokens,
                shadow_output=shadow.usage.output_tokens,
            ),
            cost=CostDelta(
                primary_cost_usd=compute_cost(
                    primary.model,
                    primary.usage.input_tokens,
                    primary.usage.output_tokens,
                ),
                shadow_cost_usd=compute_cost(
                    shadow.model,
                    shadow.usage.input_tokens,
                    shadow.usage.output_tokens,
                ),
            ),
            scores=ScoreResult(
                semantic_similarity=semantic_score,
                lexical_bleu=lexical_score,
            ),
            significant_divergence=semantic_score < _DIVERGENCE_THRESHOLD,
        )

        logger.info(
            "comparison_complete",
            primary_model=primary.model,
            shadow_model=shadow.model,
            semantic_score=round(semantic_score, 4),
            lexical_score=round(lexical_score, 4),
            significant_divergence=result.significant_divergence,
            latency_delta_ms=round(result.latency.delta_ms, 2),
            output_token_delta=result.tokens.output_delta,
            cost_delta_usd=round(result.cost.delta_usd, 8),
        )

        return result

    async def aclose(self) -> None:
        """Shut down the internal thread pool. Call from app lifespan teardown."""
        self._executor.shutdown(wait=False)
