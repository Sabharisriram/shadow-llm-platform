from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.comparator.metrics import ComparisonResult
from app.database.models import ShadowRun


@dataclass(frozen=True)
class SummaryStats:
    """Aggregate metrics over a rolling one-hour window."""

    run_count: int
    avg_semantic_similarity: float | None
    avg_cost_delta_usd: float | None
    avg_latency_delta_ms: float | None
    # Average of (shadow_latency_ms / primary_latency_ms) per run. >1 means shadow is slower.
    avg_latency_ratio: float | None
    # Fraction of runs in [0, 1] where significant_divergence=True.
    divergence_rate: float | None
    window_hours: int = 1


class ShadowLogRepository:
    """Async repository for :class:`~app.database.models.ShadowRun` records.

    The caller is responsible for commit/rollback — this repository only
    flushes after writes so generated PKs are available without committing.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def save_run(
        self,
        request_id: str,
        prompt: str,
        primary_output: str,
        shadow_output: str,
        result: ComparisonResult,
        experiment_id: uuid.UUID | None = None,
    ) -> ShadowRun:
        """Persist a completed comparison and return the flushed ORM object.

        Args:
            request_id:     UUID string from the request middleware.
            prompt:         JSON-serialised ``list[LLMMessage]`` from the request.
            primary_output: Text content of the primary model's response.
            shadow_output:  Text content of the shadow model's response.
            result:         Fully populated :class:`~app.comparator.metrics.ComparisonResult`.
            experiment_id:  Optional FK to an :class:`~app.database.models.Experiment`.
        """
        run = ShadowRun(
            request_id=request_id,
            experiment_id=experiment_id,
            prompt=prompt,
            primary_output=primary_output,
            shadow_output=shadow_output,
            primary_model=result.primary_model,
            shadow_model=result.shadow_model,
            primary_latency_ms=result.latency.primary_ms,
            shadow_latency_ms=result.latency.shadow_ms,
            latency_delta_ms=result.latency.delta_ms,
            primary_input_tokens=result.tokens.primary_input,
            primary_output_tokens=result.tokens.primary_output,
            shadow_input_tokens=result.tokens.shadow_input,
            shadow_output_tokens=result.tokens.shadow_output,
            primary_cost_usd=result.cost.primary_cost_usd,
            shadow_cost_usd=result.cost.shadow_cost_usd,
            cost_delta_usd=result.cost.delta_usd,
            semantic_similarity=result.scores.semantic_similarity,
            lexical_bleu=result.scores.lexical_bleu,
            significant_divergence=result.significant_divergence,
        )
        self._session.add(run)
        await self._session.flush()
        return run

    async def get_divergent_runs(self, limit: int = 50) -> list[ShadowRun]:
        """Return the most recent runs flagged as significantly divergent."""
        stmt = (
            select(ShadowRun)
            .where(ShadowRun.significant_divergence.is_(True))
            .order_by(ShadowRun.created_at.desc())
            .limit(limit)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_runs_by_experiment(
        self, experiment_id: uuid.UUID, limit: int = 100
    ) -> list[ShadowRun]:
        """Return the most recent runs belonging to ``experiment_id``."""
        stmt = (
            select(ShadowRun)
            .where(ShadowRun.experiment_id == experiment_id)
            .order_by(ShadowRun.created_at.desc())
            .limit(limit)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_recent_runs(self, limit: int = 20) -> list[ShadowRun]:
        """Return the most recent shadow runs across all experiments, newest first."""
        stmt = (
            select(ShadowRun)
            .order_by(ShadowRun.created_at.desc())
            .limit(limit)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_summary_stats(self) -> SummaryStats:
        """Return aggregate metrics for all runs recorded in the last hour."""
        since = datetime.now(timezone.utc) - timedelta(hours=1)
        stmt = select(
            func.count(ShadowRun.id).label("run_count"),
            func.avg(ShadowRun.semantic_similarity).label("avg_semantic"),
            func.avg(ShadowRun.cost_delta_usd).label("avg_cost_delta"),
            func.avg(ShadowRun.latency_delta_ms).label("avg_latency_delta"),
            # Guard against the degenerate primary_latency_ms = 0 case.
            func.avg(
                case(
                    (ShadowRun.primary_latency_ms > 0,
                     ShadowRun.shadow_latency_ms / ShadowRun.primary_latency_ms),
                    else_=None,
                )
            ).label("avg_latency_ratio"),
            # Divergence rate as a fraction in [0, 1].
            func.avg(
                case(
                    (ShadowRun.significant_divergence == True, 1.0),  # noqa: E712
                    else_=0.0,
                )
            ).label("divergence_rate"),
        ).where(ShadowRun.created_at >= since)

        row = (await self._session.execute(stmt)).one()

        def _f(v: object) -> float | None:
            return float(v) if v is not None else None  # type: ignore[arg-type]

        return SummaryStats(
            run_count=int(row.run_count),
            avg_semantic_similarity=_f(row.avg_semantic),
            avg_cost_delta_usd=_f(row.avg_cost_delta),
            avg_latency_delta_ms=_f(row.avg_latency_delta),
            avg_latency_ratio=_f(row.avg_latency_ratio),
            divergence_rate=_f(row.divergence_rate),
        )
