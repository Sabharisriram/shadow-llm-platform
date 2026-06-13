from __future__ import annotations

import dataclasses
import json
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import PromotionEvent
from app.database.repositories.shadow_log import SummaryStats


class PromotionRepository:
    """Async repository for :class:`~app.database.models.PromotionEvent` records.

    The caller is responsible for commit/rollback — this repository only
    flushes after writes so generated PKs are available without committing.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def save_event(
        self,
        experiment_id: uuid.UUID | None,
        decision: str,
        traffic_before: float,
        traffic_after: float,
        reason: str,
        stats: SummaryStats,
    ) -> PromotionEvent:
        """Persist one promotion decision and return the flushed ORM object.

        Args:
            experiment_id:  FK to the associated experiment, or ``None``.
            decision:       ``"promote"``, ``"hold"``, or ``"rollback"``.
            traffic_before: Traffic percent before this decision.
            traffic_after:  Traffic percent after this decision.
            reason:         Human-readable explanation from the strategy.
            stats:          Full ``SummaryStats`` snapshot — serialised to JSON.
        """
        event = PromotionEvent(
            experiment_id=experiment_id,
            decision=decision,
            traffic_before=traffic_before,
            traffic_after=traffic_after,
            reason=reason,
            metrics_snapshot=json.dumps(dataclasses.asdict(stats)),
        )
        self._session.add(event)
        await self._session.flush()
        return event

    async def get_events_by_experiment(
        self,
        experiment_id: uuid.UUID,
        limit: int = 50,
    ) -> list[PromotionEvent]:
        """Return the most recent promotion events for an experiment."""
        stmt = (
            select(PromotionEvent)
            .where(PromotionEvent.experiment_id == experiment_id)
            .order_by(PromotionEvent.created_at.desc())
            .limit(limit)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())
