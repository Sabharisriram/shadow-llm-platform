from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import Experiment, ExperimentStatus


class ExperimentRepository:
    """Async repository for :class:`~app.database.models.Experiment` records.

    The caller is responsible for commit/rollback — this repository only
    flushes after writes so generated PKs are available without committing.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_experiment(
        self,
        name: str,
        primary_model: str,
        shadow_model: str,
        traffic_percent: float = 10.0,
        success_threshold: float = 0.8,
        description: str | None = None,
    ) -> Experiment:
        """Create and persist a new experiment, returning the flushed ORM object.

        The experiment is created in ``active`` status with ``start_time`` set
        to the current UTC time via the DB server default.
        """
        experiment = Experiment(
            name=name,
            description=description,
            primary_model=primary_model,
            shadow_model=shadow_model,
            traffic_percent=traffic_percent,
            status=ExperimentStatus.active.value,
            success_threshold=success_threshold,
        )
        self._session.add(experiment)
        await self._session.flush()
        return experiment

    async def get_active_experiment(self) -> Experiment | None:
        """Return the most recently started active experiment, or ``None``.

        Only one experiment should be active at a time. If multiple somehow
        exist (e.g. during a race condition), the most recently started one
        takes precedence.
        """
        stmt = (
            select(Experiment)
            .where(Experiment.status == ExperimentStatus.active.value)
            .order_by(Experiment.start_time.desc())
            .limit(1)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_id(self, experiment_id: uuid.UUID) -> Experiment | None:
        """Return an experiment by primary key, or ``None`` if not found."""
        stmt = select(Experiment).where(Experiment.id == experiment_id)
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def update_traffic_percent(
        self, experiment_id: uuid.UUID, traffic_percent: float
    ) -> Experiment | None:
        """Update the traffic split percentage for an experiment.

        Returns the updated experiment, or ``None`` if the ID is not found.
        """
        experiment = await self.get_by_id(experiment_id)
        if experiment is None:
            return None
        experiment.traffic_percent = traffic_percent
        await self._session.flush()
        return experiment

    async def mark_complete(
        self, experiment_id: uuid.UUID
    ) -> Experiment | None:
        """Set experiment status to ``completed`` and record ``end_time``.

        Returns the updated experiment, or ``None`` if the ID is not found.
        """
        experiment = await self.get_by_id(experiment_id)
        if experiment is None:
            return None
        experiment.status = ExperimentStatus.completed.value
        experiment.end_time = datetime.now(timezone.utc)
        await self._session.flush()
        return experiment
