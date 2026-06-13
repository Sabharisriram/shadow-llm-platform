from __future__ import annotations

import uuid
from datetime import datetime

import structlog
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from app.core.dependencies import DbSessionDep, ShadowRouterDep
from app.database.repositories.experiment import ExperimentRepository

logger = structlog.get_logger(__name__)
router = APIRouter()


# ─────────────────────────────────────────────────────────────────────────────
# Request / response schemas
# ─────────────────────────────────────────────────────────────────────────────

class ExperimentCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    primary_model: str
    shadow_model: str
    traffic_percent: float = Field(default=10.0, ge=0.0, le=100.0)
    success_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    description: str | None = None


class TrafficUpdateRequest(BaseModel):
    traffic_percent: float = Field(..., ge=0.0, le=100.0)


class ExperimentResponse(BaseModel):
    """Read-model returned by all experiment endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    description: str | None
    primary_model: str
    shadow_model: str
    traffic_percent: float
    status: str
    success_threshold: float
    start_time: datetime
    end_time: datetime | None
    created_at: datetime
    updated_at: datetime


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@router.post(
    "/",
    response_model=ExperimentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new shadow experiment",
)
async def create_experiment(
    body: ExperimentCreate,
    session: DbSessionDep,
) -> ExperimentResponse:
    """Create an experiment in ``active`` status.

    An experiment groups shadow runs under a named trial so results can be
    filtered and compared in aggregate. Multiple experiments may exist, but
    only one should be active at a time — use ``GET /active`` to check before
    creating a new one.
    """
    repo = ExperimentRepository(session)
    experiment = await repo.create_experiment(
        name=body.name,
        primary_model=body.primary_model,
        shadow_model=body.shadow_model,
        traffic_percent=body.traffic_percent,
        success_threshold=body.success_threshold,
        description=body.description,
    )
    logger.info(
        "experiment_created",
        experiment_id=str(experiment.id),
        name=experiment.name,
        traffic_percent=experiment.traffic_percent,
    )
    return ExperimentResponse.model_validate(experiment)


@router.get(
    "/active",
    response_model=ExperimentResponse,
    summary="Get the currently active experiment",
    responses={404: {"description": "No active experiment"}},
)
async def get_active_experiment(session: DbSessionDep) -> ExperimentResponse:
    """Return the most recently started experiment in ``active`` status."""
    repo = ExperimentRepository(session)
    experiment = await repo.get_active_experiment()
    if experiment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active experiment found",
        )
    return ExperimentResponse.model_validate(experiment)


@router.patch(
    "/{experiment_id}/traffic",
    response_model=ExperimentResponse,
    summary="Live-adjust the shadow traffic percentage",
    responses={404: {"description": "Experiment not found"}},
)
async def update_traffic(
    experiment_id: uuid.UUID,
    body: TrafficUpdateRequest,
    session: DbSessionDep,
    shadow_router: ShadowRouterDep,
) -> ExperimentResponse:
    """Update traffic percent for an experiment and propagate the change live.

    The new percentage is written to the database **and** applied to the
    running :class:`~app.traffic_splitter.router.ShadowRouter` immediately,
    without requiring a restart. The Prometheus ``shadow_traffic_percent``
    gauge is updated in the same call so Grafana reflects the change within
    the next scrape interval.
    """
    repo = ExperimentRepository(session)
    experiment = await repo.update_traffic_percent(experiment_id, body.traffic_percent)
    if experiment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Experiment not found",
        )
    shadow_router.update_traffic_percent(body.traffic_percent)
    logger.info(
        "traffic_percent_updated",
        experiment_id=str(experiment_id),
        traffic_percent=body.traffic_percent,
    )
    return ExperimentResponse.model_validate(experiment)


@router.post(
    "/{experiment_id}/complete",
    response_model=ExperimentResponse,
    summary="Mark an experiment as complete",
    responses={404: {"description": "Experiment not found"}},
)
async def complete_experiment(
    experiment_id: uuid.UUID,
    session: DbSessionDep,
) -> ExperimentResponse:
    """Set experiment status to ``completed`` and record the end timestamp."""
    repo = ExperimentRepository(session)
    experiment = await repo.mark_complete(experiment_id)
    if experiment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Experiment not found",
        )
    logger.info("experiment_completed", experiment_id=str(experiment_id))
    return ExperimentResponse.model_validate(experiment)
