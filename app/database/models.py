from __future__ import annotations

import enum
import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import Uuid


class Base(DeclarativeBase):
    pass


class ExperimentStatus(str, enum.Enum):
    active = "active"
    paused = "paused"
    completed = "completed"


class Experiment(Base):
    """A named shadow-deployment experiment tracking a specific model comparison."""

    __tablename__ = "experiments"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    primary_model: Mapped[str] = mapped_column(String(64), nullable=False)
    shadow_model: Mapped[str] = mapped_column(String(64), nullable=False)

    # What percentage of live traffic is mirrored to the shadow model.
    traffic_percent: Mapped[float] = mapped_column(Float, nullable=False, default=10.0)

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=ExperimentStatus.active.value,
        index=True,
    )

    # Minimum average semantic similarity required to declare the experiment a success.
    success_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.8)

    start_time: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    end_time: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    runs: Mapped[list[ShadowRun]] = relationship(
        "ShadowRun", back_populates="experiment", lazy="raise"
    )


class ShadowRun(Base):
    """One recorded comparison between a primary and shadow LLM response."""

    __tablename__ = "shadow_runs"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    request_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    experiment_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("experiments.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    # ── Request ───────────────────────────────────────────────────────
    # JSON-serialised list of LLMMessage dicts (role + content).
    prompt: Mapped[str] = mapped_column(Text, nullable=False)

    # ── Responses ─────────────────────────────────────────────────────
    primary_output: Mapped[str] = mapped_column(Text, nullable=False)
    shadow_output: Mapped[str] = mapped_column(Text, nullable=False)
    primary_model: Mapped[str] = mapped_column(String(64), nullable=False)
    shadow_model: Mapped[str] = mapped_column(String(64), nullable=False)

    # ── Latency (milliseconds) ────────────────────────────────────────
    primary_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    shadow_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    latency_delta_ms: Mapped[float] = mapped_column(Float, nullable=False)

    # ── Token counts ──────────────────────────────────────────────────
    primary_input_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    primary_output_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    shadow_input_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    shadow_output_tokens: Mapped[int] = mapped_column(Integer, nullable=False)

    # ── Cost (USD) ────────────────────────────────────────────────────
    primary_cost_usd: Mapped[float] = mapped_column(Float, nullable=False)
    shadow_cost_usd: Mapped[float] = mapped_column(Float, nullable=False)
    cost_delta_usd: Mapped[float] = mapped_column(Float, nullable=False)

    # ── Similarity scores ─────────────────────────────────────────────
    semantic_similarity: Mapped[float] = mapped_column(Float, nullable=False)
    lexical_bleu: Mapped[float] = mapped_column(Float, nullable=False)

    # ── Divergence flag ───────────────────────────────────────────────
    significant_divergence: Mapped[bool] = mapped_column(
        Boolean, nullable=False, index=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )

    experiment: Mapped[Experiment | None] = relationship(
        "Experiment", back_populates="runs"
    )


class PromotionEvent(Base):
    """One automated promotion/hold/rollback decision made by the promotion engine."""

    __tablename__ = "promotion_events"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    experiment_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("experiments.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    # "promote" | "hold" | "rollback"
    decision: Mapped[str] = mapped_column(String(20), nullable=False, index=True)

    traffic_before: Mapped[float] = mapped_column(Float, nullable=False)
    traffic_after: Mapped[float] = mapped_column(Float, nullable=False)

    # Human-readable explanation produced by the strategy.
    reason: Mapped[str] = mapped_column(Text, nullable=False)

    # JSON-serialised SummaryStats snapshot at decision time.
    metrics_snapshot: Mapped[str] = mapped_column(Text, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )
