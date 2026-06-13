"""Seed the database with one test experiment and 50 realistic shadow runs.

Run this after `alembic upgrade head` to pre-populate Grafana with data so
all four dashboard panels have something to display on first startup.

Usage::

    python scripts/seed_db.py
    python scripts/seed_db.py --runs 100   # override run count
"""
from __future__ import annotations

import argparse
import asyncio
import random
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config.settings import get_settings
from app.database.models import Base, Experiment, ExperimentStatus, ShadowRun


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _fake_run(
    experiment_id: uuid.UUID,
    created_at: datetime,
    index: int,
) -> ShadowRun:
    """Return one ShadowRun with realistic-looking randomised metrics."""
    # Semantic similarity clusters around 0.82 with occasional outliers.
    semantic = _clamp(random.gauss(0.82, 0.08), 0.0, 1.0)
    lexical = _clamp(random.gauss(0.55, 0.12), 0.0, 1.0)

    primary_latency = random.uniform(180.0, 620.0)
    # Shadow model (Opus) is typically 10–40% slower.
    shadow_latency = primary_latency * random.uniform(1.05, 1.45)

    primary_input = random.randint(40, 220)
    primary_output = random.randint(80, 520)
    shadow_input = random.randint(40, 220)
    shadow_output = random.randint(75, 540)

    # Sonnet pricing: $3/$15 per 1M; Opus: $5/$25 per 1M.
    primary_cost = (primary_input * 3.0 + primary_output * 15.0) / 1_000_000
    shadow_cost = (shadow_input * 5.0 + shadow_output * 25.0) / 1_000_000

    return ShadowRun(
        request_id=str(uuid.uuid4()),
        experiment_id=experiment_id,
        prompt=(
            '[{"role": "user", "content": "Explain async Python programming '
            f'pattern #{index + 1}"}}]'
        ),
        primary_output=(
            f"Primary response {index + 1}: Python's asyncio library enables "
            "concurrent I/O-bound operations using coroutines and an event loop, "
            "allowing a single thread to handle thousands of connections."
        ),
        shadow_output=(
            f"Shadow response {index + 1}: Async Python leverages coroutines "
            "defined with async/await syntax, orchestrated by an event loop that "
            "suspends and resumes tasks without blocking the thread."
        ),
        primary_model="claude-sonnet-4-6",
        shadow_model="claude-opus-4-8",
        primary_latency_ms=round(primary_latency, 2),
        shadow_latency_ms=round(shadow_latency, 2),
        latency_delta_ms=round(shadow_latency - primary_latency, 2),
        primary_input_tokens=primary_input,
        primary_output_tokens=primary_output,
        shadow_input_tokens=shadow_input,
        shadow_output_tokens=shadow_output,
        primary_cost_usd=round(primary_cost, 8),
        shadow_cost_usd=round(shadow_cost, 8),
        cost_delta_usd=round(shadow_cost - primary_cost, 8),
        semantic_similarity=round(semantic, 4),
        lexical_bleu=round(lexical, 4),
        significant_divergence=semantic < 0.75,
        created_at=created_at,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main seeder
# ─────────────────────────────────────────────────────────────────────────────

async def seed(num_runs: int = 50) -> None:
    settings = get_settings()
    engine = create_async_engine(settings.database_url, echo=False)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with session_factory() as session:
        experiment = Experiment(
            name="seed-sonnet-vs-opus",
            description=(
                "Seed experiment comparing claude-sonnet-4-6 (primary) against "
                "claude-opus-4-8 (shadow). Created by scripts/seed_db.py."
            ),
            primary_model="claude-sonnet-4-6",
            shadow_model="claude-opus-4-8",
            traffic_percent=25.0,
            status=ExperimentStatus.active.value,
            success_threshold=0.85,
        )
        session.add(experiment)
        await session.flush()

        now = datetime.now(timezone.utc)
        for i in range(num_runs):
            # Spread runs uniformly over the last 55 minutes so they fall
            # inside the one-hour SummaryStats window used by the dashboard.
            offset_minutes = (i / max(num_runs - 1, 1)) * 55
            created_at = now - timedelta(minutes=offset_minutes)
            run = _fake_run(experiment.id, created_at, i)
            session.add(run)

        await session.commit()

        divergent = sum(
            1 for r in session.new  # already committed, iterate from added objects
            if getattr(r, "significant_divergence", False)
        )
        print(
            f"Seeded:\n"
            f"  experiment id : {experiment.id}\n"
            f"  experiment name: {experiment.name}\n"
            f"  shadow runs   : {num_runs}\n"
        )

    await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed the shadow platform database.")
    parser.add_argument(
        "--runs",
        type=int,
        default=50,
        help="Number of fake ShadowRun rows to insert (default: 50)",
    )
    args = parser.parse_args()
    asyncio.run(seed(num_runs=args.runs))
