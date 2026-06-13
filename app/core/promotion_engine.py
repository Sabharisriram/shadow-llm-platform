"""Auto-promotion background engine.

Runs every ``interval_seconds`` (default 300 s / 5 min). Each tick:
  1. Finds the active experiment.
  2. Reads the rolling SummaryStats from the last hour.
  3. Evaluates the configured strategy → PromotionDecision.
  4. Applies the decision:
       promote  → traffic + 10 pp, capped at 100 %
       rollback → traffic reset to 0 %
       hold     → no change
  5. Persists a PromotionEvent with the full metrics snapshot.
  6. Logs every decision at INFO level regardless of outcome.

Safety invariants enforced here (strategies are also expected to respect them,
but the engine adds a final guard layer):
  - traffic never exceeds 100 %
  - traffic never goes below 0 %
  - every tick logs a structured line even on hold or error
"""

from __future__ import annotations

import asyncio

import structlog

from app.database.repositories.experiment import ExperimentRepository
from app.database.repositories.promotion import PromotionRepository
from app.database.repositories.shadow_log import ShadowLogRepository
from app.database.session import get_session_factory
from app.traffic_splitter.router import ShadowRouter
from app.traffic_splitter.strategies import (
    ConservativeStrategy,
    PromotionAction,
    PromotionStrategy,
)

logger = structlog.get_logger(__name__)

_PROMOTE_STEP: float = 10.0  # percentage points added per promote decision
_TRAFFIC_MIN: float = 0.0
_TRAFFIC_MAX: float = 100.0


class PromotionEngine:
    """Background task that evaluates a promotion strategy on a fixed interval.

    Instantiate once and call ``run()`` as an asyncio task::

        engine = PromotionEngine(shadow_router, strategy=ConservativeStrategy())
        task = asyncio.create_task(engine.run())
        # … on shutdown …
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    """

    def __init__(
        self,
        shadow_router: ShadowRouter,
        strategy: PromotionStrategy | None = None,
        interval_seconds: int = 300,
    ) -> None:
        self._shadow_router = shadow_router
        self._strategy: PromotionStrategy = strategy or ConservativeStrategy()
        self._interval_seconds = interval_seconds

    # ── Public loop ───────────────────────────────────────────────────

    async def run(self) -> None:
        """Main loop — runs until the task is cancelled at shutdown."""
        logger.info(
            "promotion_engine_started",
            strategy=type(self._strategy).__name__,
            interval_s=self._interval_seconds,
        )
        while True:
            try:
                await asyncio.sleep(self._interval_seconds)
                await self._tick()
            except asyncio.CancelledError:
                # CancelledError is BaseException, not Exception, so the broad
                # except below never catches it. Handle it explicitly here.
                logger.info("promotion_engine_stopped")
                raise
            except Exception as exc:
                # Transient errors (DB blip, network timeout) must not stop
                # the engine permanently. Log and wait for the next interval.
                logger.error(
                    "promotion_tick_failed",
                    error=str(exc),
                    error_type=type(exc).__name__,
                )

    # ── Internal tick ─────────────────────────────────────────────────

    async def _tick(self) -> None:
        """One evaluation cycle — reads stats, decides, writes event, updates traffic."""
        async with get_session_factory()() as session:
            exp_repo = ExperimentRepository(session)
            experiment = await exp_repo.get_active_experiment()

            if experiment is None:
                logger.debug("promotion_tick_skipped", reason="no active experiment")
                return

            # ── Read stats ───────────────────────────────────────────
            log_repo = ShadowLogRepository(session)
            stats = await log_repo.get_summary_stats()

            # ── Evaluate strategy ────────────────────────────────────
            decision = self._strategy.evaluate(stats)

            # ── Compute traffic deltas with hard safety clamps ───────
            traffic_before = self._shadow_router.current_traffic_percent

            if decision.action == PromotionAction.promote:
                raw_after = traffic_before + _PROMOTE_STEP
            elif decision.action == PromotionAction.rollback:
                raw_after = _TRAFFIC_MIN
            else:
                raw_after = traffic_before

            traffic_after = max(_TRAFFIC_MIN, min(_TRAFFIC_MAX, raw_after))

            # ── Apply change ─────────────────────────────────────────
            if traffic_after != traffic_before:
                self._shadow_router.update_traffic_percent(traffic_after)
                await exp_repo.update_traffic_percent(experiment.id, traffic_after)

            # ── Persist event ─────────────────────────────────────────
            promo_repo = PromotionRepository(session)
            await promo_repo.save_event(
                experiment_id=experiment.id,
                decision=decision.action.value,
                traffic_before=traffic_before,
                traffic_after=traffic_after,
                reason=decision.reason,
                stats=stats,
            )

            await session.commit()

            # ── Log every decision (hold included) ────────────────────
            logger.info(
                "promotion_decision",
                experiment_id=str(experiment.id),
                experiment_name=experiment.name,
                strategy=type(self._strategy).__name__,
                decision=decision.action.value,
                reason=decision.reason,
                traffic_before=round(traffic_before, 2),
                traffic_after=round(traffic_after, 2),
                run_count=stats.run_count,
                avg_semantic=round(stats.avg_semantic_similarity or 0.0, 4),
                avg_latency_ratio=round(stats.avg_latency_ratio or 0.0, 4),
                divergence_rate=round(stats.divergence_rate or 0.0, 4),
            )
