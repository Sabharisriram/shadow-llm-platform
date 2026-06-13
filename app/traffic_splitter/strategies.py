"""Promotion strategies for the auto-promotion engine.

Each strategy implements ``evaluate(stats) -> PromotionDecision`` and encodes
a different risk/reward policy. The engine picks one strategy at startup and
calls it every tick.

Decision priority (all strategies):
  1. Insufficient data  → hold (never act on noise)
  2. Rollback triggers  → rollback (safety-first, checked before promotion)
  3. Promote thresholds → promote  (strategy-specific)
  4. Default            → hold
"""

from __future__ import annotations

import enum
from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.database.repositories.shadow_log import SummaryStats

# ── Shared safety constants ────────────────────────────────────────────────

# Minimum runs in the rolling window before any decision is made.
_MIN_RUNS: int = 10

# Universal rollback thresholds — identical across all strategies.
_ROLLBACK_SEMANTIC_FLOOR: float = 0.60
_ROLLBACK_DIVERGENCE_CEILING: float = 0.15


# ── Public types ───────────────────────────────────────────────────────────

class PromotionAction(str, enum.Enum):
    promote = "promote"
    hold = "hold"
    rollback = "rollback"


@dataclass(frozen=True)
class PromotionDecision:
    """Result of one strategy evaluation."""

    action: PromotionAction
    reason: str


class PromotionStrategy(ABC):
    """Common interface for all promotion strategies."""

    @abstractmethod
    def evaluate(self, stats: SummaryStats) -> PromotionDecision:
        """Evaluate the current window stats and return a decision."""


# ── Internal helpers ───────────────────────────────────────────────────────

def _insufficient_data(run_count: int) -> PromotionDecision | None:
    if run_count < _MIN_RUNS:
        return PromotionDecision(
            action=PromotionAction.hold,
            reason=f"insufficient data: {run_count}/{_MIN_RUNS} runs in window",
        )
    return None


def _check_rollback(
    semantic: float | None, divergence_rate: float | None
) -> PromotionDecision | None:
    """Return a rollback decision if any safety threshold is breached."""
    if semantic is not None and semantic < _ROLLBACK_SEMANTIC_FLOOR:
        return PromotionDecision(
            action=PromotionAction.rollback,
            reason=(
                f"semantic similarity {semantic:.3f} dropped below "
                f"rollback floor {_ROLLBACK_SEMANTIC_FLOOR}"
            ),
        )
    if divergence_rate is not None and divergence_rate > _ROLLBACK_DIVERGENCE_CEILING:
        return PromotionDecision(
            action=PromotionAction.rollback,
            reason=(
                f"divergence rate {divergence_rate:.1%} exceeds "
                f"ceiling {_ROLLBACK_DIVERGENCE_CEILING:.0%}"
            ),
        )
    return None


# ── Strategy implementations ───────────────────────────────────────────────

class ConservativeStrategy(PromotionStrategy):
    """Promote only when both semantic quality and latency meet strict thresholds.

    Suitable for high-stakes production deployments where quality regression
    must be nearly impossible to slip through.

    Promote when:  avg_semantic >= 0.85  AND  avg_latency_ratio < 1.20
    Rollback when: avg_semantic < 0.60   OR   divergence_rate > 0.15
    """

    SEMANTIC_THRESHOLD: float = 0.85
    LATENCY_RATIO_CEILING: float = 1.20

    def evaluate(self, stats: SummaryStats) -> PromotionDecision:
        if (d := _insufficient_data(stats.run_count)) is not None:
            return d

        semantic = stats.avg_semantic_similarity

        if (d := _check_rollback(semantic, stats.divergence_rate)) is not None:
            return d

        if semantic is None:
            return PromotionDecision(
                action=PromotionAction.hold,
                reason="no semantic similarity data in window",
            )

        if semantic >= self.SEMANTIC_THRESHOLD:
            ratio = stats.avg_latency_ratio
            if ratio is None or ratio < self.LATENCY_RATIO_CEILING:
                ratio_note = f", latency_ratio {ratio:.2f}" if ratio is not None else ""
                return PromotionDecision(
                    action=PromotionAction.promote,
                    reason=(
                        f"semantic {semantic:.3f} >= {self.SEMANTIC_THRESHOLD}"
                        f"{ratio_note} < {self.LATENCY_RATIO_CEILING}"
                    ),
                )
            return PromotionDecision(
                action=PromotionAction.hold,
                reason=(
                    f"semantic {semantic:.3f} meets threshold but "
                    f"latency_ratio {ratio:.2f} >= {self.LATENCY_RATIO_CEILING}"
                ),
            )

        return PromotionDecision(
            action=PromotionAction.hold,
            reason=f"semantic {semantic:.3f} below promote threshold {self.SEMANTIC_THRESHOLD}",
        )


class AggressiveStrategy(PromotionStrategy):
    """Promote at lower thresholds — faster ramp-up, same rollback safety guards.

    Suitable for low-stakes deployments or when speed of cutover matters more
    than extreme caution.

    Promote when:  avg_semantic >= 0.75  AND  avg_latency_ratio < 1.50
    Rollback when: avg_semantic < 0.60   OR   divergence_rate > 0.15
    """

    SEMANTIC_THRESHOLD: float = 0.75
    LATENCY_RATIO_CEILING: float = 1.50

    def evaluate(self, stats: SummaryStats) -> PromotionDecision:
        if (d := _insufficient_data(stats.run_count)) is not None:
            return d

        semantic = stats.avg_semantic_similarity

        if (d := _check_rollback(semantic, stats.divergence_rate)) is not None:
            return d

        if semantic is None:
            return PromotionDecision(
                action=PromotionAction.hold,
                reason="no semantic similarity data in window",
            )

        if semantic >= self.SEMANTIC_THRESHOLD:
            ratio = stats.avg_latency_ratio
            if ratio is None or ratio < self.LATENCY_RATIO_CEILING:
                ratio_note = f", latency_ratio {ratio:.2f}" if ratio is not None else ""
                return PromotionDecision(
                    action=PromotionAction.promote,
                    reason=(
                        f"semantic {semantic:.3f} >= {self.SEMANTIC_THRESHOLD}"
                        f"{ratio_note} < {self.LATENCY_RATIO_CEILING}"
                    ),
                )
            return PromotionDecision(
                action=PromotionAction.hold,
                reason=(
                    f"semantic {semantic:.3f} meets threshold but "
                    f"latency_ratio {ratio:.2f} >= {self.LATENCY_RATIO_CEILING}"
                ),
            )

        return PromotionDecision(
            action=PromotionAction.hold,
            reason=f"semantic {semantic:.3f} below promote threshold {self.SEMANTIC_THRESHOLD}",
        )


class RollbackStrategy(PromotionStrategy):
    """Defensive-only strategy: never promotes, rolls back on any quality signal.

    Use this when you suspect a shadow model is degrading and want the engine
    to automatically cut traffic to 0% without human intervention.

    Rollback when: divergence_rate > 0.15  OR  avg_semantic < 0.60
    Hold otherwise (never promote).
    """

    def evaluate(self, stats: SummaryStats) -> PromotionDecision:
        if (d := _insufficient_data(stats.run_count)) is not None:
            return d

        if (d := _check_rollback(stats.avg_semantic_similarity, stats.divergence_rate)) is not None:
            return d

        return PromotionDecision(
            action=PromotionAction.hold,
            reason="no rollback conditions triggered; holding current traffic",
        )
