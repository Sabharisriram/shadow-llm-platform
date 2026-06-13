"""Unit tests for the auto-promotion strategy classes.

All tests are pure logic — no database, no httpx, no mock patches required.
SummaryStats objects are constructed directly from known values so each test
exercises exactly one behavioural boundary.
"""
from __future__ import annotations

import pytest

from app.database.repositories.shadow_log import SummaryStats
from app.traffic_splitter.strategies import (
    AggressiveStrategy,
    ConservativeStrategy,
    PromotionAction,
    RollbackStrategy,
    _MIN_RUNS,
    _ROLLBACK_DIVERGENCE_CEILING,
    _ROLLBACK_SEMANTIC_FLOOR,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_stats(
    run_count: int = 20,
    avg_semantic_similarity: float | None = 0.90,
    avg_latency_ratio: float | None = 1.10,
    divergence_rate: float | None = 0.05,
    avg_cost_delta_usd: float | None = 0.001,
    avg_latency_delta_ms: float | None = 50.0,
) -> SummaryStats:
    """Build a SummaryStats with safe defaults, overrideable per test."""
    return SummaryStats(
        run_count=run_count,
        avg_semantic_similarity=avg_semantic_similarity,
        avg_cost_delta_usd=avg_cost_delta_usd,
        avg_latency_delta_ms=avg_latency_delta_ms,
        avg_latency_ratio=avg_latency_ratio,
        divergence_rate=divergence_rate,
    )


# ─────────────────────────────────────────────────────────────────────────────
# ConservativeStrategy
# ─────────────────────────────────────────────────────────────────────────────

class TestConservativeStrategy:
    def setup_method(self):
        self.strategy = ConservativeStrategy()

    def test_promotes_when_all_thresholds_met(self):
        stats = make_stats(avg_semantic_similarity=0.88, avg_latency_ratio=1.15)
        decision = self.strategy.evaluate(stats)
        assert decision.action == PromotionAction.promote

    def test_holds_when_semantic_below_promote_threshold(self):
        # 0.82 < SEMANTIC_THRESHOLD (0.85) → hold, not promote
        stats = make_stats(avg_semantic_similarity=0.82, avg_latency_ratio=1.10)
        decision = self.strategy.evaluate(stats)
        assert decision.action == PromotionAction.hold

    def test_holds_when_latency_ratio_too_high(self):
        # Semantic is fine but latency_ratio >= LATENCY_RATIO_CEILING (1.20) → hold
        stats = make_stats(avg_semantic_similarity=0.90, avg_latency_ratio=1.25)
        decision = self.strategy.evaluate(stats)
        assert decision.action == PromotionAction.hold

    def test_promotes_when_latency_ratio_is_none(self):
        # None latency ratio means no data → treated as acceptable
        stats = make_stats(avg_semantic_similarity=0.90, avg_latency_ratio=None)
        decision = self.strategy.evaluate(stats)
        assert decision.action == PromotionAction.promote

    def test_rollback_when_semantic_below_floor(self):
        stats = make_stats(avg_semantic_similarity=_ROLLBACK_SEMANTIC_FLOOR - 0.01)
        decision = self.strategy.evaluate(stats)
        assert decision.action == PromotionAction.rollback

    def test_rollback_when_divergence_rate_exceeds_ceiling(self):
        stats = make_stats(divergence_rate=_ROLLBACK_DIVERGENCE_CEILING + 0.01)
        decision = self.strategy.evaluate(stats)
        assert decision.action == PromotionAction.rollback

    def test_rollback_takes_priority_over_good_semantic(self):
        # Even perfect semantic score is overridden by divergence_rate > ceiling.
        stats = make_stats(
            avg_semantic_similarity=0.99,
            divergence_rate=_ROLLBACK_DIVERGENCE_CEILING + 0.05,
        )
        decision = self.strategy.evaluate(stats)
        assert decision.action == PromotionAction.rollback

    def test_holds_when_run_count_below_minimum(self):
        stats = make_stats(run_count=_MIN_RUNS - 1)
        decision = self.strategy.evaluate(stats)
        assert decision.action == PromotionAction.hold

    def test_hold_reason_mentions_insufficient_when_low_count(self):
        stats = make_stats(run_count=_MIN_RUNS - 1)
        decision = self.strategy.evaluate(stats)
        assert "insufficient" in decision.reason.lower()

    def test_reason_is_never_empty(self):
        cases = [
            make_stats(avg_semantic_similarity=0.90, avg_latency_ratio=1.10),  # promote
            make_stats(avg_semantic_similarity=0.80),  # hold — below threshold
            make_stats(avg_semantic_similarity=0.55),  # rollback — below floor
            make_stats(run_count=_MIN_RUNS - 1),  # hold — insufficient
        ]
        for stats in cases:
            decision = self.strategy.evaluate(stats)
            assert decision.reason, f"empty reason for action={decision.action}"

    def test_exact_semantic_threshold_promotes(self):
        stats = make_stats(
            avg_semantic_similarity=ConservativeStrategy.SEMANTIC_THRESHOLD,
            avg_latency_ratio=1.10,
        )
        decision = self.strategy.evaluate(stats)
        assert decision.action == PromotionAction.promote

    def test_exact_min_runs_is_sufficient(self):
        # _MIN_RUNS runs is exactly enough to pass the data gate.
        stats = make_stats(run_count=_MIN_RUNS, avg_semantic_similarity=0.90)
        decision = self.strategy.evaluate(stats)
        assert decision.action != PromotionAction.hold or "insufficient" not in decision.reason


# ─────────────────────────────────────────────────────────────────────────────
# AggressiveStrategy
# ─────────────────────────────────────────────────────────────────────────────

class TestAggressiveStrategy:
    def setup_method(self):
        self.strategy = AggressiveStrategy()

    def test_promotes_at_lower_semantic_threshold_than_conservative(self):
        # 0.80 is below ConservativeStrategy.SEMANTIC_THRESHOLD (0.85) but
        # above AggressiveStrategy.SEMANTIC_THRESHOLD (0.75) → should promote.
        stats = make_stats(avg_semantic_similarity=0.80, avg_latency_ratio=1.30)
        decision = self.strategy.evaluate(stats)
        assert decision.action == PromotionAction.promote

    def test_holds_when_latency_ratio_exceeds_aggressive_ceiling(self):
        stats = make_stats(avg_semantic_similarity=0.80, avg_latency_ratio=1.60)
        decision = self.strategy.evaluate(stats)
        assert decision.action == PromotionAction.hold

    def test_rollback_when_semantic_below_shared_floor(self):
        stats = make_stats(avg_semantic_similarity=0.55)
        decision = self.strategy.evaluate(stats)
        assert decision.action == PromotionAction.rollback

    def test_holds_on_insufficient_data(self):
        stats = make_stats(run_count=_MIN_RUNS - 1)
        decision = self.strategy.evaluate(stats)
        assert decision.action == PromotionAction.hold


# ─────────────────────────────────────────────────────────────────────────────
# RollbackStrategy
# ─────────────────────────────────────────────────────────────────────────────

class TestRollbackStrategy:
    def setup_method(self):
        self.strategy = RollbackStrategy()

    def test_triggers_rollback_on_high_divergence_rate(self):
        stats = make_stats(divergence_rate=_ROLLBACK_DIVERGENCE_CEILING + 0.05)
        decision = self.strategy.evaluate(stats)
        assert decision.action == PromotionAction.rollback

    def test_triggers_rollback_when_semantic_below_floor(self):
        stats = make_stats(avg_semantic_similarity=_ROLLBACK_SEMANTIC_FLOOR - 0.01)
        decision = self.strategy.evaluate(stats)
        assert decision.action == PromotionAction.rollback

    def test_never_promotes_even_with_perfect_metrics(self):
        stats = make_stats(
            avg_semantic_similarity=0.99,
            avg_latency_ratio=0.80,
            divergence_rate=0.0,
        )
        decision = self.strategy.evaluate(stats)
        assert decision.action != PromotionAction.promote

    def test_holds_when_no_rollback_condition_met(self):
        stats = make_stats(
            avg_semantic_similarity=0.80,
            divergence_rate=0.08,
        )
        decision = self.strategy.evaluate(stats)
        assert decision.action == PromotionAction.hold

    def test_holds_on_insufficient_data(self):
        stats = make_stats(run_count=_MIN_RUNS - 1)
        decision = self.strategy.evaluate(stats)
        assert decision.action == PromotionAction.hold

    def test_rollback_at_exact_divergence_ceiling_boundary(self):
        # Strictly greater than ceiling triggers rollback; equal does not.
        at_ceiling = make_stats(divergence_rate=_ROLLBACK_DIVERGENCE_CEILING)
        just_over = make_stats(divergence_rate=_ROLLBACK_DIVERGENCE_CEILING + 0.001)
        assert self.strategy.evaluate(at_ceiling).action == PromotionAction.hold
        assert self.strategy.evaluate(just_over).action == PromotionAction.rollback

    def test_rollback_at_exact_semantic_floor_boundary(self):
        at_floor = make_stats(avg_semantic_similarity=_ROLLBACK_SEMANTIC_FLOOR)
        just_under = make_stats(avg_semantic_similarity=_ROLLBACK_SEMANTIC_FLOOR - 0.001)
        assert self.strategy.evaluate(at_floor).action == PromotionAction.hold
        assert self.strategy.evaluate(just_under).action == PromotionAction.rollback
