"""Unit tests for the comparator module.

All tests are pure unit tests — no database, no real LLM calls, no ML models
loaded. The SentenceTransformer is patched so tests run without a GPU and
without downloading any model weights.
"""
from __future__ import annotations

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from app.comparator.metrics import (
    ComparisonResult,
    CostDelta,
    LatencyDelta,
    ScoreResult,
    TokenDelta,
    compute_cost,
    get_model_pricing,
)
from app.comparator.scorers import SemanticScorer, _MIN_TEXT_LEN


# ─────────────────────────────────────────────────────────────────────────────
# SemanticScorer
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def scorer_and_model():
    """SemanticScorer backed by a fully mocked sentence_transformers module.

    patch("sentence_transformers.SentenceTransformer") would import the module
    first — which crashes on this environment (huggingface_hub API mismatch).
    Injecting via sys.modules avoids the import entirely.
    """
    import sys

    mock_model = MagicMock()
    mock_st_module = MagicMock()
    mock_st_module.SentenceTransformer.return_value = mock_model

    with patch.dict(sys.modules, {"sentence_transformers": mock_st_module}):
        scorer = SemanticScorer()
        yield scorer, mock_model


class TestSemanticScorer:
    def test_identical_texts_return_one(self, scorer_and_model):
        scorer, mock_model = scorer_and_model
        # Two identical unit vectors have cosine similarity == 1.0.
        unit = np.array([0.6, 0.0, 0.8])
        mock_model.encode.return_value = np.array([unit, unit])

        result = scorer.score("hello world test", "hello world test")

        assert result == pytest.approx(1.0)

    def test_orthogonal_texts_return_zero(self, scorer_and_model):
        scorer, mock_model = scorer_and_model
        # Orthogonal unit vectors have cosine similarity == 0.0.
        mock_model.encode.return_value = np.array([[1.0, 0.0], [0.0, 1.0]])

        result = scorer.score(
            "the cat sat on the mat",
            "quantum computing algorithms",
        )

        assert result == pytest.approx(0.0)

    def test_empty_first_arg_returns_zero(self, scorer_and_model):
        scorer, mock_model = scorer_and_model
        result = scorer.score("", "some meaningful text here")
        assert result == 0.0
        mock_model.encode.assert_not_called()

    def test_empty_second_arg_returns_zero(self, scorer_and_model):
        scorer, mock_model = scorer_and_model
        result = scorer.score("some meaningful text here", "")
        assert result == 0.0
        mock_model.encode.assert_not_called()

    def test_both_empty_returns_zero(self, scorer_and_model):
        scorer, mock_model = scorer_and_model
        result = scorer.score("", "")
        assert result == 0.0
        mock_model.encode.assert_not_called()

    def test_text_shorter_than_min_len_returns_zero(self, scorer_and_model):
        scorer, mock_model = scorer_and_model
        # "hi" is 2 chars, which is < _MIN_TEXT_LEN (3).
        result = scorer.score("hi", "a much longer meaningful piece of text")
        assert result == 0.0
        mock_model.encode.assert_not_called()

    def test_score_clamped_to_unit_interval(self, scorer_and_model):
        scorer, mock_model = scorer_and_model
        # Simulate floating-point drift that nudges the dot product above 1.0.
        unit = np.array([1.0, 0.0])
        mock_model.encode.return_value = np.array([unit * 1.0001, unit])

        result = scorer.score("long enough text a", "long enough text b")

        assert 0.0 <= result <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# compute_cost / get_model_pricing
# ─────────────────────────────────────────────────────────────────────────────

class TestComputeCost:
    def test_sonnet_cost_exact(self):
        # 1000 input @ $3/1M + 500 output @ $15/1M
        expected = (3.00 / 1_000_000) * 1000 + (15.00 / 1_000_000) * 500
        assert compute_cost("claude-sonnet-4-6", 1000, 500) == pytest.approx(expected)

    def test_haiku_cost_exact(self):
        # 2000 input @ $1/1M + 1000 output @ $5/1M
        expected = (1.00 / 1_000_000) * 2000 + (5.00 / 1_000_000) * 1000
        assert compute_cost("claude-haiku-4-5", 2000, 1000) == pytest.approx(expected)

    def test_opus_cost_exact(self):
        expected = (5.00 / 1_000_000) * 500 + (25.00 / 1_000_000) * 250
        assert compute_cost("claude-opus-4-8", 500, 250) == pytest.approx(expected)

    def test_haiku_is_cheaper_than_opus_per_token(self):
        haiku = compute_cost("claude-haiku-4-5", 1000, 1000)
        opus = compute_cost("claude-opus-4-8", 1000, 1000)
        assert haiku < opus

    def test_unknown_model_returns_zero(self):
        assert compute_cost("gpt-4o", 1000, 1000) == 0.0
        assert compute_cost("unknown-model", 500, 200) == 0.0

    def test_zero_tokens_returns_zero(self):
        assert compute_cost("claude-sonnet-4-6", 0, 0) == 0.0

    def test_versioned_name_resolves_via_prefix(self):
        # "claude-haiku-4-5-20251001" should match the "claude-haiku-4-5" tier.
        versioned = compute_cost("claude-haiku-4-5-20251001", 1000, 0)
        canonical = compute_cost("claude-haiku-4-5", 1000, 0)
        assert versioned == pytest.approx(canonical)

    def test_get_model_pricing_returns_none_for_unknown(self):
        assert get_model_pricing("gpt-5-ultra") is None

    def test_get_model_pricing_exact_match(self):
        pricing = get_model_pricing("claude-fable-5")
        assert pricing is not None
        input_price, output_price = pricing
        assert input_price == pytest.approx(10.00 / 1_000_000)
        assert output_price == pytest.approx(50.00 / 1_000_000)


# ─────────────────────────────────────────────────────────────────────────────
# ComparisonResult.significant_divergence flag
# ─────────────────────────────────────────────────────────────────────────────

def _make_comparison(semantic: float) -> ComparisonResult:
    return ComparisonResult(
        primary_model="claude-sonnet-4-6",
        shadow_model="claude-opus-4-8",
        latency=LatencyDelta(primary_ms=200.0, shadow_ms=250.0),
        tokens=TokenDelta(
            primary_input=100, primary_output=200,
            shadow_input=100, shadow_output=210,
        ),
        cost=CostDelta(primary_cost_usd=0.005, shadow_cost_usd=0.012),
        scores=ScoreResult(semantic_similarity=semantic, lexical_bleu=0.55),
        significant_divergence=semantic < 0.75,
    )


class TestSignificantDivergenceFlag:
    def test_flag_set_when_score_below_threshold(self):
        assert _make_comparison(0.70).significant_divergence is True

    def test_flag_set_at_score_just_under_threshold(self):
        assert _make_comparison(0.749).significant_divergence is True

    def test_flag_clear_at_exact_threshold(self):
        assert _make_comparison(0.75).significant_divergence is False

    def test_flag_clear_when_score_above_threshold(self):
        assert _make_comparison(0.90).significant_divergence is False

    def test_flag_set_at_zero_similarity(self):
        assert _make_comparison(0.0).significant_divergence is True

    def test_flag_clear_at_perfect_similarity(self):
        assert _make_comparison(1.0).significant_divergence is False


# ─────────────────────────────────────────────────────────────────────────────
# LatencyDelta computed properties
# ─────────────────────────────────────────────────────────────────────────────

class TestLatencyDelta:
    def test_delta_ms_positive_when_shadow_slower(self):
        ld = LatencyDelta(primary_ms=200.0, shadow_ms=250.0)
        assert ld.delta_ms == pytest.approx(50.0)

    def test_ratio_gt_one_when_shadow_slower(self):
        ld = LatencyDelta(primary_ms=200.0, shadow_ms=250.0)
        assert ld.ratio == pytest.approx(1.25)

    def test_ratio_zero_when_primary_is_zero(self):
        ld = LatencyDelta(primary_ms=0.0, shadow_ms=100.0)
        assert ld.ratio == 0.0
