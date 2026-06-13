from __future__ import annotations

from dataclasses import dataclass
from typing import Final

# Pricing in USD per token (input, output).
# Source: Anthropic API pricing (per-million rates divided by 1,000,000).
MODEL_PRICING: Final[dict[str, tuple[float, float]]] = {
    "claude-haiku-4-5":  (1.00 / 1_000_000,  5.00 / 1_000_000),
    "claude-sonnet-4-6": (3.00 / 1_000_000, 15.00 / 1_000_000),
    "claude-opus-4-8":   (5.00 / 1_000_000, 25.00 / 1_000_000),
    "claude-fable-5":    (10.00 / 1_000_000, 50.00 / 1_000_000),
}


def get_model_pricing(model: str) -> tuple[float, float] | None:
    """Return (input_price_per_token, output_price_per_token) for a model name.

    Uses prefix matching so versioned names like ``claude-haiku-4-5-20251001``
    still resolve to the correct pricing tier.
    """
    if model in MODEL_PRICING:
        return MODEL_PRICING[model]
    for key in MODEL_PRICING:
        if model.startswith(key):
            return MODEL_PRICING[key]
    return None


def compute_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Return total cost in USD for a given model and token counts.

    Returns 0.0 when the model is not in the pricing table rather than raising
    so the comparator never fails on an unknown model name.
    """
    pricing = get_model_pricing(model)
    if pricing is None:
        return 0.0
    input_price, output_price = pricing
    return input_price * input_tokens + output_price * output_tokens


# ─────────────────────────────────────────────────────────────────────────────
# Metric dataclasses
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class LatencyDelta:
    primary_ms: float
    shadow_ms: float

    @property
    def delta_ms(self) -> float:
        """Positive means shadow is slower than primary."""
        return self.shadow_ms - self.primary_ms

    @property
    def ratio(self) -> float:
        """shadow / primary latency ratio. Values >1 mean shadow is slower."""
        if self.primary_ms <= 0.0:
            return 0.0
        return self.shadow_ms / self.primary_ms


@dataclass(frozen=True)
class TokenDelta:
    primary_input: int
    primary_output: int
    shadow_input: int
    shadow_output: int

    @property
    def input_delta(self) -> int:
        return self.shadow_input - self.primary_input

    @property
    def output_delta(self) -> int:
        return self.shadow_output - self.primary_output

    @property
    def total_delta(self) -> int:
        return self.input_delta + self.output_delta


@dataclass(frozen=True)
class CostDelta:
    primary_cost_usd: float
    shadow_cost_usd: float

    @property
    def delta_usd(self) -> float:
        """Positive means shadow costs more than primary."""
        return self.shadow_cost_usd - self.primary_cost_usd


@dataclass(frozen=True)
class ScoreResult:
    """Similarity scores between primary and shadow responses."""

    semantic_similarity: float  # cosine similarity via sentence-transformers [0, 1]
    lexical_bleu: float         # sentence-level BLEU score via nltk         [0, 1]


@dataclass(frozen=True)
class ComparisonResult:
    """Complete result of comparing a primary/shadow response pair."""

    primary_model: str
    shadow_model: str
    latency: LatencyDelta
    tokens: TokenDelta
    cost: CostDelta
    scores: ScoreResult
    # True when semantic similarity falls below the engine's divergence threshold.
    significant_divergence: bool
