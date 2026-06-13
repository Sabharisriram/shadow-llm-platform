from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field


class LLMMessage(BaseModel):
    role: str
    content: str | list[dict[str, Any]]


class LLMRequest(BaseModel):
    """Provider-agnostic LLM request envelope.

    Extra fields are forwarded verbatim to the upstream API so callers can
    pass provider-specific parameters (e.g. top_p, stop_sequences) without
    needing changes here.
    """

    model_config = {"extra": "allow"}

    messages: list[LLMMessage]
    max_tokens: int = Field(default=1024, ge=1)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    system: str | None = None
    # `model` is intentionally omitted: the router injects the correct model
    # name per call so callers never need to know which model is primary/shadow.


class LLMUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class LLMContent(BaseModel):
    type: str
    text: str = ""
    model_config = {"extra": "allow"}


class LLMResponse(BaseModel):
    """Normalised response from an upstream LLM API call."""

    model_config = {"extra": "allow"}

    id: str
    model: str
    content: list[LLMContent]
    usage: LLMUsage
    stop_reason: str | None = None

    @property
    def text(self) -> str:
        """Convenience accessor for the first text block."""
        for block in self.content:
            if block.type == "text":
                return block.text
        return ""


@dataclass
class ShadowCallResult:
    """Outcome of a single routed request: primary response + optional shadow metadata."""

    request_id: str
    primary_response: LLMResponse
    primary_latency_ms: float
    shadowed: bool

    # Populated asynchronously by the shadow background task; None until then.
    shadow_response: LLMResponse | None = None
    shadow_latency_ms: float | None = None
    shadow_error: str | None = None

    # Arbitrary labels attached by the caller for experiment tracking.
    tags: dict[str, str] = field(default_factory=dict)
