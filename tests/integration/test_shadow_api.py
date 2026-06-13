"""Integration tests for the FastAPI application.

All external dependencies are replaced by lightweight mocks via the `client`
fixture defined in conftest.py — no real Anthropic API calls, no Postgres, no
Redis, no ML models loaded.
"""
from __future__ import annotations

import pytest
from httpx import AsyncClient


pytestmark = pytest.mark.asyncio


# ─────────────────────────────────────────────────────────────────────────────
# /health — liveness
# ─────────────────────────────────────────────────────────────────────────────

class TestLiveness:
    async def test_health_returns_200(self, client: AsyncClient):
        response = await client.get("/health")
        assert response.status_code == 200

    async def test_health_body_is_ok(self, client: AsyncClient):
        response = await client.get("/health")
        assert response.json() == {"status": "ok"}


# ─────────────────────────────────────────────────────────────────────────────
# /ready — readiness
# ─────────────────────────────────────────────────────────────────────────────

class TestReadiness:
    async def test_ready_returns_200_when_all_deps_up(self, client: AsyncClient):
        response = await client.get("/ready")
        assert response.status_code == 200

    async def test_ready_body_shows_all_checks_ok(self, client: AsyncClient):
        data = (await client.get("/ready")).json()
        assert data["status"] == "ok"
        assert data["checks"]["postgres"] == "ok"
        assert data["checks"]["redis"] == "ok"
        assert data["checks"]["shadow_router"] == "ok"


# ─────────────────────────────────────────────────────────────────────────────
# POST /v1/shadow/chat
# ─────────────────────────────────────────────────────────────────────────────

_CHAT_PAYLOAD = {
    "messages": [{"role": "user", "content": "Tell me about Python async programming."}],
    "max_tokens": 512,
}


class TestShadowChat:
    async def test_chat_returns_200(self, client: AsyncClient):
        response = await client.post("/v1/shadow/chat", json=_CHAT_PAYLOAD)
        assert response.status_code == 200

    async def test_chat_response_has_required_fields(self, client: AsyncClient):
        data = (await client.post("/v1/shadow/chat", json=_CHAT_PAYLOAD)).json()
        assert "request_id" in data
        assert "model" in data
        assert "content" in data
        assert "usage" in data
        assert "stop_reason" in data
        assert "shadowed" in data
        assert "latency_ms" in data

    async def test_chat_content_matches_mocked_primary_response(self, client: AsyncClient):
        data = (await client.post("/v1/shadow/chat", json=_CHAT_PAYLOAD)).json()
        # The mock router returns make_shadow_call_result(shadowed=False) whose
        # primary text is "Primary: async Python uses coroutines."
        assert "coroutines" in data["content"]

    async def test_chat_model_is_primary_model(self, client: AsyncClient):
        data = (await client.post("/v1/shadow/chat", json=_CHAT_PAYLOAD)).json()
        assert data["model"] == "claude-sonnet-4-6"

    async def test_chat_returns_422_on_missing_messages(self, client: AsyncClient):
        response = await client.post("/v1/shadow/chat", json={"max_tokens": 512})
        assert response.status_code == 422

    async def test_chat_returns_422_on_invalid_temperature(self, client: AsyncClient):
        payload = {**_CHAT_PAYLOAD, "temperature": 5.0}  # > 2.0 → validation error
        response = await client.post("/v1/shadow/chat", json=payload)
        assert response.status_code == 422

    async def test_chat_stop_reason_is_end_turn(self, client: AsyncClient):
        data = (await client.post("/v1/shadow/chat", json=_CHAT_PAYLOAD)).json()
        assert data["stop_reason"] == "end_turn"

    async def test_chat_usage_has_token_counts(self, client: AsyncClient):
        data = (await client.post("/v1/shadow/chat", json=_CHAT_PAYLOAD)).json()
        usage = data["usage"]
        assert usage["input_tokens"] > 0
        assert usage["output_tokens"] > 0


# ─────────────────────────────────────────────────────────────────────────────
# POST /v1/experiments
# ─────────────────────────────────────────────────────────────────────────────

_EXPERIMENT_PAYLOAD = {
    "name": "test-experiment-sonnet-vs-opus",
    "primary_model": "claude-sonnet-4-6",
    "shadow_model": "claude-opus-4-8",
    "traffic_percent": 20.0,
    "success_threshold": 0.85,
    "description": "Integration test experiment",
}


class TestExperiments:
    async def test_create_experiment_returns_201(self, client: AsyncClient):
        response = await client.post("/v1/experiments/", json=_EXPERIMENT_PAYLOAD)
        assert response.status_code == 201

    async def test_create_experiment_response_has_id(self, client: AsyncClient):
        data = (await client.post("/v1/experiments/", json=_EXPERIMENT_PAYLOAD)).json()
        assert "id" in data
        assert len(data["id"]) == 36  # UUID string length

    async def test_create_experiment_reflects_request_body(self, client: AsyncClient):
        data = (await client.post("/v1/experiments/", json=_EXPERIMENT_PAYLOAD)).json()
        assert data["name"] == _EXPERIMENT_PAYLOAD["name"]
        assert data["primary_model"] == _EXPERIMENT_PAYLOAD["primary_model"]
        assert data["shadow_model"] == _EXPERIMENT_PAYLOAD["shadow_model"]
        assert data["traffic_percent"] == _EXPERIMENT_PAYLOAD["traffic_percent"]
        assert data["success_threshold"] == _EXPERIMENT_PAYLOAD["success_threshold"]

    async def test_create_experiment_status_is_active(self, client: AsyncClient):
        data = (await client.post("/v1/experiments/", json=_EXPERIMENT_PAYLOAD)).json()
        assert data["status"] == "active"

    async def test_get_active_experiment_after_creation(self, client: AsyncClient):
        await client.post("/v1/experiments/", json=_EXPERIMENT_PAYLOAD)
        response = await client.get("/v1/experiments/active")
        assert response.status_code == 200
        assert response.json()["name"] == _EXPERIMENT_PAYLOAD["name"]

    async def test_get_active_returns_404_when_none_exists(self, client: AsyncClient):
        response = await client.get("/v1/experiments/active")
        assert response.status_code == 404

    async def test_create_experiment_returns_422_on_missing_name(self, client: AsyncClient):
        payload = {k: v for k, v in _EXPERIMENT_PAYLOAD.items() if k != "name"}
        response = await client.post("/v1/experiments/", json=payload)
        assert response.status_code == 422

    async def test_create_experiment_returns_422_on_traffic_out_of_range(
        self, client: AsyncClient
    ):
        payload = {**_EXPERIMENT_PAYLOAD, "traffic_percent": 150.0}
        response = await client.post("/v1/experiments/", json=payload)
        assert response.status_code == 422
