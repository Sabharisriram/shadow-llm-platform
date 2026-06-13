"""
Shared fixtures for the test suite.

  db_engine / db_session  —  in-memory SQLite, for unit tests that need ORM
  client                  —  httpx AsyncClient wired to the FastAPI app with
                             all external deps (Postgres, Redis, ML models,
                             Anthropic APIs) replaced by lightweight mocks.

ASGITransport does NOT trigger the FastAPI lifespan, so we inject mocked
state into app.state and override the DB dependency directly.
"""
from __future__ import annotations

import uuid
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.database.models import Base
from app.traffic_splitter.models import (
    LLMContent,
    LLMResponse,
    LLMUsage,
    ShadowCallResult,
)

_SQLITE_URL = "sqlite+aiosqlite:///:memory:"


# ── Response factories ────────────────────────────────────────────────────────

def make_llm_response(
    model: str = "claude-sonnet-4-6",
    text: str = "This is a test response from the primary model.",
    input_tokens: int = 50,
    output_tokens: int = 100,
) -> LLMResponse:
    """Build a minimal LLMResponse for use in unit and integration tests."""
    return LLMResponse(
        id="msg-test-001",
        model=model,
        content=[LLMContent(type="text", text=text)],
        usage=LLMUsage(input_tokens=input_tokens, output_tokens=output_tokens),
        stop_reason="end_turn",
    )


def make_shadow_call_result(
    primary_text: str = "Primary: async Python uses coroutines.",
    shadow_text: str = "Shadow: Python async leverages coroutines.",
    shadowed: bool = True,
) -> ShadowCallResult:
    """Build a ShadowCallResult without making any real LLM calls."""
    return ShadowCallResult(
        request_id=str(uuid.uuid4()),
        primary_response=make_llm_response(
            model="claude-sonnet-4-6", text=primary_text
        ),
        primary_latency_ms=120.0,
        shadowed=shadowed,
        shadow_response=(
            make_llm_response(model="claude-opus-4-8", text=shadow_text)
            if shadowed
            else None
        ),
        shadow_latency_ms=180.0 if shadowed else None,
        tags={},
    )


# ── DB fixtures ───────────────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def db_engine():
    """In-memory SQLite engine with all ORM tables created."""
    engine = create_async_engine(_SQLITE_URL, echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def db_session(db_engine) -> AsyncGenerator[AsyncSession, None]:
    """Async DB session backed by in-memory SQLite. Used in unit tests."""
    factory = async_sessionmaker(db_engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session


# ── Integration test client ───────────────────────────────────────────────────

@pytest_asyncio.fixture
async def client() -> AsyncGenerator[AsyncClient, None]:
    """
    httpx AsyncClient wired to the full FastAPI app with all external deps mocked:

    - ShadowRouter   →  AsyncMock; route() immediately returns make_shadow_call_result()
    - Redis          →  AsyncMock; ping() returns True
    - DB session     →  in-memory SQLite via dependency_overrides
    - get_engine     →  same SQLite engine (used by /ready Postgres check)
    - ML models      →  never loaded (lifespan is not triggered by ASGITransport)
    """
    from app.core.dependencies import get_db_session
    from app.main import app

    # Fresh in-memory DB for this test's routes.
    engine = create_async_engine(_SQLITE_URL, echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def _override_db() -> AsyncGenerator[AsyncSession, None]:
        async with session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    app.dependency_overrides[get_db_session] = _override_db

    # Mock ShadowRouter — route() returns canned result with no real API call.
    mock_router = AsyncMock()
    mock_router.route.return_value = make_shadow_call_result(shadowed=False)
    mock_router._primary_client = MagicMock()  # truthy → /ready shadow_router check passes
    mock_router.update_traffic_percent = MagicMock()

    # Mock Redis — ping() resolves without a real Redis server.
    mock_redis = AsyncMock()
    mock_redis.ping.return_value = True

    # Inject directly into app state — lifespan does not run here.
    app.state.shadow_router = mock_router
    app.state.redis = mock_redis

    # Patch get_engine in the health module so /ready can run SELECT 1 on SQLite.
    with patch("app.api.v1.routes.health.get_engine", return_value=engine):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as c:
            yield c

    # Teardown: reset shared state so tests don't bleed into each other.
    app.dependency_overrides.clear()
    del app.state.shadow_router
    del app.state.redis
    await engine.dispose()
