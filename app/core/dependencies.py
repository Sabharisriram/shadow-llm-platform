"""
FastAPI dependency providers.

Import these with ``Depends()`` in route handlers:

    from app.core.dependencies import get_shadow_router, get_db_session, get_redis

All shared resources (ShadowRouter, Redis client) are stored on ``app.state``
by the lifespan in main.py so they are created once per process, not per request.
The database session is the exception — it is created per-request from the
shared engine's connection pool.
"""

from typing import Annotated, AsyncGenerator

import redis.asyncio as aioredis
from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import Settings
from app.config.settings import get_settings as _cached_settings
from app.database.session import get_session_factory
from app.traffic_splitter.router import ShadowRouter


# ─────────────────────────────────────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────────────────────────────────────

def get_settings() -> Settings:
    """Re-export the lru_cache'd settings so routes can Depends() on it."""
    return _cached_settings()


SettingsDep = Annotated[Settings, Depends(get_settings)]


# ─────────────────────────────────────────────────────────────────────────────
# Shadow Router
# ─────────────────────────────────────────────────────────────────────────────

def get_shadow_router(request: Request) -> ShadowRouter:
    """Return the ShadowRouter instance started by the app lifespan."""
    return request.app.state.shadow_router  # type: ignore[no-any-return]


ShadowRouterDep = Annotated[ShadowRouter, Depends(get_shadow_router)]


# ─────────────────────────────────────────────────────────────────────────────
# Redis
# ─────────────────────────────────────────────────────────────────────────────

def get_redis(request: Request) -> aioredis.Redis:
    """Return the shared Redis client (connection pool) started by the app lifespan."""
    return request.app.state.redis  # type: ignore[no-any-return]


RedisDep = Annotated[aioredis.Redis, Depends(get_redis)]


# ─────────────────────────────────────────────────────────────────────────────
# Database session
# ─────────────────────────────────────────────────────────────────────────────

async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """
    Yield a SQLAlchemy async session scoped to a single request.

    - Commits automatically on clean handler exit.
    - Rolls back on any exception so partial writes never escape the request
      boundary.
    - Uses the shared engine connection pool, so no new TCP connection is
      established per request under normal load.
    """
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


DbSessionDep = Annotated[AsyncSession, Depends(get_db_session)]
