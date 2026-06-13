"""Alembic migration environment — async SQLAlchemy edition.

Run migrations:
    alembic upgrade head

Generate a new migration after editing models.py:
    alembic revision --autogenerate -m "describe change here"

The env always reads the live DATABASE_URL from the application settings so
the same .env file that drives the app also drives migrations — no separate
alembic.ini URL needed in practice.
"""

from __future__ import annotations

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from app.config.settings import get_settings

# Import Base so Alembic's autogenerate can discover all mapped tables.
# Side-effect: registers Experiment and ShadowRun with the metadata.
from app.database.models import Base

# ─────────────────────────────────────────────────────────────────────────────
# Alembic Config object — provides access to values in alembic.ini
# ─────────────────────────────────────────────────────────────────────────────

alembic_cfg = context.config

if alembic_cfg.config_file_name is not None:
    fileConfig(alembic_cfg.config_file_name)

# The metadata object that autogenerate inspects to diff against the live schema.
target_metadata = Base.metadata


# ─────────────────────────────────────────────────────────────────────────────
# Offline mode — emit SQL to stdout instead of running against a live DB.
# Useful for generating SQL scripts for DBAs to review before applying.
# ─────────────────────────────────────────────────────────────────────────────

def run_migrations_offline() -> None:
    url = get_settings().database_url
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        # Include schema changes (e.g. enum additions) in autogenerate output.
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


# ─────────────────────────────────────────────────────────────────────────────
# Online mode — connect to the live database and run migrations.
# Uses NullPool so Alembic holds a single connection rather than a pool.
# ─────────────────────────────────────────────────────────────────────────────

def do_run_migrations(connection: object) -> None:
    context.configure(
        connection=connection,  # type: ignore[arg-type]
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    engine = create_async_engine(
        get_settings().database_url,
        # NullPool: Alembic runs migrations in one transaction on one connection.
        # A connection pool would keep idle connections open after the migration
        # command exits, which causes hang-on-exit in some environments.
        poolclass=NullPool,
    )
    async with engine.connect() as conn:
        await conn.run_sync(do_run_migrations)
    await engine.dispose()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
