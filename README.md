# Shadow LLM Platform

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docker.com)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)](https://postgresql.org)
[![Redis](https://img.shields.io/badge/Redis-7-DC382D?logo=redis&logoColor=white)](https://redis.io)
[![Prometheus](https://img.shields.io/badge/Prometheus-Grafana-E6522C?logo=prometheus&logoColor=white)](https://prometheus.io)
[![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)](https://react.dev)

> **Production-grade MLOps platform for shadow-deploying LLM models — validate a new model on live traffic before cutover, with zero user impact.**

---

## The Problem

Swapping one AI model for another in production is not like deploying a bug fix. The risks are qualitative, not binary.

A new model might score higher on standard benchmarks while producing subtly worse responses for *your* specific prompts and *your* users. It might be faster on average but dramatically slower on long contexts. It might cost 40% less per token while being 20% more verbose, which erases the savings. You might not notice any of this until customers start complaining — and by then, reputation damage is already done.

Traditional approaches don't solve this:

- **Offline eval sets** don't capture the full distribution of real production queries.
- **Canary releases** split *users* between models, so some users get a worse experience if the new model underperforms.
- **A/B testing** works for click-through rates, not open-ended language quality — there's no clean binary success metric.
- **Staging environments** don't have real traffic, so they can't reveal production failure modes.

---

## The Solution

Shadow deployment solves this by **mirroring production traffic to the new model without affecting the user**.

Every request your users send to the primary model is *also* sent to the shadow model — asynchronously, in the background, after the user has already received their response. The shadow response is never shown to the user. It's captured, compared to the primary response using semantic similarity and lexical scoring, and stored for analysis.

This means you can run the new model against 100% of real production traffic, risk-free, for as long as you need — days or weeks — before making any routing decision.

```
User ──► Primary model ──► Response returned immediately (no latency added)
              │
              └──► Shadow model ──► Response captured silently in background
                                          │
                                          ▼
                               Score similarity, log delta,
                               update Grafana dashboard,
                               auto-adjust traffic via promotion engine
```

When the shadow model consistently meets your quality threshold (configurable semantic similarity), the auto-promotion engine gradually increases its traffic share — 0% → 10% → 20% → ... → 100% — until it becomes the new primary.

---

## Screenshots

![Chat UI](docs/screenshots/chat.png)

![Shadow Runs](docs/screenshots/shadow-runs.png)

![Experiments](docs/screenshots/experiments.png)

![System Status](docs/screenshots/system-status.png)

![Grafana Dashboard](docs/screenshots/grafana.png)

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                      React Frontend  (localhost:5173)                     │
│   Chat · Experiments · Shadow Runs · System Status                        │
└───────────────────────────────────┬──────────────────────────────────────┘
                                    │  REST  /v1/shadow/*   /v1/experiments/*
                                    ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                    FastAPI  +  Uvicorn  (port 8000)                       │
│                                                                           │
│   RequestIDMiddleware  ──►  RequestTimingMiddleware  ──►  CORSMiddleware  │
│                                                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐ │
│  │                          ShadowRouter                                │ │
│  │                                                                      │ │
│  │  1. Call primary LLM  (httpx pool · tenacity 3× retry)              │ │
│  │     └─► returns response to caller immediately                      │ │
│  │                                                                      │ │
│  │  2. Sample N% of requests ──► asyncio background task               │ │
│  │     └─► shadow LLM call  (never on the critical path)               │ │
│  │                                                                      │ │
│  │  3. Background task pipeline:                                        │ │
│  │       ComparatorEngine  (ThreadPoolExecutor, max_workers=2)          │ │
│  │         ├─ SemanticScorer   MiniLM-L6-v2 · cosine similarity         │ │
│  │         └─ LexicalScorer   NLTK BLEU-4                               │ │
│  │       → ComparisonResult  (frozen dataclass)                         │ │
│  │       → ShadowLogRepository.save_run()  ──► PostgreSQL               │ │
│  │       → Prometheus metrics  +  OTel span                             │ │
│  └─────────────────────────────────────────────────────────────────────┘ │
│                                                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐ │
│  │  PromotionEngine  (asyncio task · evaluates every 5 min)            │ │
│  │    get_summary_stats()  ←  1-hour rolling PostgreSQL window          │ │
│  │    Strategy.evaluate(stats)                                          │ │
│  │      ├─ promote   → traffic += 10 pp  (max 100%)                    │ │
│  │      ├─ hold      → no change                                        │ │
│  │      └─ rollback  → traffic = 0%  (emergency brake)                 │ │
│  │    PromotionRepository.save_event()  ──► audit log                  │ │
│  └─────────────────────────────────────────────────────────────────────┘ │
└──────────────┬──────────────────────┬──────────────────────┬─────────────┘
               ▼                      ▼                       ▼
         PostgreSQL                 Redis               Prometheus
       experiments              session cache            /metrics
       shadow_runs              rate limiting               │
       promotion_events                                     ▼
                                                         Grafana
                                                        dashboard
```

---

## Tech Stack

| Layer | Technology | Why |
|---|---|---|
| **API** | FastAPI 0.115 + Uvicorn | Async-native, automatic OpenAPI docs, `Annotated` dependency injection |
| **LLM routing** | httpx async + tenacity | Connection pool reuse, exponential backoff retry on 429/5xx |
| **ML scoring** | sentence-transformers MiniLM-L6-v2 | Multilingual semantic similarity; loaded once per process, run off-thread |
| **Lexical scoring** | NLTK BLEU-4 | Complementary n-gram metric; catches paraphrase divergence that fools cosine |
| **Database** | PostgreSQL 16 + asyncpg + SQLAlchemy 2.0 | Async ORM with `mapped_column`, repository pattern, zero raw SQL |
| **Migrations** | Alembic (async engine, NullPool) | Autogenerate from ORM metadata; same `.env` drives app and migrations |
| **Cache** | Redis 7 via redis.asyncio | Shared pool on `app.state`; ready for rate limiting and pub/sub |
| **Observability** | structlog + Prometheus + OpenTelemetry | Per-request `request_id` in every log line; OTLP gRPC export to collector |
| **Dashboards** | Grafana 11 | 4-panel dashboard: similarity trend, traffic split gauge, divergence rate, latency |
| **Frontend** | React 18 + Tailwind CSS (CDN, no build) | Single-file SPA — zero toolchain, works directly from `nginx:alpine` |
| **Containers** | Docker Compose | One command brings up 7 services: app, postgres, redis, prometheus, grafana, otel, frontend |
| **Testing** | pytest-asyncio + httpx + aiosqlite | In-memory SQLite fixtures; no ML models loaded; no external services hit |

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/Sabharisriram/shadow-llm-platform.git
cd shadow-llm-platform

# 2. Configure
cp .env.example .env
# Edit .env — set PRIMARY_LLM_API_KEY, SHADOW_LLM_API_KEY
# Models default to OpenRouter free-tier (no card required for testing)

# 3. Start everything
docker compose up -d

# 4. Run migrations
docker compose exec app alembic upgrade head

# 5. Seed sample data (optional — gives Grafana data immediately)
docker compose exec app python scripts/seed_db.py

# 6. Open the dashboard
open http://localhost:5173
```

| Service | URL | Credentials |
|---|---|---|
| **Dashboard** | http://localhost:5173 | — |
| **API docs** | http://localhost:8000/docs | — |
| **Grafana** | http://localhost:3000 | admin / admin |
| **Prometheus** | http://localhost:9090 | — |
| **Raw metrics** | http://localhost:8000/metrics | — |

**Import the Grafana dashboard:** Dashboards → Import → upload `dashboards/shadow_overview.json`.

### Running locally without Docker

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Requires Postgres + Redis running locally (see DATABASE_URL / REDIS_URL in .env)
alembic upgrade head
python scripts/seed_db.py
uvicorn app.main:app --reload --port 8000
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/v1/shadow/chat` | Route a chat request through the primary LLM; shadow fires asynchronously |
| `GET` | `/v1/shadow/runs` | Last N shadow run records with all comparison metrics (`?limit=20`) |
| `GET` | `/health` | Liveness probe — always 200 if the process is up |
| `GET` | `/ready` | Readiness probe — checks Postgres, Redis, and ShadowRouter |
| `POST` | `/v1/experiments/` | Create a named shadow experiment |
| `GET` | `/v1/experiments/active` | Fetch the current active experiment |
| `PATCH` | `/v1/experiments/{id}/traffic` | Live-adjust shadow traffic % (no restart needed) |
| `POST` | `/v1/experiments/{id}/complete` | Mark experiment complete and stop shadowing |
| `GET` | `/metrics` | Prometheus scrape endpoint |

All endpoints return structured JSON errors with `error_code`, `message`, and `details`.

---

## Running Tests

```bash
# Fast unit tests — no I/O, no ML models
pytest tests/unit -v

# Integration tests — in-memory SQLite, mocked LLM clients
pytest tests/integration -v

# Full suite with coverage report
pytest --cov=app --cov-report=term-missing

# Specific test file
pytest tests/unit/test_comparator.py -v
pytest tests/unit/test_traffic_splitter.py -v
```

Integration tests read required settings from `.env`, so run `cp .env.example .env` once before the first run.

Tests use `sqlite+aiosqlite:///:memory:` — no Postgres or Redis required. The `sentence_transformers` module is stubbed via `patch.dict(sys.modules, ...)` so tests run without downloading model weights.

---

## Project Structure

```
shadow-llm-platform/
├── app/
│   ├── main.py                        # App factory + lifespan wiring
│   ├── config/settings.py             # Pydantic-Settings, SecretStr for API keys
│   ├── api/v1/routes/
│   │   ├── shadow.py                  # POST /chat, GET /runs
│   │   ├── health.py                  # /health, /ready
│   │   └── experiments.py             # Experiment CRUD + live traffic patch
│   ├── traffic_splitter/
│   │   ├── router.py                  # Primary call + async shadow dispatch
│   │   ├── strategies.py              # Conservative / Aggressive / Rollback
│   │   └── models.py                  # LLMRequest, LLMResponse, ShadowCallResult
│   ├── comparator/
│   │   ├── engine.py                  # Async orchestrator (run_in_executor)
│   │   ├── metrics.py                 # Frozen dataclasses + per-model pricing table
│   │   └── scorers.py                 # SemanticScorer (MiniLM) + LexicalScorer (BLEU)
│   ├── database/
│   │   ├── models.py                  # Experiment, ShadowRun, PromotionEvent
│   │   ├── session.py                 # lru_cache'd engine + async session factory
│   │   └── repositories/             # shadow_log / experiment / promotion repos
│   ├── observability/
│   │   ├── logging.py                 # structlog JSON + contextvars request_id
│   │   ├── metrics.py                 # 5 Prometheus families (Histogram, Counter, Gauge)
│   │   └── tracing.py                 # OTel OTLP gRPC + BatchSpanProcessor
│   └── core/
│       ├── dependencies.py            # DbSessionDep, ShadowRouterDep, RedisDep
│       ├── exceptions.py              # Custom hierarchy + JSON error envelope
│       ├── middleware.py              # RequestID injection + timing header
│       └── promotion_engine.py        # asyncio background task loop
├── alembic/                           # Async migration environment (NullPool)
│   └── versions/
│       └── 6cd4a1ddf6af_initial_tables.py
├── frontend/
│   ├── index.html                     # Single-file React 18 + Tailwind CDN SPA
│   └── Dockerfile                     # nginx:alpine serving index.html
├── tests/
│   ├── conftest.py                    # SQLite fixtures, mock httpx, helper factories
│   ├── unit/
│   │   ├── test_comparator.py         # 25 tests: scorer, pricing, divergence flag
│   │   └── test_traffic_splitter.py   # 23 tests: all three strategies + boundaries
│   └── integration/
│       └── test_shadow_api.py         # 20 tests: /chat, /health, /ready, /experiments
├── scripts/seed_db.py                 # Inserts 1 experiment + 50 realistic shadow runs
├── dashboards/shadow_overview.json    # Grafana 10.x dashboard — 4 panels
├── observability/
│   ├── prometheus.yml                 # Scrape config (app + otel-collector)
│   └── otel-collector.yml             # OTLP receiver → Prometheus exporter
├── docker-compose.yml                 # 7-service stack
└── requirements.txt
```

---

## Resume Bullets

- **Built a production-grade LLM shadow deployment platform** in FastAPI + SQLAlchemy 2.0 async that mirrors live traffic to a candidate model without adding latency to the primary response path, then scores responses using sentence-transformers semantic similarity and NLTK BLEU on a `ThreadPoolExecutor` to keep the event loop unblocked.

- **Designed a pluggable auto-promotion engine** with three strategy classes (Conservative, Aggressive, Rollback) that evaluates a one-hour rolling `SummaryStats` window from PostgreSQL every five minutes, adjusts shadow traffic live via an in-memory override without restarting the server, and writes every promote / hold / rollback decision to a `promotion_events` audit table with a full metrics snapshot.

- **Implemented an end-to-end observability stack**: structlog JSON with per-request `request_id` propagated via `contextvars`, five Prometheus metric families (Histogram, Counter, Gauge) exposed as an ASGI sub-app at `/metrics`, OpenTelemetry OTLP spans per shadow run with semantic score attributes, and a four-panel Grafana dashboard covering similarity trend, traffic split, divergence rate, and latency comparison.

- **Built an async database layer** using SQLAlchemy 2.0 with asyncpg connection pooling, a repository pattern across `shadow_runs`, `experiments`, and `promotion_events`, and an Alembic async migration environment configured with `NullPool` and `conn.run_sync` to avoid connection reuse across the sync/async boundary.

- **Shipped a hermetic test suite** with in-memory SQLite fixtures (`sqlite+aiosqlite:///:memory:`), `patch.dict(sys.modules, ...)` to stub sentence-transformers without triggering the import, and mocked `ASGITransport` that exercises all four promotion strategies, the comparator's divergence flag and pricing table, and four live FastAPI endpoints — including the `/ready` readiness probe — without hitting any external service or loading any ML model weights.

---

## Engineering Decisions

### 1. `ThreadPoolExecutor` for ML inference instead of a dedicated worker process

`sentence_transformers` and NLTK BLEU are CPU-bound operations that would block the asyncio event loop and stall all concurrent HTTP handlers if called directly. A `ThreadPoolExecutor(max_workers=2)` inside `ComparatorEngine` lets both scorers run concurrently via `asyncio.gather(loop.run_in_executor(...), loop.run_in_executor(...))` while the event loop continues serving requests. A separate process would have been safer from GIL pressure but added deployment complexity (shared memory, IPC serialisation) that is unnecessary at the throughput of a shadow platform — ML inference runs only on *sampled* traffic, not every request.

### 2. Strong references to in-flight asyncio tasks in a `set`

Shadow calls use `asyncio.create_task()` to fire the background comparison without blocking the caller. Python's garbage collector can reclaim a `Task` object between the time `create_task` returns and the task's `done_callback` fires if no other reference exists — silently dropping the shadow result. Holding every in-flight task in `_pending_shadow_tasks: set[asyncio.Task]` with `task.add_done_callback(self._pending_shadow_tasks.discard)` keeps exactly one reference alive per task at zero memory overhead. The set is also drained during `stop()` so shutdown is always clean.

### 3. Frozen dataclasses for the entire comparison result pipeline

`ComparisonResult`, `LatencyDelta`, `TokenDelta`, `CostDelta`, and `ScoreResult` are all `@dataclass(frozen=True)`. The same result object flows through the database repository, the Prometheus recorder, and the OTel span writer inside the same background task. Mutability would let any one of those consumers silently corrupt the object before the next consumer reads it — a race condition that is hard to reproduce and impossible to detect at the type level. Frozen dataclasses make the objects safely shareable with zero runtime cost.

### 4. Shared safety guards extracted from all promotion strategies

All three strategy classes call the same `_check_rollback(semantic, divergence_rate)` and `_insufficient_data(run_count)` helpers defined at module level, with thresholds (`ROLLBACK_SEMANTIC_FLOOR = 0.60`, `ROLLBACK_DIVERGENCE_CEILING = 0.15`) as module-level constants. This means adding a fourth strategy cannot accidentally skip the emergency brake — the strategy must call `_check_rollback` explicitly, and there is exactly one place to update the thresholds. The alternative — a base class that enforces the guard via `super().evaluate()` — is easy to break by forgetting the `super()` call, and inheritance adds indirection for something that is fundamentally a policy, not a capability.
