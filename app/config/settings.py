from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ──────────────────────────────────────────────────────────
    app_env: Literal["development", "staging", "production"] = "development"
    app_host: str = "0.0.0.0"
    app_port: int = Field(default=8000, ge=1, le=65535)
    app_log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    secret_key: SecretStr

    # ── Database ─────────────────────────────────────────────────────
    database_url: str
    database_pool_size: int = Field(default=10, ge=1, le=100)
    database_max_overflow: int = Field(default=20, ge=0, le=100)

    # ── Redis ────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"

    # ── Primary LLM ──────────────────────────────────────────────────
    primary_llm_provider: str = "anthropic"
    primary_llm_base_url: str = "https://api.anthropic.com"
    primary_llm_api_key: SecretStr
    primary_llm_model: str = "claude-sonnet-4-6"

    # ── Shadow LLM ───────────────────────────────────────────────────
    shadow_llm_provider: str = "anthropic"
    shadow_llm_base_url: str = "https://api.anthropic.com"
    shadow_llm_api_key: SecretStr
    shadow_llm_model: str = "claude-opus-4-8"

    # ── Traffic Splitter ─────────────────────────────────────────────
    shadow_traffic_percent: float = Field(default=10.0, ge=0.0, le=100.0)
    shadow_async_mode: bool = True
    shadow_timeout_seconds: int = Field(default=30, ge=1, le=300)

    # ── Observability ────────────────────────────────────────────────
    otel_exporter_otlp_endpoint: str = "http://localhost:4317"
    otel_service_name: str = "shadow-llm-platform"
    prometheus_metrics_port: int = Field(default=9090, ge=1024, le=65535)

    # ── Feature flags ────────────────────────────────────────────────
    enable_shadow_logging: bool = True
    enable_response_diff: bool = True
    enable_cost_tracking: bool = True

    # ─────────────────────────────────────────────────────────────────
    # Validators
    # ─────────────────────────────────────────────────────────────────

    @field_validator("secret_key", mode="before")
    @classmethod
    def secret_key_length(cls, v: str) -> str:
        if len(v) < 32:
            raise ValueError("SECRET_KEY must be at least 32 characters")
        return v

    @field_validator("database_url")
    @classmethod
    def database_url_scheme(cls, v: str) -> str:
        if not v.startswith(("postgresql", "sqlite")):
            raise ValueError("DATABASE_URL must use a postgresql or sqlite scheme")
        return v

    @model_validator(mode="after")
    def production_constraints(self) -> "Settings":
        if self.app_env == "production":
            if self.secret_key.get_secret_value() == "change-me-in-production":
                raise ValueError("Replace SECRET_KEY before deploying to production")
            if self.shadow_traffic_percent > 50:
                raise ValueError(
                    "SHADOW_TRAFFIC_PERCENT >50% in production is likely a misconfiguration"
                )
        return self

    # ─────────────────────────────────────────────────────────────────
    # Computed properties
    # ─────────────────────────────────────────────────────────────────

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def cors_origins(self) -> list[str]:
        if self.app_env == "production":
            return []
        # Explicit local origins so allow_credentials=True works correctly.
        # The CORS spec prohibits pairing credentials with a wildcard origin.
        return [
            "http://localhost:5173",   # frontend (nginx / Vite)
            "http://localhost:3000",   # Grafana
            "http://localhost:8000",   # API /docs
            "http://127.0.0.1:5173",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:8000",
        ]

    @property
    def primary_llm_headers(self) -> dict[str, str]:
        if self.primary_llm_provider == "openrouter":
            return {
                "Authorization": f"Bearer {self.primary_llm_api_key.get_secret_value()}",
                "Content-Type": "application/json",
            }
        return {
            "x-api-key": self.primary_llm_api_key.get_secret_value(),
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

    @property
    def shadow_llm_headers(self) -> dict[str, str]:
        if self.shadow_llm_provider == "openrouter":
            return {
                "Authorization": f"Bearer {self.shadow_llm_api_key.get_secret_value()}",
                "Content-Type": "application/json",
            }
        return {
            "x-api-key": self.shadow_llm_api_key.get_secret_value(),
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
