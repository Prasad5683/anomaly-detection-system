"""
app/core/config.py
==================
Central configuration loaded from environment variables / .env file.
All secrets (API keys) are read here — never hardcoded elsewhere.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from typing import Literal


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ───────────────────────────────────────────────────────────────────
    app_name: str = "Anomaly Detection System"
    app_version: str = "1.0.0"
    debug: bool = False

    # ── Database ──────────────────────────────────────────────────────────────
    database_url: str = "sqlite+aiosqlite:///./anomaly_detection.db"

    # ── File Upload ───────────────────────────────────────────────────────────
    upload_dir: str = "uploads"
    max_upload_size_mb: int = 50

    # ── ML Detection Defaults ─────────────────────────────────────────────────
    default_contamination: float = Field(default=0.05, ge=0.001, le=0.5)
    default_zscore_threshold: float = Field(default=3.0, ge=1.0, le=10.0)
    default_top_n_features: int = Field(default=3, ge=1, le=10)
    missing_value_threshold: float = Field(default=0.4, ge=0.0, le=1.0)

    # ── LLM ───────────────────────────────────────────────────────────────────
    llm_provider: Literal["openai", "anthropic", "mock"] = "mock"
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    llm_model_openai: str = "gpt-4o-mini"
    llm_model_anthropic: str = "claude-3-haiku-20240307"
    llm_timeout_seconds: int = 30

    # ── CORS ──────────────────────────────────────────────────────────────────
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000"]

    @property
    def effective_llm_provider(self) -> str:
        """Returns 'mock' if no real API key is configured."""
        if self.llm_provider == "openai" and self.openai_api_key:
            return "openai"
        if self.llm_provider == "anthropic" and self.anthropic_api_key:
            return "anthropic"
        return "mock"


settings = Settings()
