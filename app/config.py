"""Application configuration loaded from .env and config/sources.yaml."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SOURCES_PATH = BASE_DIR / "config" / "sources.yaml"
DEFAULT_REPORTS_DIR = BASE_DIR / "reports"
DEFAULT_DATA_DIR = BASE_DIR / "data"


class SourceConfig(BaseModel):
    """Configuration for a single data source from config/sources.yaml."""

    id: str
    name: str
    group: str = "news"
    connector: str
    enabled: bool = True
    url: str = ""
    api_key_env: str | None = None
    max_articles: int = Field(default=30, ge=1, le=200)
    timeout_seconds: int = Field(default=20, ge=3, le=120)
    lookback_hours: int = Field(default=72, ge=1, le=720)
    max_retries: int = Field(default=2, ge=0, le=5)
    retry_backoff_seconds: float = Field(default=1.5, ge=0.1, le=30.0)
    min_interval_seconds: float = Field(default=0.5, ge=0.0, le=30.0)
    priority_assets: list[str] = Field(default_factory=list)
    options: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""

    def has_required_credential(self) -> bool:
        """Return True if no credential is required or the env var is non-empty."""
        if not self.api_key_env:
            return True
        return bool(os.getenv(self.api_key_env, "").strip())


class Settings(BaseModel):
    """Runtime settings loaded from environment variables / .env."""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    x_bearer_token: str = ""
    cryptoquant_api_key: str = ""

    app_host: str = "127.0.0.1"
    app_port: int = Field(default=8000, ge=1, le=65535)
    database_url: str = "sqlite:///./data/crypto_intel.db"

    nlp_engine: str = "lightweight"
    nlp_model: str = ""
    classifier_webhook_url: str = ""
    classifier_webhook_token: str = ""

    max_articles_per_source: int = Field(default=50, ge=1, le=200)
    max_articles_to_gemini: int = Field(default=30, ge=1, le=100)
    request_timeout_seconds: int = Field(default=20, ge=3, le=120)
    spam_score_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    min_relevance_score: float = Field(default=0.10, ge=0.0, le=1.0)
    max_retries: int = Field(default=2, ge=0, le=5)

    sources_config_path: Path = DEFAULT_SOURCES_PATH
    reports_dir: Path = DEFAULT_REPORTS_DIR

    @property
    def sqlite_path(self) -> Path:
        """Resolve SQLite file path from DATABASE_URL."""
        url = self.database_url.strip()
        if url == "sqlite:///:memory:":
            return Path(":memory:")
        if url.startswith("sqlite:///"):
            raw = url[len("sqlite:///") :]
            p = Path(raw)
            if not p.is_absolute():
                p = (BASE_DIR / p).resolve()
            return p
        p = Path(url)
        if not p.is_absolute():
            p = (BASE_DIR / p).resolve()
        return p

    def masked_summary(self) -> dict[str, Any]:
        """Return safe configuration overview with all secrets masked (never exposed)."""

        def _status(secret: str) -> str:
            return "Configured (hidden)" if secret.strip() else "Not set"

        return {
            "gemini_api_key": _status(self.gemini_api_key),
            "gemini_model": self.gemini_model,
            "x_bearer_token": _status(self.x_bearer_token),
            "cryptoquant_api_key": _status(self.cryptoquant_api_key),
            "app_host": self.app_host,
            "app_port": self.app_port,
            "database_url": self.database_url,
            "nlp_engine": self.nlp_engine,
            "nlp_model": self.nlp_model or "(engine default)",
            "classifier_webhook_url": self.classifier_webhook_url or "(not set)",
            "classifier_webhook_token": _status(self.classifier_webhook_token),
            "max_articles_per_source": self.max_articles_per_source,
            "max_articles_to_gemini": self.max_articles_to_gemini,
            "request_timeout_seconds": self.request_timeout_seconds,
            "spam_score_threshold": self.spam_score_threshold,
            "min_relevance_score": self.min_relevance_score,
            "max_retries": self.max_retries,
        }


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def load_settings(env_file: Path | None = None) -> Settings:
    """Load runtime Settings from .env and OS environment variables."""
    target_env = env_file or (BASE_DIR / ".env")
    if target_env.exists():
        load_dotenv(target_env, override=False)

    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        x_bearer_token=os.getenv("X_BEARER_TOKEN", "").strip(),
        cryptoquant_api_key=os.getenv("CRYPTOQUANT_API_KEY", "").strip(),
        app_host=os.getenv("APP_HOST", "127.0.0.1").strip() or "127.0.0.1",
        app_port=_env_int("APP_PORT", 8000),
        database_url=os.getenv("DATABASE_URL", "sqlite:///./data/crypto_intel.db").strip()
        or "sqlite:///./data/crypto_intel.db",
        nlp_engine=(os.getenv("NLP_ENGINE", "lightweight").strip().lower() or "lightweight"),
        nlp_model=os.getenv("NLP_MODEL", "").strip(),
        classifier_webhook_url=os.getenv("CLASSIFIER_WEBHOOK_URL", "").strip(),
        classifier_webhook_token=os.getenv("CLASSIFIER_WEBHOOK_TOKEN", "").strip(),
        max_articles_per_source=_env_int("MAX_ARTICLES_PER_SOURCE", 50),
        max_articles_to_gemini=_env_int("MAX_ARTICLES_TO_GEMINI", 30),
        request_timeout_seconds=_env_int("REQUEST_TIMEOUT_SECONDS", 20),
        spam_score_threshold=_env_float("SPAM_SCORE_THRESHOLD", 0.70),
        min_relevance_score=_env_float("MIN_RELEVANCE_SCORE", 0.10),
        max_retries=_env_int("MAX_RETRIES", 2),
        sources_config_path=DEFAULT_SOURCES_PATH,
        reports_dir=DEFAULT_REPORTS_DIR,
    )


def load_sources_config(path: Path | None = None, settings: Settings | None = None) -> list[SourceConfig]:
    """Load source definitions from YAML, merging defaults safely."""
    cfg_path = path or (settings.sources_config_path if settings else DEFAULT_SOURCES_PATH)
    if not cfg_path.exists():
        return []

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    defaults: dict[str, Any] = raw.get("defaults", {}) or {}
    raw_sources: list[dict[str, Any]] = raw.get("sources", []) or []

    results: list[SourceConfig] = []
    for item in raw_sources:
        merged = {**defaults, **item}
        if settings:
            merged["max_articles"] = min(
                int(merged.get("max_articles", settings.max_articles_per_source)),
                settings.max_articles_per_source,
            )
            merged.setdefault("timeout_seconds", settings.request_timeout_seconds)
            merged.setdefault("max_retries", settings.max_retries)
        results.append(SourceConfig(**merged))
    return results


def sanitize_secret(text: str, settings: Settings | None = None) -> str:
    """Scrub any configured secret values from error or log strings."""
    cleaned = text
    secrets = []
    if settings:
        secrets.extend(
            [
                settings.gemini_api_key,
                settings.x_bearer_token,
                settings.cryptoquant_api_key,
                settings.classifier_webhook_token,
            ]
        )
    for env_key in ("GEMINI_API_KEY", "X_BEARER_TOKEN", "CRYPTOQUANT_API_KEY", "CLASSIFIER_WEBHOOK_TOKEN"):
        val = os.getenv(env_key, "").strip()
        if val:
            secrets.append(val)

    for sec in secrets:
        if sec and len(sec) >= 6:
            cleaned = cleaned.replace(sec, "***REDACTED***")
    return cleaned


def configure_logging(level: int = logging.INFO) -> None:
    """Configure clean structured console logging."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
