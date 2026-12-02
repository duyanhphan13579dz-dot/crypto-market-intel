"""Base connector interface, result models, and HTTP retry/rate-limit utilities."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from app.config import Settings, SourceConfig, sanitize_secret
from app.database.models import RawArticle

logger = logging.getLogger(__name__)

USER_AGENT = "LocalCryptoMarketIntel/1.0 (+https://localhost; polite-manual-fetch)"


@dataclass(slots=True)
class ConnectorResult:
    """Outcome returned by a single source connector execution."""

    source_id: str
    source_name: str
    connector: str
    status: str  # ok | error | disabled | missing_credentials | unsupported
    articles: list[RawArticle] = field(default_factory=list)
    error: str | None = None
    message: str = ""
    duration_ms: int = 0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_name": self.source_name,
            "connector": self.connector,
            "status": self.status,
            "fetched_count": len(self.articles),
            "error": self.error,
            "message": self.message,
            "duration_ms": self.duration_ms,
        }


class BaseConnector(ABC):
    """Abstract interface implemented by every data source connector."""

    connector_type: str = "base"

    @abstractmethod
    def fetch(self, source: SourceConfig, settings: Settings) -> ConnectorResult:
        """Fetch recent items from the configured source."""


def is_within_lookback(published_iso: str | None, lookback_hours: int) -> bool:
    """Return True if timestamp is missing (keep safely) or within lookback window."""
    if not published_iso:
        return True
    try:
        dt = datetime.fromisoformat(published_iso.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
        return dt >= cutoff
    except ValueError:
        return True


def http_get_with_retry(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    timeout_seconds: int = 20,
    max_retries: int = 2,
    retry_backoff_seconds: float = 1.5,
    client: httpx.Client | None = None,
    settings: Settings | None = None,
) -> httpx.Response:
    """Perform a polite GET request with bounded exponential backoff on transient errors."""
    req_headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if headers:
        req_headers.update(headers)

    owns_client = client is None
    http_client = client or httpx.Client(
        timeout=httpx.Timeout(timeout_seconds),
        follow_redirects=True,
    )

    last_exc: Exception | None = None
    try:
        for attempt in range(max_retries + 1):
            try:
                resp = http_client.get(url, headers=req_headers, params=params)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    retry_after = resp.headers.get("Retry-After")
                    delay = retry_backoff_seconds * (2**attempt)
                    if retry_after and retry_after.isdigit():
                        delay = min(float(retry_after), 15.0)
                    logger.warning(
                        "Transient HTTP %s from %s (attempt %d/%d); backing off %.1fs",
                        resp.status_code,
                        url,
                        attempt + 1,
                        max_retries + 1,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                resp.raise_for_status()
                return resp
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                status_code = getattr(getattr(exc, "response", None), "status_code", None)
                # Do not retry client errors (400/401/403/404)
                if status_code is not None and status_code in (400, 401, 403, 404):
                    raise RuntimeError(sanitize_secret(f"HTTP {status_code} error: {exc}", settings)) from exc
                if attempt < max_retries:
                    delay = retry_backoff_seconds * (2**attempt)
                    time.sleep(delay)
                    continue
                raise RuntimeError(sanitize_secret(str(exc), settings)) from exc
        raise RuntimeError(sanitize_secret(str(last_exc or "Request failed"), settings))
    finally:
        if owns_client:
            http_client.close()
