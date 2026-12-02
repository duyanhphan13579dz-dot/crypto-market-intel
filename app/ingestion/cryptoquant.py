"""Official CryptoQuant API connector (requires CRYPTOQUANT_API_KEY)."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from app.config import Settings, SourceConfig, sanitize_secret
from app.database.models import RawArticle
from app.ingestion.base import BaseConnector, ConnectorResult, http_get_with_retry
from app.processing.normalize import normalize_published_at


class CryptoQuantConnector(BaseConnector):
    """Fetches structured on-chain metrics from official CryptoQuant API."""

    connector_type = "cryptoquant_api"

    def __init__(self, http_client: httpx.Client | None = None) -> None:
        self._http_client = http_client

    def _get_key(self, source: SourceConfig, settings: Settings) -> str:
        if source.api_key_env:
            val = os.getenv(source.api_key_env, "").strip()
            if val:
                return val
        return settings.cryptoquant_api_key.strip()

    def fetch(self, source: SourceConfig, settings: Settings) -> ConnectorResult:
        started = time.perf_counter()
        api_key = self._get_key(source, settings)
        if not api_key:
            return ConnectorResult(
                source_id=source.id,
                source_name=source.name,
                connector=self.connector_type,
                status="missing_credentials",
                message=f"Missing {source.api_key_env or 'CRYPTOQUANT_API_KEY'} in .env; skipping CryptoQuant.",
            )

        if not source.url:
            return ConnectorResult(
                source_id=source.id,
                source_name=source.name,
                connector=self.connector_type,
                status="error",
                error="Missing CryptoQuant endpoint URL in config/sources.yaml",
            )

        opts = source.options or {}
        params: dict[str, Any] = {
            "window": opts.get("window", "day"),
            "limit": min(int(opts.get("limit", 5)), source.max_articles),
        }
        if opts.get("exchange"):
            params["exchange"] = opts["exchange"]

        try:
            resp = http_get_with_retry(
                source.url,
                headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
                params=params,
                timeout_seconds=source.timeout_seconds,
                max_retries=source.max_retries,
                retry_backoff_seconds=source.retry_backoff_seconds,
                client=self._http_client,
                settings=settings,
            )
            payload = resp.json()
            rows = payload.get("result", {}).get("data", [])
            articles: list[RawArticle] = []
            for row in rows[: source.max_articles]:
                if not isinstance(row, dict):
                    continue
                date_str = str(row.get("date") or row.get("datetime") or "").strip()
                metric_parts = [f"{k}={v}" for k, v in row.items() if k not in ("date", "datetime")]
                if not date_str or not metric_parts:
                    continue
                summary = f"{source.name} on-chain datapoint ({date_str}): " + ", ".join(metric_parts)
                articles.append(
                    RawArticle(
                        source_id=source.id,
                        source_name=source.name,
                        source_type=self.connector_type,
                        title=f"{source.name} ({date_str})",
                        url=f"{source.url}#date={date_str}",
                        external_id=f"{source.id}:{date_str}",
                        summary=summary,
                        content=summary,
                        published_at=normalize_published_at(date_str),
                        raw_metadata={"group": source.group, "datapoint": row},
                    )
                )
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return ConnectorResult(
                source_id=source.id,
                source_name=source.name,
                connector=self.connector_type,
                status="ok",
                articles=articles,
                message=f"Fetched {len(articles)} on-chain datapoints",
                duration_ms=elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return ConnectorResult(
                source_id=source.id,
                source_name=source.name,
                connector=self.connector_type,
                status="error",
                error=sanitize_secret(str(exc), settings),
                duration_ms=elapsed_ms,
            )
