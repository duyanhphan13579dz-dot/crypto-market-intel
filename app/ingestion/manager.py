"""Connector registry and isolated multi-source ingestion manager."""

from __future__ import annotations

import logging
import time
from typing import Callable

from app.config import Settings, SourceConfig, sanitize_secret
from app.database.models import RawArticle
from app.ingestion.base import BaseConnector, ConnectorResult
from app.ingestion.cryptoquant import CryptoQuantConnector
from app.ingestion.rss import RssConnector
from app.ingestion.x_api import XApiConnector

logger = logging.getLogger(__name__)


class UnsupportedConnector(BaseConnector):
    """Explicit placeholder for sources without an authorized RSS/API integration."""

    connector_type = "unsupported"

    def fetch(self, source: SourceConfig, settings: Settings) -> ConnectorResult:
        return ConnectorResult(
            source_id=source.id,
            source_name=source.name,
            connector=source.connector,
            status="unsupported",
            message=source.notes
            or "Connector not supported without an official RSS feed or authenticated API.",
        )


class IngestionManager:
    """Runs all enabled sources sequentially with strict failure isolation."""

    def __init__(self, connectors: dict[str, BaseConnector] | None = None) -> None:
        self.connectors: dict[str, BaseConnector] = connectors or {
            "rss": RssConnector(),
            "x_api": XApiConnector(),
            "cryptoquant_api": CryptoQuantConnector(),
            "unsupported": UnsupportedConnector(),
        }

    def fetch_all(
        self,
        sources: list[SourceConfig],
        settings: Settings,
        *,
        source_filter: set[str] | None = None,
        progress_cb: Callable[[str, str, str], None] | None = None,
    ) -> tuple[list[RawArticle], list[ConnectorResult]]:
        """Fetch from all enabled configured sources; errors in one source never abort others."""
        all_articles: list[RawArticle] = []
        results: list[ConnectorResult] = []

        for idx, source in enumerate(sources):
            if source_filter and source.id not in source_filter:
                continue

            if not source.enabled:
                results.append(
                    ConnectorResult(
                        source_id=source.id,
                        source_name=source.name,
                        connector=source.connector,
                        status="disabled",
                        message="Disabled in config/sources.yaml",
                    )
                )
                continue

            connector = self.connectors.get(source.connector)
            if connector is None:
                res = ConnectorResult(
                    source_id=source.id,
                    source_name=source.name,
                    connector=source.connector,
                    status="unsupported",
                    message=f"Unknown connector type '{source.connector}' (not implemented).",
                )
                results.append(res)
                if progress_cb:
                    progress_cb("ingest", f"{source.name}: unsupported connector '{source.connector}'", "warning")
                continue

            if progress_cb:
                progress_cb("ingest", f"Đang thu thập từ {source.name} ({source.connector})...", "info")

            try:
                res = connector.fetch(source, settings)
            except Exception as exc:  # Defensive isolation guarantee
                logger.exception("Unhandled error in connector %s for source %s", source.connector, source.id)
                res = ConnectorResult(
                    source_id=source.id,
                    source_name=source.name,
                    connector=source.connector,
                    status="error",
                    error=sanitize_secret(str(exc), settings),
                )

            results.append(res)
            if res.status == "ok":
                all_articles.extend(res.articles)
                if progress_cb:
                    progress_cb(
                        "ingest",
                        f"{source.name}: thu thập {len(res.articles)} bài ({res.duration_ms}ms)",
                        "info",
                    )
            else:
                level = "error" if res.status == "error" else "warning"
                detail = res.error or res.message or res.status
                if progress_cb:
                    progress_cb("ingest", f"{source.name}: [{res.status}] {detail}", level)

            if idx + 1 < len(sources) and source.min_interval_seconds > 0:
                time.sleep(min(source.min_interval_seconds, 1.0))

        return all_articles, results
