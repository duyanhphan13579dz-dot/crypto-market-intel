"""RSS / Atom feed connector using httpx + feedparser."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import feedparser
import httpx

from app.config import Settings, SourceConfig, sanitize_secret
from app.database.models import RawArticle
from app.ingestion.base import BaseConnector, ConnectorResult, http_get_with_retry, is_within_lookback
from app.processing.normalize import clean_text, normalize_published_at


def _extract_entry_published(entry: Any) -> str | None:
    """Extract ISO UTC timestamp from a feedparser entry."""
    for field in ("published_parsed", "updated_parsed"):
        parsed_struct = entry.get(field)
        if parsed_struct:
            try:
                dt = datetime(*parsed_struct[:6], tzinfo=timezone.utc)
                return dt.replace(microsecond=0).isoformat()
            except (TypeError, ValueError):
                pass
    for field in ("published", "updated"):
        raw = entry.get(field)
        if raw:
            iso = normalize_published_at(str(raw))
            if iso:
                return iso
    return None


def parse_rss_content(content: bytes | str, source: SourceConfig) -> list[RawArticle]:
    """Parse raw RSS/Atom XML into normalized RawArticle objects."""
    parsed = feedparser.parse(content)
    if getattr(parsed, "bozo", False) and not parsed.entries:
        bozo_exc = getattr(parsed, "bozo_exception", "Invalid RSS/Atom XML")
        raise ValueError(f"Failed to parse feed XML: {bozo_exc}")

    articles: list[RawArticle] = []
    for entry in parsed.entries:
        title = clean_text(entry.get("title", ""))
        if not title:
            continue

        published_iso = _extract_entry_published(entry)
        if not is_within_lookback(published_iso, source.lookback_hours):
            continue

        link = (entry.get("link") or "").strip() or None
        external_id = (entry.get("id") or entry.get("guid") or "").strip() or None
        summary = clean_text(entry.get("summary") or entry.get("description") or "")

        content_blocks = entry.get("content") or []
        full_content = ""
        if isinstance(content_blocks, list) and content_blocks:
            first_block = content_blocks[0]
            if isinstance(first_block, dict):
                full_content = clean_text(first_block.get("value", ""))
        if not full_content:
            full_content = summary

        author = clean_text(entry.get("author", "")) or None
        tags = [t.get("term", "") for t in (entry.get("tags") or []) if isinstance(t, dict) and t.get("term")]

        articles.append(
            RawArticle(
                source_id=source.id,
                source_name=source.name,
                source_type=source.connector,
                title=title,
                url=link,
                external_id=external_id,
                summary=summary[:1200],
                content=full_content[:4000],
                author=author,
                published_at=published_iso,
                raw_metadata={
                    "group": source.group,
                    "tags": tags[:10],
                    "priority_assets": source.priority_assets,
                },
            )
        )
        if len(articles) >= source.max_articles:
            break

    return articles


class RssConnector(BaseConnector):
    """Official RSS/Atom feed connector."""

    connector_type = "rss"

    def __init__(self, http_client: httpx.Client | None = None) -> None:
        self._http_client = http_client

    def fetch(self, source: SourceConfig, settings: Settings) -> ConnectorResult:
        started = time.perf_counter()
        if not source.url:
            return ConnectorResult(
                source_id=source.id,
                source_name=source.name,
                connector=self.connector_type,
                status="error",
                error="Missing RSS feed URL in config/sources.yaml",
            )

        try:
            resp = http_get_with_retry(
                source.url,
                headers={"Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml;q=0.9"},
                timeout_seconds=source.timeout_seconds,
                max_retries=source.max_retries,
                retry_backoff_seconds=source.retry_backoff_seconds,
                client=self._http_client,
                settings=settings,
            )
            articles = parse_rss_content(resp.content, source)
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return ConnectorResult(
                source_id=source.id,
                source_name=source.name,
                connector=self.connector_type,
                status="ok",
                articles=articles,
                message=f"Fetched {len(articles)} items within {source.lookback_hours}h window",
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
