"""Domain dataclasses and status constants for database records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class ArticleStatus:
    """Explicit lifecycle states for collected articles."""

    DISCOVERED = "discovered"
    CHECKED = "checked"
    CLASSIFIED = "classified"
    FILTERED_OUT = "filtered_out"
    ANALYZED = "analyzed"
    FAILED = "failed"

    TERMINAL_SKIP_STATES = frozenset({CHECKED, CLASSIFIED, FILTERED_OUT, ANALYZED})


class ScanRunStatus:
    """Lifecycle states for manual scan runs."""

    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL_ERROR = "partial_error"
    NO_NEW_ARTICLES = "no_new_articles"
    DRY_RUN_DONE = "dry_run_done"
    FAILED = "failed"


@dataclass(slots=True)
class RawArticle:
    """Raw item returned by any ingestion connector."""

    source_id: str
    source_name: str
    source_type: str
    title: str
    url: str | None = None
    external_id: str | None = None
    summary: str = ""
    content: str = ""
    author: str | None = None
    published_at: str | None = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ArticleRecord:
    """Persisted article row in SQLite."""

    id: int
    source_id: str
    source_name: str
    source_type: str
    external_id: str | None
    dedup_key: str
    url_fingerprint: str | None
    title_fingerprint: str
    content_fingerprint: str | None
    original_url: str | None
    normalized_url: str | None
    title: str
    normalized_title: str
    summary: str
    content: str
    author: str | None
    language: str
    published_at: str | None
    fetched_at: str
    checked_at: str
    first_run_id: str
    last_run_id: str
    status: str
    filter_reason: str | None
    retry_count: int
    last_error: str | None
    manual_reanalyze: bool
    raw_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ClassificationRecord:
    """Persisted NLP classification for an article."""

    article_id: int
    run_id: str
    engine: str
    model_name: str
    category: str
    secondary_categories: list[str]
    sentiment_label: str
    sentiment_score: float
    confidence: float
    relevance_score: float
    spam_score: float
    assets_mentioned: list[str]
    created_at: str


@dataclass(slots=True)
class ScanRunRecord:
    """Persisted summary of a manual scan run."""

    id: str
    trigger_source: str
    mode: str
    status: str
    started_at: str
    finished_at: str | None
    sources_attempted: int
    sources_succeeded: int
    sources_failed: int
    articles_fetched: int
    articles_new: int
    articles_duplicate: int
    articles_filtered: int
    articles_analyzed: int
    articles_failed: int
    gemini_model: str
    nlp_engine: str
    error_summary: str | None
    source_results: list[dict[str, Any]] = field(default_factory=list)
    progress_steps: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class ReportRecord:
    """Persisted structured report for a scan run."""

    id: int
    run_id: str
    created_at: str
    model_used: str
    mode: str
    article_count: int
    executive_summary: str
    report_data: dict[str, Any]
    markdown_path: str | None
