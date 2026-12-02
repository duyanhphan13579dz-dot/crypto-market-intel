"""SQLite connection management and idempotent schema initialization."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS scan_runs (
    id TEXT PRIMARY KEY,
    trigger_source TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'live',
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT NULL,
    sources_attempted INTEGER NOT NULL DEFAULT 0,
    sources_succeeded INTEGER NOT NULL DEFAULT 0,
    sources_failed INTEGER NOT NULL DEFAULT 0,
    articles_fetched INTEGER NOT NULL DEFAULT 0,
    articles_new INTEGER NOT NULL DEFAULT 0,
    articles_duplicate INTEGER NOT NULL DEFAULT 0,
    articles_filtered INTEGER NOT NULL DEFAULT 0,
    articles_analyzed INTEGER NOT NULL DEFAULT 0,
    articles_failed INTEGER NOT NULL DEFAULT 0,
    gemini_model TEXT NOT NULL DEFAULT '',
    nlp_engine TEXT NOT NULL DEFAULT '',
    error_summary TEXT NULL,
    source_results_json TEXT NOT NULL DEFAULT '[]',
    progress_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS articles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL,
    source_name TEXT NOT NULL,
    source_type TEXT NOT NULL,
    external_id TEXT NULL,
    dedup_key TEXT NOT NULL UNIQUE,
    url_fingerprint TEXT NULL,
    title_fingerprint TEXT NOT NULL,
    content_fingerprint TEXT NULL,
    original_url TEXT NULL,
    normalized_url TEXT NULL,
    title TEXT NOT NULL,
    normalized_title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL DEFAULT '',
    author TEXT NULL,
    language TEXT NOT NULL DEFAULT 'unknown',
    published_at TEXT NULL,
    fetched_at TEXT NOT NULL,
    checked_at TEXT NOT NULL,
    first_run_id TEXT NOT NULL,
    last_run_id TEXT NOT NULL,
    status TEXT NOT NULL,
    filter_reason TEXT NULL,
    retry_count INTEGER NOT NULL DEFAULT 0,
    last_error TEXT NULL,
    manual_reanalyze INTEGER NOT NULL DEFAULT 0,
    raw_metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_articles_url_fp ON articles(url_fingerprint);
CREATE INDEX IF NOT EXISTS idx_articles_title_fp ON articles(title_fingerprint);
CREATE INDEX IF NOT EXISTS idx_articles_content_fp ON articles(content_fingerprint);
CREATE INDEX IF NOT EXISTS idx_articles_status ON articles(status);
CREATE INDEX IF NOT EXISTS idx_articles_first_run ON articles(first_run_id);
CREATE INDEX IF NOT EXISTS idx_articles_source ON articles(source_id);

CREATE TABLE IF NOT EXISTS classifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id INTEGER NOT NULL UNIQUE REFERENCES articles(id) ON DELETE CASCADE,
    run_id TEXT NOT NULL,
    engine TEXT NOT NULL,
    model_name TEXT NOT NULL,
    category TEXT NOT NULL,
    secondary_categories_json TEXT NOT NULL DEFAULT '[]',
    sentiment_label TEXT NOT NULL,
    sentiment_score REAL NOT NULL,
    confidence REAL NOT NULL,
    relevance_score REAL NOT NULL,
    spam_score REAL NOT NULL,
    assets_mentioned_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_classifications_category ON classifications(category);

CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL UNIQUE REFERENCES scan_runs(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    model_used TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'live',
    article_count INTEGER NOT NULL DEFAULT 0,
    executive_summary TEXT NOT NULL DEFAULT '',
    report_json TEXT NOT NULL,
    markdown_path TEXT NULL
);

CREATE TABLE IF NOT EXISTS article_analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    report_id INTEGER NOT NULL REFERENCES reports(id) ON DELETE CASCADE,
    article_id INTEGER NOT NULL REFERENCES articles(id) ON DELETE CASCADE,
    tier INTEGER NOT NULL,
    info_nature TEXT NOT NULL,
    btc_direction TEXT NOT NULL,
    eth_direction TEXT NOT NULL,
    confidence TEXT NOT NULL,
    analysis_json TEXT NOT NULL,
    UNIQUE(report_id, article_id)
);

CREATE INDEX IF NOT EXISTS idx_article_analyses_tier ON article_analyses(tier);
CREATE INDEX IF NOT EXISTS idx_article_analyses_article ON article_analyses(article_id);
"""


class Database:
    """Thin SQLite wrapper supporting WAL mode and safe schema setup."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self._is_memory = str(db_path) == ":memory:"
        self._memory_conn: sqlite3.Connection | None = None
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def _create_connection(self) -> sqlite3.Connection:
        target = ":memory:" if self._is_memory else str(self.db_path)
        conn = sqlite3.connect(target, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        if not self._is_memory:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a managed SQLite connection with automatic commit/rollback."""
        if self._is_memory:
            if self._memory_conn is None:
                self._memory_conn = self._create_connection()
            conn = self._memory_conn
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            return

        conn = self._create_connection()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create tables and indexes idempotently."""
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        """Close persistent in-memory connection if open."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None
