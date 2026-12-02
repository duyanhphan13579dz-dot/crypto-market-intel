"""Repository methods for persisting and querying intelligence data."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from app.database.db import Database
from app.database.models import (
    ArticleRecord,
    ArticleStatus,
    ClassificationRecord,
    ReportRecord,
    ScanRunRecord,
)


def utc_now_iso() -> str:
    """Return current UTC time in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _row_to_article(row: Any) -> ArticleRecord:
    return ArticleRecord(
        id=row["id"],
        source_id=row["source_id"],
        source_name=row["source_name"],
        source_type=row["source_type"],
        external_id=row["external_id"],
        dedup_key=row["dedup_key"],
        url_fingerprint=row["url_fingerprint"],
        title_fingerprint=row["title_fingerprint"],
        content_fingerprint=row["content_fingerprint"],
        original_url=row["original_url"],
        normalized_url=row["normalized_url"],
        title=row["title"],
        normalized_title=row["normalized_title"],
        summary=row["summary"],
        content=row["content"],
        author=row["author"],
        language=row["language"],
        published_at=row["published_at"],
        fetched_at=row["fetched_at"],
        checked_at=row["checked_at"],
        first_run_id=row["first_run_id"],
        last_run_id=row["last_run_id"],
        status=row["status"],
        filter_reason=row["filter_reason"],
        retry_count=row["retry_count"],
        last_error=row["last_error"],
        manual_reanalyze=bool(row["manual_reanalyze"]),
        raw_metadata=json.loads(row["raw_metadata_json"] or "{}"),
    )


def _row_to_scan_run(row: Any) -> ScanRunRecord:
    return ScanRunRecord(
        id=row["id"],
        trigger_source=row["trigger_source"],
        mode=row["mode"],
        status=row["status"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        sources_attempted=row["sources_attempted"],
        sources_succeeded=row["sources_succeeded"],
        sources_failed=row["sources_failed"],
        articles_fetched=row["articles_fetched"],
        articles_new=row["articles_new"],
        articles_duplicate=row["articles_duplicate"],
        articles_filtered=row["articles_filtered"],
        articles_analyzed=row["articles_analyzed"],
        articles_failed=row["articles_failed"],
        gemini_model=row["gemini_model"],
        nlp_engine=row["nlp_engine"],
        error_summary=row["error_summary"],
        source_results=json.loads(row["source_results_json"] or "[]"),
        progress_steps=json.loads(row["progress_json"] or "[]"),
    )


def _row_to_classification(row: Any) -> ClassificationRecord:
    return ClassificationRecord(
        article_id=row["article_id"],
        run_id=row["run_id"],
        engine=row["engine"],
        model_name=row["model_name"],
        category=row["category"],
        secondary_categories=json.loads(row["secondary_categories_json"] or "[]"),
        sentiment_label=row["sentiment_label"],
        sentiment_score=float(row["sentiment_score"]),
        confidence=float(row["confidence"]),
        relevance_score=float(row["relevance_score"]),
        spam_score=float(row["spam_score"]),
        assets_mentioned=json.loads(row["assets_mentioned_json"] or "[]"),
        created_at=row["created_at"],
    )


def _row_to_report(row: Any) -> ReportRecord:
    return ReportRecord(
        id=row["id"],
        run_id=row["run_id"],
        created_at=row["created_at"],
        model_used=row["model_used"],
        mode=row["mode"],
        article_count=row["article_count"],
        executive_summary=row["executive_summary"],
        report_data=json.loads(row["report_json"]),
        markdown_path=row["markdown_path"],
    )


class Repository:
    """Data access layer for Local Crypto Market Intelligence."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Scan Runs
    # ------------------------------------------------------------------
    def create_scan_run(
        self,
        run_id: str,
        trigger_source: str,
        mode: str,
        gemini_model: str,
        nlp_engine: str,
    ) -> ScanRunRecord:
        now = utc_now_iso()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO scan_runs (
                    id, trigger_source, mode, status, started_at,
                    gemini_model, nlp_engine, source_results_json, progress_json
                ) VALUES (?, ?, ?, 'running', ?, ?, ?, '[]', '[]')
                """,
                (run_id, trigger_source, mode, now, gemini_model, nlp_engine),
            )
            row = conn.execute("SELECT * FROM scan_runs WHERE id = ?", (run_id,)).fetchone()
        return _row_to_scan_run(row)

    def append_scan_progress(
        self,
        run_id: str,
        step: str,
        detail: str,
        level: str = "info",
    ) -> None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT progress_json FROM scan_runs WHERE id = ?", (run_id,)).fetchone()
            if not row:
                return
            steps = json.loads(row["progress_json"] or "[]")
            steps.append(
                {
                    "timestamp": utc_now_iso(),
                    "step": step,
                    "detail": detail,
                    "level": level,
                }
            )
            conn.execute(
                "UPDATE scan_runs SET progress_json = ? WHERE id = ?",
                (json.dumps(steps, ensure_ascii=False), run_id),
            )

    def update_scan_run(self, run_id: str, **fields: Any) -> ScanRunRecord | None:
        allowed = {
            "status",
            "finished_at",
            "sources_attempted",
            "sources_succeeded",
            "sources_failed",
            "articles_fetched",
            "articles_new",
            "articles_duplicate",
            "articles_filtered",
            "articles_analyzed",
            "articles_failed",
            "error_summary",
            "source_results",
        }
        assignments: list[str] = []
        values: list[Any] = []
        for key, value in fields.items():
            if key not in allowed:
                continue
            if key == "source_results":
                assignments.append("source_results_json = ?")
                values.append(json.dumps(value, ensure_ascii=False))
            else:
                assignments.append(f"{key} = ?")
                values.append(value)

        if not assignments:
            return self.get_scan_run(run_id)

        values.append(run_id)
        with self.db.connect() as conn:
            conn.execute(
                f"UPDATE scan_runs SET {', '.join(assignments)} WHERE id = ?",
                values,
            )
            row = conn.execute("SELECT * FROM scan_runs WHERE id = ?", (run_id,)).fetchone()
        return _row_to_scan_run(row) if row else None

    def get_scan_run(self, run_id: str) -> ScanRunRecord | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM scan_runs WHERE id = ?", (run_id,)).fetchone()
        return _row_to_scan_run(row) if row else None

    def list_scan_runs(self, limit: int = 50) -> list[ScanRunRecord]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scan_runs ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_row_to_scan_run(r) for r in rows]

    # ------------------------------------------------------------------
    # Articles & Multi-layer Deduplication Lookups
    # ------------------------------------------------------------------
    def find_existing_duplicate(
        self,
        dedup_key: str,
        url_fingerprint: str | None,
        title_fingerprint: str,
        content_fingerprint: str | None,
    ) -> tuple[ArticleRecord | None, str | None]:
        """Check multi-layer fingerprints in priority order."""
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM articles WHERE dedup_key = ? LIMIT 1",
                (dedup_key,),
            ).fetchone()
            if row:
                return _row_to_article(row), "dedup_key"

            if url_fingerprint:
                row = conn.execute(
                    "SELECT * FROM articles WHERE url_fingerprint = ? LIMIT 1",
                    (url_fingerprint,),
                ).fetchone()
                if row:
                    return _row_to_article(row), "url_fingerprint"

            if title_fingerprint:
                row = conn.execute(
                    "SELECT * FROM articles WHERE title_fingerprint = ? LIMIT 1",
                    (title_fingerprint,),
                ).fetchone()
                if row:
                    return _row_to_article(row), "title_fingerprint"

            if content_fingerprint:
                row = conn.execute(
                    "SELECT * FROM articles WHERE content_fingerprint = ? LIMIT 1",
                    (content_fingerprint,),
                ).fetchone()
                if row:
                    return _row_to_article(row), "content_fingerprint"

        return None, None

    def touch_article_checked(self, article_id: int, run_id: str) -> None:
        """Record that an existing article was seen and verified during a subsequent scan."""
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE articles SET checked_at = ?, last_run_id = ? WHERE id = ?",
                (utc_now_iso(), run_id, article_id),
            )

    def insert_article(
        self,
        *,
        source_id: str,
        source_name: str,
        source_type: str,
        external_id: str | None,
        dedup_key: str,
        url_fingerprint: str | None,
        title_fingerprint: str,
        content_fingerprint: str | None,
        original_url: str | None,
        normalized_url: str | None,
        title: str,
        normalized_title: str,
        summary: str,
        content: str,
        author: str | None,
        language: str,
        published_at: str | None,
        run_id: str,
        status: str = ArticleStatus.DISCOVERED,
        raw_metadata: dict[str, Any] | None = None,
    ) -> ArticleRecord:
        now = utc_now_iso()
        with self.db.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO articles (
                    source_id, source_name, source_type, external_id,
                    dedup_key, url_fingerprint, title_fingerprint, content_fingerprint,
                    original_url, normalized_url, title, normalized_title,
                    summary, content, author, language, published_at,
                    fetched_at, checked_at, first_run_id, last_run_id,
                    status, raw_metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_id,
                    source_name,
                    source_type,
                    external_id,
                    dedup_key,
                    url_fingerprint,
                    title_fingerprint,
                    content_fingerprint,
                    original_url,
                    normalized_url,
                    title,
                    normalized_title,
                    summary,
                    content,
                    author,
                    language,
                    published_at,
                    now,
                    now,
                    run_id,
                    run_id,
                    status,
                    json.dumps(raw_metadata or {}, ensure_ascii=False),
                ),
            )
            article_id = cursor.lastrowid
            row = conn.execute("SELECT * FROM articles WHERE id = ?", (article_id,)).fetchone()
        return _row_to_article(row)

    def update_article_status(
        self,
        article_id: int,
        status: str,
        *,
        run_id: str | None = None,
        filter_reason: str | None = None,
        last_error: str | None = None,
        increment_retry: bool = False,
        clear_manual_reanalyze: bool = False,
    ) -> None:
        assignments = ["status = ?", "checked_at = ?"]
        values: list[Any] = [status, utc_now_iso()]

        if run_id is not None:
            assignments.append("last_run_id = ?")
            values.append(run_id)
        if filter_reason is not None:
            assignments.append("filter_reason = ?")
            values.append(filter_reason)
        if last_error is not None:
            assignments.append("last_error = ?")
            values.append(last_error)
        elif status == ArticleStatus.ANALYZED:
            assignments.append("last_error = NULL")
        if increment_retry:
            assignments.append("retry_count = retry_count + 1")
        if clear_manual_reanalyze:
            assignments.append("manual_reanalyze = 0")

        values.append(article_id)
        with self.db.connect() as conn:
            conn.execute(
                f"UPDATE articles SET {', '.join(assignments)} WHERE id = ?",
                values,
            )

    def mark_manual_reanalyze(self, article_id: int, flag: bool = True) -> bool:
        """Allow manual user override to re-include an article in the next scan."""
        with self.db.connect() as conn:
            cur = conn.execute(
                "UPDATE articles SET manual_reanalyze = ? WHERE id = ?",
                (1 if flag else 0, article_id),
            )
            return cur.rowcount > 0

    def list_reanalyze_or_retry_articles(
        self,
        *,
        include_failed: bool = False,
        max_retries: int = 2,
    ) -> list[ArticleRecord]:
        """Return articles explicitly marked for manual re-analysis or eligible failed retries."""
        clauses = ["manual_reanalyze = 1"]
        params: list[Any] = []
        if include_failed:
            clauses.append("(status = ? AND retry_count <= ?)")
            params.extend([ArticleStatus.FAILED, max_retries])
        sql = f"SELECT * FROM articles WHERE {' OR '.join(clauses)} ORDER BY fetched_at DESC"
        with self.db.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_article(r) for r in rows]

    def get_article(self, article_id: int) -> ArticleRecord | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM articles WHERE id = ?", (article_id,)).fetchone()
        return _row_to_article(row) if row else None

    def get_articles_by_ids(self, article_ids: list[int]) -> dict[int, ArticleRecord]:
        if not article_ids:
            return {}
        placeholders = ",".join("?" for _ in article_ids)
        with self.db.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM articles WHERE id IN ({placeholders})",
                article_ids,
            ).fetchall()
        return {r["id"]: _row_to_article(r) for r in rows}

    def list_articles(
        self,
        *,
        run_id: str | None = None,
        source_id: str | None = None,
        status: str | None = None,
        category: str | None = None,
        asset: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List articles joined with their NLP classification and latest Gemini analysis."""
        sql = """
            SELECT
                a.*,
                c.engine AS nlp_engine,
                c.model_name AS nlp_model,
                c.category AS nlp_category,
                c.sentiment_label AS nlp_sentiment_label,
                c.sentiment_score AS nlp_sentiment_score,
                c.confidence AS nlp_confidence,
                c.relevance_score AS nlp_relevance_score,
                c.spam_score AS nlp_spam_score,
                c.assets_mentioned_json AS nlp_assets_json,
                aa.tier AS analysis_tier,
                aa.info_nature AS analysis_info_nature,
                aa.btc_direction AS analysis_btc_direction,
                aa.eth_direction AS analysis_eth_direction,
                aa.confidence AS analysis_confidence,
                r.run_id AS analysis_run_id
            FROM articles a
            LEFT JOIN classifications c ON c.article_id = a.id
            LEFT JOIN article_analyses aa ON aa.id = (
                SELECT MAX(aa2.id) FROM article_analyses aa2 WHERE aa2.article_id = a.id
            )
            LEFT JOIN reports r ON r.id = aa.report_id
            WHERE 1=1
        """
        params: list[Any] = []
        if run_id:
            sql += " AND (a.first_run_id = ? OR a.last_run_id = ?)"
            params.extend([run_id, run_id])
        if source_id:
            sql += " AND a.source_id = ?"
            params.append(source_id)
        if status:
            sql += " AND a.status = ?"
            params.append(status)
        if category:
            sql += " AND c.category = ?"
            params.append(category)
        if asset:
            sql += " AND c.assets_mentioned_json LIKE ?"
            params.append(f'%"{asset.upper()}"%')

        sql += " ORDER BY a.fetched_at DESC, a.id DESC LIMIT ?"
        params.append(limit)

        with self.db.connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["nlp_assets"] = json.loads(item.pop("nlp_assets_json", None) or "[]")
            item["manual_reanalyze"] = bool(item.get("manual_reanalyze"))
            results.append(item)
        return results

    # ------------------------------------------------------------------
    # Classifications
    # ------------------------------------------------------------------
    def upsert_classification(self, record: ClassificationRecord) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO classifications (
                    article_id, run_id, engine, model_name, category,
                    secondary_categories_json, sentiment_label, sentiment_score,
                    confidence, relevance_score, spam_score, assets_mentioned_json,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(article_id) DO UPDATE SET
                    run_id = excluded.run_id,
                    engine = excluded.engine,
                    model_name = excluded.model_name,
                    category = excluded.category,
                    secondary_categories_json = excluded.secondary_categories_json,
                    sentiment_label = excluded.sentiment_label,
                    sentiment_score = excluded.sentiment_score,
                    confidence = excluded.confidence,
                    relevance_score = excluded.relevance_score,
                    spam_score = excluded.spam_score,
                    assets_mentioned_json = excluded.assets_mentioned_json,
                    created_at = excluded.created_at
                """,
                (
                    record.article_id,
                    record.run_id,
                    record.engine,
                    record.model_name,
                    record.category,
                    json.dumps(record.secondary_categories, ensure_ascii=False),
                    record.sentiment_label,
                    record.sentiment_score,
                    record.confidence,
                    record.relevance_score,
                    record.spam_score,
                    json.dumps(record.assets_mentioned, ensure_ascii=False),
                    record.created_at,
                ),
            )

    def get_classification(self, article_id: int) -> ClassificationRecord | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM classifications WHERE article_id = ?",
                (article_id,),
            ).fetchone()
        return _row_to_classification(row) if row else None

    # ------------------------------------------------------------------
    # Reports & Article Analyses
    # ------------------------------------------------------------------
    def save_report(
        self,
        *,
        run_id: str,
        model_used: str,
        mode: str,
        article_count: int,
        report_data: dict[str, Any],
        markdown_path: str | None = None,
    ) -> ReportRecord:
        now = utc_now_iso()
        exec_summary = str(report_data.get("executive_summary", ""))
        with self.db.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO reports (
                    run_id, created_at, model_used, mode, article_count,
                    executive_summary, report_json, markdown_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    now,
                    model_used,
                    mode,
                    article_count,
                    exec_summary,
                    json.dumps(report_data, ensure_ascii=False),
                    markdown_path,
                ),
            )
            report_id = cursor.lastrowid

            # Index individual article analyses for fast filtering & article detail views
            for item in report_data.get("tier1_items", []) + report_data.get("tier2_items", []):
                art_id = item.get("article_id")
                if not isinstance(art_id, int):
                    continue
                btc_dir = item.get("btc_impact", {}).get("direction", "Neutral/Mixed")
                eth_dir = item.get("eth_impact", {}).get("direction", "Neutral/Mixed")
                conf = item.get("btc_impact", {}).get("confidence", "Low")
                conn.execute(
                    """
                    INSERT OR REPLACE INTO article_analyses (
                        report_id, article_id, tier, info_nature,
                        btc_direction, eth_direction, confidence, analysis_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        report_id,
                        art_id,
                        int(item.get("tier", 2)),
                        str(item.get("info_nature", "type_1_short_term_noise")),
                        str(btc_dir),
                        str(eth_dir),
                        str(conf),
                        json.dumps(item, ensure_ascii=False),
                    ),
                )

            for item in report_data.get("tier3_items", []):
                art_id = item.get("article_id")
                if not isinstance(art_id, int):
                    continue
                conn.execute(
                    """
                    INSERT OR REPLACE INTO article_analyses (
                        report_id, article_id, tier, info_nature,
                        btc_direction, eth_direction, confidence, analysis_json
                    ) VALUES (?, ?, 3, 'type_1_short_term_noise', 'Neutral/Mixed', 'Neutral/Mixed', 'Low', ?)
                    """,
                    (
                        report_id,
                        art_id,
                        json.dumps(item, ensure_ascii=False),
                    ),
                )

            row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        return _row_to_report(row)

    def get_report_by_run_id(self, run_id: str) -> ReportRecord | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM reports WHERE run_id = ?", (run_id,)).fetchone()
        return _row_to_report(row) if row else None

    def get_latest_report(self) -> ReportRecord | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM reports ORDER BY created_at DESC LIMIT 1").fetchone()
        return _row_to_report(row) if row else None

    def list_reports(self, limit: int = 30) -> list[ReportRecord]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM reports ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_row_to_report(r) for r in rows]

    def get_article_detail(self, article_id: int) -> dict[str, Any] | None:
        """Return full article + classification + latest Gemini analysis item."""
        article = self.get_article(article_id)
        if not article:
            return None
        classification = self.get_classification(article_id)
        with self.db.connect() as conn:
            aa_row = conn.execute(
                """
                SELECT aa.*, r.run_id, r.created_at AS report_created_at, r.model_used, r.mode
                FROM article_analyses aa
                JOIN reports r ON r.id = aa.report_id
                WHERE aa.article_id = ?
                ORDER BY aa.id DESC
                LIMIT 1
                """,
                (article_id,),
            ).fetchone()

        analysis = None
        if aa_row:
            analysis = {
                "run_id": aa_row["run_id"],
                "report_created_at": aa_row["report_created_at"],
                "model_used": aa_row["model_used"],
                "mode": aa_row["mode"],
                "tier": aa_row["tier"],
                "info_nature": aa_row["info_nature"],
                "btc_direction": aa_row["btc_direction"],
                "eth_direction": aa_row["eth_direction"],
                "confidence": aa_row["confidence"],
                "detail": json.loads(aa_row["analysis_json"]),
            }

        return {
            "article": article,
            "classification": classification,
            "analysis": analysis,
        }

    # ------------------------------------------------------------------
    # Dashboard Aggregations
    # ------------------------------------------------------------------
    def get_dashboard_stats(self) -> dict[str, Any]:
        with self.db.connect() as conn:
            total_articles = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
            status_rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM articles GROUP BY status"
            ).fetchall()
            status_counts = {r["status"]: r["cnt"] for r in status_rows}
            total_runs = conn.execute("SELECT COUNT(*) FROM scan_runs").fetchone()[0]
            total_reports = conn.execute("SELECT COUNT(*) FROM reports").fetchone()[0]
            latest_run_row = conn.execute(
                "SELECT * FROM scan_runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()

        return {
            "total_articles": total_articles,
            "status_counts": status_counts,
            "total_runs": total_runs,
            "total_reports": total_reports,
            "latest_run": _row_to_scan_run(latest_run_row) if latest_run_row else None,
        }
