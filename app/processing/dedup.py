"""Multi-layer deduplication engine backed by SQLite."""

from __future__ import annotations

from dataclasses import dataclass

from app.database.models import ArticleRecord, ArticleStatus, RawArticle
from app.database.repository import Repository
from app.processing.normalize import (
    build_fingerprints,
    clean_text,
    detect_language,
    normalize_published_at,
    normalize_title,
    normalize_url,
)


@dataclass(slots=True)
class DedupOutcome:
    """Result of evaluating a batch of raw articles against SQLite & in-batch hashes."""

    new_articles: list[ArticleRecord]
    duplicate_count: int
    duplicate_reasons: dict[str, int]
    reanalyze_articles: list[ArticleRecord]


class Deduplicator:
    """Checks incoming articles against both in-batch fingerprints and SQLite history.

    Important documented limitation:
    Absolute 100% novelty cannot be guaranteed if an upstream publisher simultaneously
    rotates its external ID, changes the URL path, and rewrites the entire headline.
    Multi-layer fingerprinting catches the vast majority of duplicates (exact IDs,
    tracking-parameter URL variants, cross-source syndicated headlines, and content prefix
    copies), while manual override (`manual_reanalyze`) lets users handle exceptions.
    """

    def __init__(self, repo: Repository) -> None:
        self.repo = repo

    def process_batch(
        self,
        raw_articles: list[RawArticle],
        run_id: str,
        *,
        include_failed_retries: bool = False,
        max_retries: int = 2,
    ) -> DedupOutcome:
        new_articles: list[ArticleRecord] = []
        duplicate_count = 0
        duplicate_reasons: dict[str, int] = {}

        seen_dedup_keys: set[str] = set()
        seen_url_fps: set[str] = set()
        seen_title_fps: set[str] = set()
        seen_content_fps: set[str] = set()

        for raw in raw_articles:
            title = clean_text(raw.title)
            if not title:
                continue

            summary = clean_text(raw.summary)
            content = clean_text(raw.content) or summary
            norm_title = normalize_title(title)
            if not norm_title:
                continue

            norm_url = normalize_url(raw.url)
            pub_iso = normalize_published_at(raw.published_at)
            lang = detect_language(f"{title} {summary[:200]}")

            fps = build_fingerprints(
                source_id=raw.source_id,
                external_id=raw.external_id,
                normalized_url=norm_url,
                normalized_title=norm_title,
                summary=summary,
                published_at=pub_iso,
            )

            dedup_key = str(fps["dedup_key"])
            url_fp = fps["url_fingerprint"]
            title_fp = str(fps["title_fingerprint"])
            content_fp = fps["content_fingerprint"]

            # 1. In-batch deduplication (before hitting DB)
            in_batch_reason = None
            if dedup_key in seen_dedup_keys:
                in_batch_reason = "batch_dedup_key"
            elif url_fp and url_fp in seen_url_fps:
                in_batch_reason = "batch_url_fingerprint"
            elif title_fp in seen_title_fps:
                in_batch_reason = "batch_title_fingerprint"
            elif content_fp and content_fp in seen_content_fps:
                in_batch_reason = "batch_content_fingerprint"

            if in_batch_reason:
                duplicate_count += 1
                duplicate_reasons[in_batch_reason] = duplicate_reasons.get(in_batch_reason, 0) + 1
                continue

            # 2. Database deduplication across historical runs
            existing, db_reason = self.repo.find_existing_duplicate(
                dedup_key=dedup_key,
                url_fingerprint=url_fp,
                title_fingerprint=title_fp,
                content_fingerprint=content_fp,
            )
            if existing is not None:
                self.repo.touch_article_checked(existing.id, run_id)
                duplicate_count += 1
                key = f"db_{db_reason or 'match'}"
                duplicate_reasons[key] = duplicate_reasons.get(key, 0) + 1
                continue

            # Mark fingerprints in-batch and persist as newly discovered -> checked
            seen_dedup_keys.add(dedup_key)
            if url_fp:
                seen_url_fps.add(url_fp)
            seen_title_fps.add(title_fp)
            if content_fp:
                seen_content_fps.add(content_fp)

            inserted = self.repo.insert_article(
                source_id=raw.source_id,
                source_name=raw.source_name,
                source_type=raw.source_type,
                external_id=raw.external_id,
                dedup_key=dedup_key,
                url_fingerprint=url_fp,
                title_fingerprint=title_fp,
                content_fingerprint=content_fp,
                original_url=raw.url,
                normalized_url=norm_url,
                title=title,
                normalized_title=norm_title,
                summary=summary,
                content=content,
                author=clean_text(raw.author) or None,
                language=lang,
                published_at=pub_iso,
                run_id=run_id,
                status=ArticleStatus.CHECKED,
                raw_metadata=raw.raw_metadata,
            )
            new_articles.append(inserted)

        # Explicitly collect any articles flagged manually for re-analysis (or opt-in failed retries)
        existing_new_ids = {a.id for a in new_articles}
        reanalyze = [
            art
            for art in self.repo.list_reanalyze_or_retry_articles(
                include_failed=include_failed_retries,
                max_retries=max_retries,
            )
            if art.id not in existing_new_ids
        ]

        return DedupOutcome(
            new_articles=new_articles,
            duplicate_count=duplicate_count,
            duplicate_reasons=duplicate_reasons,
            reanalyze_articles=reanalyze,
        )
