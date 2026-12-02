"""Unified application service orchestrating ingestion, dedup, NLP, Gemini, reporting, and diagnostics.

Both the CLI (`app/cli.py`) and the Local Web App (`app/web/routes.py`) call this exact service.
No background polling or scheduled tasks exist: every scan runs strictly on explicit user trigger.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from app.analysis.gemini import (
    BaseAnalyzer,
    GeminiAnalysisError,
    GeminiAnalyzer,
    MockGeminiAnalyzer,
)
from app.analysis.schemas import MarketIntelligenceReport
from app.config import BASE_DIR, Settings, SourceConfig, load_sources_config, sanitize_secret
from app.database.db import Database
from app.database.models import (
    ArticleRecord,
    ArticleStatus,
    ClassificationRecord,
    ReportRecord,
    ScanRunRecord,
    ScanRunStatus,
)
from app.database.repository import Repository, utc_now_iso
from app.ingestion.manager import IngestionManager
from app.processing.classifier import BaseNLPClassifier, build_classifier
from app.processing.dedup import Deduplicator
from app.processing.filters import prioritize_for_gemini, should_filter_article

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ScanOutcome:
    """Structured result returned by IntelligenceService.run_scan()."""

    run: ScanRunRecord
    report: ReportRecord | None = None
    duplicate_reasons: dict[str, int] | None = None
    eligible_count: int = 0
    error_message: str | None = None


def generate_run_id() -> str:
    """Create a readable, sortable, unique scan run ID."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"run_{ts}_{suffix}"


def render_markdown_report(
    report: MarketIntelligenceReport,
    run: ScanRunRecord,
    article_map: dict[int, ArticleRecord],
) -> str:
    """Render a validated MarketIntelligenceReport into a readable Markdown document."""
    lines: list[str] = [
        f"# Báo Cáo Tình Báo Thị Trường Crypto — `{run.id}`",
        "",
        f"- **Thời điểm tạo (UTC):** {run.finished_at or utc_now_iso()}",
        f"- **Chế độ:** `{run.mode}` | **Model:** `{run.gemini_model}` | **NLP Engine:** `{run.nlp_engine}`",
        f"- **Thống kê lượt quét:** Thu thập `{run.articles_fetched}` | Mới `{run.articles_new}` | Trùng `{run.articles_duplicate}` | Lọc nhiễu `{run.articles_filtered}` | Đã phân tích `{run.articles_analyzed}`",
        "",
        f"> **Lưu ý:** {report.disclaimer}",
        "",
        "## 1. Tóm tắt điều hành",
        report.executive_summary,
        "",
        "### Trạng thái chung BTC & ETH",
        f"- **BTC:** {report.btc_overall_state}",
        f"- **ETH:** {report.eth_overall_state}",
        "",
        "## 2. Bối cảnh Vĩ mô, Dòng tiền & On-chain",
        "### Yếu tố vĩ mô đáng chú ý",
    ]
    for factor in report.macro_factors or ["Không có yếu tố vĩ mô nổi bật trong lô dữ liệu này."]:
        lines.append(f"- {factor}")

    lines.extend(
        [
            "",
            "### Dòng tiền tổ chức / ETF / Stablecoin",
            report.institutional_etf_stablecoin_flows,
            "",
            "### On-chain, Phái sinh & Hoạt động mạng lưới",
            report.onchain_derivatives_network,
            "",
            "### Catalyst sắp tới",
        ]
    )
    for cat in report.upcoming_catalysts or ["Không có catalyst cụ thể nào được nêu trong dữ liệu thu thập."]:
        lines.append(f"- {cat}")

    def _append_tier_section(title: str, items: list[Any]) -> None:
        lines.extend(["", f"## {title}"])
        if not items:
            lines.append("_Không có tin thuộc phân tầng này trong lượt quét._")
            return
        for item in items:
            art = article_map.get(item.article_id)
            src_name = art.source_name if art else "Unknown source"
            pub_at = (art.published_at if art else None) or "Không rõ thời gian"
            url = item.source_url or (art.original_url if art else "") or ""
            nature_label = (
                "Loại 2 – Tác động cấu trúc / xu hướng chính"
                if item.info_nature == "type_2_structural_trend"
                else "Loại 1 – Làn sóng ngắn hạn / tin nhiễu"
            )
            lines.extend(
                [
                    f"### [#{item.article_id}] {item.title_summary_vi}",
                    f"- **Nguồn:** {src_name} | **Thời điểm:** {pub_at} | **Xác minh:** `{item.verification_status}`",
                    f"- **Bản chất thông tin:** {nature_label}",
                    f"- **Lý do xếp Tier {item.tier}:** {item.tier_rationale}",
                    f"- **Tác động BTC:** `{item.btc_impact.direction}` (Confidence: `{item.btc_impact.confidence}`, Basis: `{item.btc_impact.evidence_basis}`) — {item.btc_impact.transmission_mechanism}",
                    f"- **Tác động ETH:** `{item.eth_impact.direction}` (Confidence: `{item.eth_impact.confidence}`, Basis: `{item.eth_impact.evidence_basis}`) — {item.eth_impact.transmission_mechanism}",
                ]
            )
            if item.crowd_inference_chain:
                lines.append(f"- **Chuỗi suy diễn đám đông (Loại 1):** {item.crowd_inference_chain}")
            if item.structural_channel_and_horizon:
                lines.append(f"- **Kênh cấu trúc & khung thời gian (Loại 2):** {item.structural_channel_and_horizon}")
            lines.append(f"- **Dữ kiện vs Suy luận:** {item.fact_vs_inference_note}")
            lines.append(f"- **Bất định / Cần theo dõi:** {item.uncertainty_and_unverified}")
            if url:
                lines.append(f"- **Link gốc:** {url}")
            lines.append("")

    _append_tier_section("3. Tier 1 — Tác động mạnh", report.tier1_items)
    _append_tier_section("4. Tier 2 — Tác động trung bình", report.tier2_items)

    lines.extend(["", "## 5. Tier 3 — Nhiễu / Ít tác động"])
    if not report.tier3_items:
        lines.append("_Không có tin Tier 3._")
    else:
        for item in report.tier3_items:
            art = article_map.get(item.article_id)
            url = item.source_url or (art.original_url if art else "") or ""
            link_part = f" ([Nguồn]({url}))" if url else ""
            lines.append(
                f"- **[#{item.article_id}]** {item.brief_summary} — _{item.reason_low_impact}_{link_part}"
            )

    lines.extend(["", "## 6. Kịch bản thị trường"])
    for label, case in (
        ("Tích cực (Bullish Case)", report.scenarios.bullish_case),
        ("Cơ sở (Base Case)", report.scenarios.base_case),
        ("Tiêu cực (Bearish Case)", report.scenarios.bearish_case),
    ):
        lines.extend(
            [
                f"### {label}: {case.title}",
                case.description,
                "- **Điều kiện xác nhận:** " + "; ".join(case.confirmation_signals),
                "- **Điều kiện vô hiệu:** " + "; ".join(case.invalidation_conditions),
                f"- **Bài nguồn hỗ trợ:** {case.supporting_article_ids}",
                "",
            ]
        )

    lines.extend(["## 7. Điểm chưa chắc chắn & Khoảng trống dữ liệu"])
    for gap in report.uncertainties_and_data_gaps:
        lines.append(f"- {gap}")

    lines.extend(["", "## 8. Danh sách nguồn & Liên kết gốc"])
    for aid, art in article_map.items():
        url = art.original_url or art.normalized_url or "(không có URL)"
        lines.append(f"- `[#{aid}]` **{art.source_name}** — {art.title} ({url})")

    return "\n".join(lines).strip() + "\n"


class IntelligenceService:
    """Central application service shared by CLI and Local Web App."""

    def __init__(
        self,
        settings: Settings,
        *,
        db: Database | None = None,
        ingestion_manager: IngestionManager | None = None,
        classifier: BaseNLPClassifier | None = None,
        analyzer: BaseAnalyzer | None = None,
        sources_override: list[SourceConfig] | None = None,
    ) -> None:
        self.settings = settings
        self.db = db or Database(settings.sqlite_path)
        self.repo = Repository(self.db)
        self.ingestion_manager = ingestion_manager or IngestionManager()
        self._classifier = classifier
        self._analyzer = analyzer
        self._sources_override = sources_override
        self._scan_lock = threading.Lock()
        self._active_run_id: str | None = None

    @property
    def active_run_id(self) -> str | None:
        return self._active_run_id

    def get_sources(self) -> list[SourceConfig]:
        if self._sources_override is not None:
            return list(self._sources_override)
        return load_sources_config(settings=self.settings)

    def _get_classifier(self) -> BaseNLPClassifier:
        if self._classifier is None:
            self._classifier = build_classifier(self.settings)
        return self._classifier

    def _get_analyzer(self, mock_ai: bool) -> BaseAnalyzer:
        if mock_ai:
            return MockGeminiAnalyzer()
        if self._analyzer is not None:
            return self._analyzer
        return GeminiAnalyzer(self.settings)

    def start_background_scan(
        self,
        *,
        trigger_source: str = "web",
        dry_run: bool = False,
        mock_ai: bool = False,
        retry_failed: bool = False,
        source_ids: set[str] | None = None,
    ) -> tuple[str | None, str | None]:
        """Start a single user-triggered manual scan asynchronously for the Web UI.

        Returns (run_id, error_message). Never invoked on server startup or schedule.
        """
        if not self._scan_lock.acquire(blocking=False):
            return None, f"Đang có lượt quét đang chạy ({self._active_run_id}). Vui lòng đợi hoàn tất."

        run_id = generate_run_id()
        mode = "dry_run" if dry_run else ("mock" if mock_ai else "live")
        model_label = "mock-offline-analyzer" if mock_ai else self.settings.gemini_model
        self.repo.create_scan_run(
            run_id=run_id,
            trigger_source=trigger_source,
            mode=mode,
            gemini_model=model_label,
            nlp_engine=self.settings.nlp_engine,
        )
        self._active_run_id = run_id

        def _worker() -> None:
            try:
                self._execute_scan_body(
                    run_id=run_id,
                    dry_run=dry_run,
                    mock_ai=mock_ai,
                    retry_failed=retry_failed,
                    source_ids=source_ids,
                    progress_hook=None,
                )
            finally:
                self._active_run_id = None
                self._scan_lock.release()

        thread = threading.Thread(target=_worker, name=f"manual-scan-{run_id}", daemon=True)
        thread.start()
        return run_id, None

    def run_scan(
        self,
        *,
        trigger_source: str = "cli",
        dry_run: bool = False,
        mock_ai: bool = False,
        retry_failed: bool = False,
        source_ids: set[str] | None = None,
        progress_hook: Callable[[str, str, str], None] | None = None,
    ) -> ScanOutcome:
        """Execute a complete manual scan synchronously (used by CLI & tests)."""
        if not self._scan_lock.acquire(blocking=False):
            raise RuntimeError(f"Đang có lượt quét đang chạy ({self._active_run_id}).")
        run_id = generate_run_id()
        mode = "dry_run" if dry_run else ("mock" if mock_ai else "live")
        model_label = "mock-offline-analyzer" if mock_ai else self.settings.gemini_model
        self.repo.create_scan_run(
            run_id=run_id,
            trigger_source=trigger_source,
            mode=mode,
            gemini_model=model_label,
            nlp_engine=self.settings.nlp_engine,
        )
        self._active_run_id = run_id
        try:
            return self._execute_scan_body(
                run_id=run_id,
                dry_run=dry_run,
                mock_ai=mock_ai,
                retry_failed=retry_failed,
                source_ids=source_ids,
                progress_hook=progress_hook,
            )
        finally:
            self._active_run_id = None
            self._scan_lock.release()

    def _execute_scan_body(
        self,
        *,
        run_id: str,
        dry_run: bool,
        mock_ai: bool,
        retry_failed: bool,
        source_ids: set[str] | None,
        progress_hook: Callable[[str, str, str], None] | None,
    ) -> ScanOutcome:
        def _progress(step: str, detail: str, level: str = "info") -> None:
            self.repo.append_scan_progress(run_id, step, detail, level=level)
            if progress_hook:
                progress_hook(step, detail, level)

        sources = self.get_sources()
        enabled_sources = [s for s in sources if s.enabled and (not source_ids or s.id in source_ids)]
        _progress(
            "init",
            f"Bắt đầu lượt quét thủ công ({len(enabled_sources)} nguồn đang bật / {len(sources)} nguồn cấu hình).",
        )

        # Step 1: Multi-source ingestion with per-source error isolation
        raw_articles, source_results = self.ingestion_manager.fetch_all(
            sources,
            self.settings,
            source_filter=source_ids,
            progress_cb=_progress,
        )
        source_summaries = [r.to_summary_dict() for r in source_results]
        attempted = sum(1 for r in source_results if r.status != "disabled")
        succeeded = sum(1 for r in source_results if r.status == "ok")
        failed_sources = sum(1 for r in source_results if r.status == "error")

        self.repo.update_scan_run(
            run_id,
            sources_attempted=attempted,
            sources_succeeded=succeeded,
            sources_failed=failed_sources,
            articles_fetched=len(raw_articles),
            source_results=source_summaries,
        )

        # Step 2: Multi-layer deduplication against SQLite
        _progress("dedup", f"Đang kiểm tra trùng lặp đa lớp cho {len(raw_articles)} bài thu thập...")
        deduper = Deduplicator(self.repo)
        dedup_outcome = deduper.process_batch(
            raw_articles,
            run_id,
            include_failed_retries=retry_failed,
            max_retries=self.settings.max_retries,
        )
        _progress(
            "dedup",
            f"Hoàn tất dedup: {len(dedup_outcome.new_articles)} bài mới, "
            f"{dedup_outcome.duplicate_count} bài trùng bị bỏ qua"
            + (
                f", {len(dedup_outcome.reanalyze_articles)} bài chọn phân tích lại."
                if dedup_outcome.reanalyze_articles
                else "."
            ),
        )

        self.repo.update_scan_run(
            run_id,
            articles_new=len(dedup_outcome.new_articles),
            articles_duplicate=dedup_outcome.duplicate_count,
        )

        # Step 3: NLP Classification & Spam/Relevance Filtering
        candidate_articles = list(dedup_outcome.new_articles) + list(dedup_outcome.reanalyze_articles)
        classifier = self._get_classifier()
        eligible: list[tuple[ArticleRecord, ClassificationRecord]] = []
        filtered_count = 0

        if candidate_articles:
            _progress(
                "nlp",
                f"Đang tiền xử lý và phân loại {len(candidate_articles)} bài bằng engine '{self.settings.nlp_engine}'...",
            )

        for article in candidate_articles:
            existing_clf = self.repo.get_classification(article.id)
            if existing_clf is not None and article.id not in {a.id for a in dedup_outcome.new_articles}:
                clf = existing_clf
            else:
                clf = classifier.classify(article, run_id)
                self.repo.upsert_classification(clf)

            is_filtered, reason = should_filter_article(
                clf,
                spam_threshold=self.settings.spam_score_threshold,
                min_relevance_score=self.settings.min_relevance_score,
            )
            if is_filtered and not article.manual_reanalyze:
                filtered_count += 1
                self.repo.update_article_status(
                    article.id,
                    ArticleStatus.FILTERED_OUT,
                    run_id=run_id,
                    filter_reason=reason,
                )
            else:
                self.repo.update_article_status(
                    article.id,
                    ArticleStatus.CLASSIFIED,
                    run_id=run_id,
                )
                eligible.append((article, clf))

        self.repo.update_scan_run(run_id, articles_filtered=filtered_count)

        # Prioritize top articles for Gemini within configured batch limit
        selected, overflow = prioritize_for_gemini(eligible, self.settings.max_articles_to_gemini)
        if overflow:
            _progress(
                "filter",
                f"Giới hạn gửi Gemini là {self.settings.max_articles_to_gemini} bài; "
                f"đã chọn {len(selected)} bài ưu tiên BTC/ETH/Macro, giữ lại {len(overflow)} bài ở trạng thái classified.",
                "warning",
            )

        # Dry-run exits cleanly without calling Gemini
        if dry_run:
            _progress(
                "dry_run",
                f"Chế độ dry-run hoàn tất: có {len(selected)} bài đủ điều kiện phân tích (không gọi Gemini API).",
            )
            finished = self.repo.update_scan_run(
                run_id,
                status=ScanRunStatus.DRY_RUN_DONE,
                finished_at=utc_now_iso(),
            )
            return ScanOutcome(
                run=finished or self.repo.get_scan_run(run_id),  # type: ignore[arg-type]
                report=None,
                duplicate_reasons=dedup_outcome.duplicate_reasons,
                eligible_count=len(selected),
            )

        # If no eligible new articles exist, do NOT waste Gemini API calls
        if not selected:
            no_new_msg = (
                "Không có bài viết mới đủ điều kiện phân tích (tất cả đều đã kiểm tra trước đó hoặc bị lọc nhiễu)."
            )
            _progress("complete", no_new_msg, "info")
            run_status = ScanRunStatus.PARTIAL_ERROR if (failed_sources > 0 and succeeded == 0) else ScanRunStatus.NO_NEW_ARTICLES
            err_sum = (
                f"{failed_sources} nguồn gặp lỗi khi thu thập."
                if failed_sources > 0
                else None
            )
            finished = self.repo.update_scan_run(
                run_id,
                status=run_status,
                error_summary=err_sum,
                finished_at=utc_now_iso(),
            )
            return ScanOutcome(
                run=finished or self.repo.get_scan_run(run_id),  # type: ignore[arg-type]
                report=None,
                duplicate_reasons=dedup_outcome.duplicate_reasons,
                eligible_count=0,
            )

        # Step 4: Gemini (or explicit Mock) structured analysis
        analyzer = self._get_analyzer(mock_ai=mock_ai)
        mode_note = "chế độ MOCK (ngoại tuyến)" if mock_ai else f"Gemini API ({self.settings.gemini_model})"
        _progress("analysis", f"Đang phân tích {len(selected)} bài mới qua {mode_note}...")

        try:
            result = analyzer.analyze(selected)
        except Exception as exc:
            safe_err = sanitize_secret(str(exc), self.settings)
            _progress("analysis", f"Phân tích thất bại: {safe_err}", "error")
            # CRITICAL: preserve collected articles, mark them failed, do NOT create a fake report
            for art, _ in selected:
                self.repo.update_article_status(
                    art.id,
                    ArticleStatus.FAILED,
                    run_id=run_id,
                    last_error=safe_err[:500],
                    increment_retry=True,
                )
            finished = self.repo.update_scan_run(
                run_id,
                status=ScanRunStatus.FAILED,
                articles_failed=len(selected),
                error_summary=safe_err,
                finished_at=utc_now_iso(),
            )
            return ScanOutcome(
                run=finished or self.repo.get_scan_run(run_id),  # type: ignore[arg-type]
                report=None,
                duplicate_reasons=dedup_outcome.duplicate_reasons,
                eligible_count=len(selected),
                error_message=safe_err,
            )

        # Step 5: Persist validated report, export Markdown, mark analyzed articles
        analyzed_set = set(result.analyzed_article_ids)
        for art, _ in selected:
            if art.id in analyzed_set:
                self.repo.update_article_status(
                    art.id,
                    ArticleStatus.ANALYZED,
                    run_id=run_id,
                    clear_manual_reanalyze=True,
                )

        run_status = ScanRunStatus.PARTIAL_ERROR if failed_sources > 0 else ScanRunStatus.COMPLETED
        err_sum = f"Hoàn tất kèm {failed_sources} nguồn lỗi." if failed_sources > 0 else None
        updated_run = self.repo.update_scan_run(
            run_id,
            status=run_status,
            articles_analyzed=len(result.analyzed_article_ids),
            error_summary=err_sum,
            finished_at=utc_now_iso(),
        )
        assert updated_run is not None

        article_map = {art.id: art for art, _ in selected if art.id in analyzed_set}
        md_content = render_markdown_report(result.report, updated_run, article_map)
        self.settings.reports_dir.mkdir(parents=True, exist_ok=True)
        md_path = self.settings.reports_dir / f"{run_id}.md"
        md_path.write_text(md_content, encoding="utf-8")

        report_record = self.repo.save_report(
            run_id=run_id,
            model_used=result.model_used,
            mode=result.mode,
            article_count=len(result.analyzed_article_ids),
            report_data=result.report.model_dump(mode="json"),
            markdown_path=str(md_path),
        )
        _progress(
            "complete",
            f"Đã tạo báo cáo thành công cho {len(result.analyzed_article_ids)} bài (Tier 1: {len(result.report.tier1_items)}, Tier 2: {len(result.report.tier2_items)}, Tier 3: {len(result.report.tier3_items)}).",
        )

        return ScanOutcome(
            run=updated_run,
            report=report_record,
            duplicate_reasons=dedup_outcome.duplicate_reasons,
            eligible_count=len(selected),
        )

    # ------------------------------------------------------------------
    # Reporting View Helpers (Shared by Web UI & CLI)
    # ------------------------------------------------------------------
    def get_enriched_report(
        self,
        run_id: str | None = None,
        *,
        tier_filter: int | None = None,
        category_filter: str | None = None,
        asset_filter: str | None = None,
        source_filter: str | None = None,
    ) -> dict[str, Any] | None:
        """Load report with enriched article metadata and optional UI filters."""
        report = self.repo.get_report_by_run_id(run_id) if run_id else self.repo.get_latest_report()
        if not report:
            return None

        run = self.repo.get_scan_run(report.run_id)
        data = report.report_data

        all_ids: list[int] = []
        for item in data.get("tier1_items", []) + data.get("tier2_items", []) + data.get("tier3_items", []):
            aid = item.get("article_id")
            if isinstance(aid, int):
                all_ids.append(aid)

        articles_by_id = self.repo.get_articles_by_ids(all_ids)
        classifications_by_id = {
            aid: self.repo.get_classification(aid) for aid in articles_by_id
        }

        def _enrich_and_filter(items: list[dict[str, Any]], tier_num: int) -> list[dict[str, Any]]:
            if tier_filter is not None and tier_filter != tier_num:
                return []
            out: list[dict[str, Any]] = []
            for raw_item in items:
                item = dict(raw_item)
                aid = item.get("article_id")
                art = articles_by_id.get(aid) if isinstance(aid, int) else None
                clf = classifications_by_id.get(aid) if isinstance(aid, int) else None

                item["article_title"] = art.title if art else f"Article #{aid}"
                item["source_id"] = art.source_id if art else ""
                item["source_name"] = art.source_name if art else "Unknown"
                item["published_at"] = (art.published_at if art else None) or (art.fetched_at if art else "")
                item["source_url"] = item.get("source_url") or (art.original_url if art else "") or ""
                item["nlp_category"] = clf.category if clf else "Other"
                item["nlp_sentiment"] = clf.sentiment_label if clf else "neutral"
                item["nlp_assets"] = clf.assets_mentioned if clf else []

                if category_filter and item["nlp_category"].lower() != category_filter.lower():
                    continue
                if source_filter and item["source_id"] != source_filter:
                    continue
                if asset_filter:
                    target_asset = asset_filter.upper()
                    in_assets = target_asset in [a.upper() for a in item["nlp_assets"]]
                    if not in_assets:
                        # Also match if BTC/ETH has non-neutral directional impact
                        if target_asset == "BTC" and item.get("btc_impact", {}).get("direction") in ("Bullish", "Bearish"):
                            pass
                        elif target_asset == "ETH" and item.get("eth_impact", {}).get("direction") in ("Bullish", "Bearish"):
                            pass
                        else:
                            continue
                out.append(item)
            return out

        tier1 = _enrich_and_filter(data.get("tier1_items", []), 1)
        tier2 = _enrich_and_filter(data.get("tier2_items", []), 2)
        tier3 = _enrich_and_filter(data.get("tier3_items", []), 3)

        available_sources = sorted(
            {(art.source_id, art.source_name) for art in articles_by_id.values()},
            key=lambda x: x[1],
        )
        available_categories = sorted(
            {clf.category for clf in classifications_by_id.values() if clf is not None}
        )

        return {
            "report": report,
            "run": run,
            "data": data,
            "tier1_items": tier1,
            "tier2_items": tier2,
            "tier3_items": tier3,
            "articles_by_id": articles_by_id,
            "available_sources": available_sources,
            "available_categories": available_categories,
        }

    # ------------------------------------------------------------------
    # System Diagnostics (`doctor`)
    # ------------------------------------------------------------------
    def run_doctor(self) -> dict[str, Any]:
        """Inspect environment, database, sources, NLP engine, and credentials safely."""
        checks: list[dict[str, str]] = []

        # 1. Python version
        py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        checks.append(
            {
                "name": "Python Version",
                "status": "ok" if sys.version_info >= (3, 10) else "error",
                "detail": f"Python {py_ver} (khuyến nghị >= 3.10)",
            }
        )

        # 2. .env file
        env_path = BASE_DIR / ".env"
        checks.append(
            {
                "name": "Environment File (.env)",
                "status": "ok" if env_path.exists() else "warning",
                "detail": str(env_path) if env_path.exists() else "Chưa tạo file .env (hãy sao chép từ .env.example)",
            }
        )

        # 3. Gemini API key & model
        if self.settings.gemini_api_key:
            checks.append(
                {
                    "name": "Gemini API (google-genai)",
                    "status": "ok",
                    "detail": f"GEMINI_API_KEY đã cấu hình (ẩn); model mặc định: {self.settings.gemini_model}",
                }
            )
        else:
            checks.append(
                {
                    "name": "Gemini API (google-genai)",
                    "status": "warning",
                    "detail": (
                        f"Thiếu GEMINI_API_KEY (model: {self.settings.gemini_model}). "
                        "Bạn vẫn có thể chạy --dry-run hoặc --mock để kiểm thử không tốn API."
                    ),
                }
            )

        # 4. SQLite DB check
        try:
            stats = self.repo.get_dashboard_stats()
            checks.append(
                {
                    "name": "SQLite Database",
                    "status": "ok",
                    "detail": f"{self.settings.sqlite_path} ({stats['total_articles']} bài viết, {stats['total_reports']} báo cáo)",
                }
            )
        except Exception as exc:
            checks.append(
                {
                    "name": "SQLite Database",
                    "status": "error",
                    "detail": f"Lỗi kết nối SQLite: {exc}",
                }
            )

        # 5. NLP Engine check
        nlp_engine = self.settings.nlp_engine
        if nlp_engine in ("cryptobert", "finbert", "huggingface"):
            has_tf = importlib.util.find_spec("transformers") is not None
            has_torch = importlib.util.find_spec("torch") is not None
            if has_tf and has_torch:
                checks.append(
                    {
                        "name": "NLP Engine",
                        "status": "ok",
                        "detail": f"Engine '{nlp_engine}' sẵn sàng (lazy-load khi quét, không tải lúc khởi động).",
                    }
                )
            else:
                checks.append(
                    {
                        "name": "NLP Engine",
                        "status": "warning",
                        "detail": (
                            f"Đang chọn '{nlp_engine}' nhưng chưa cài torch/transformers "
                            "(sẽ tự động fallback về 'lightweight'). Cài thêm requirements-nlp.txt nếu muốn dùng."
                        ),
                    }
                )
        elif nlp_engine == "webhook":
            ok = bool(self.settings.classifier_webhook_url)
            checks.append(
                {
                    "name": "NLP Engine",
                    "status": "ok" if ok else "warning",
                    "detail": f"Webhook: {self.settings.classifier_webhook_url}" if ok else "Thiếu CLASSIFIER_WEBHOOK_URL",
                }
            )
        else:
            checks.append(
                {
                    "name": "NLP Engine",
                    "status": "ok",
                    "detail": f"Engine '{nlp_engine}' (chế độ nhẹ, tối ưu máy cá nhân Windows).",
                }
            )

        # 6. Sources configuration check
        sources = self.get_sources()
        source_diagnostics: list[dict[str, Any]] = []
        for src in sources:
            if not src.enabled:
                st = "disabled"
                note = "Đang tắt trong config/sources.yaml"
            elif src.connector == "unsupported":
                st = "unsupported"
                note = src.notes or "Chưa hỗ trợ API/RSS chính thức"
            elif not src.has_required_credential():
                st = "missing_credentials"
                note = f"Thiếu biến môi trường {src.api_key_env}"
            else:
                st = "ready"
                note = f"Sẵn sàng ({src.connector})"

            source_diagnostics.append(
                {
                    "id": src.id,
                    "name": src.name,
                    "group": src.group,
                    "connector": src.connector,
                    "enabled": src.enabled,
                    "api_key_env": src.api_key_env,
                    "status": st,
                    "note": note,
                    "notes": src.notes,
                }
            )

        ready_sources = sum(1 for s in source_diagnostics if s["status"] == "ready")
        checks.append(
            {
                "name": "Data Sources (config/sources.yaml)",
                "status": "ok" if ready_sources > 0 else "warning",
                "detail": f"{ready_sources} nguồn sẵn sàng chạy ngay / {len(sources)} nguồn đã khai báo.",
            }
        )

        # 7. Network bind safety check
        is_local_only = self.settings.app_host in ("127.0.0.1", "localhost", "::1")
        checks.append(
            {
                "name": "Local Server Bind",
                "status": "ok" if is_local_only else "warning",
                "detail": (
                    f"http://{self.settings.app_host}:{self.settings.app_port} (chỉ localhost)"
                    if is_local_only
                    else f"Đang bind {self.settings.app_host}:{self.settings.app_port} (mở ra mạng ngoài!)"
                ),
            }
        )

        return {
            "checks": checks,
            "sources": source_diagnostics,
            "config_summary": self.settings.masked_summary(),
        }
