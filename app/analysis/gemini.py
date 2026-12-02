"""Gemini API client (google-genai) with Structured Output, retries, and Mock fallback mode."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from app.analysis.prompts import SYSTEM_PROMPT, build_analysis_user_prompt
from app.analysis.schemas import (
    AssetImpact,
    MarketIntelligenceReport,
    ScenarioCase,
    ScenarioSet,
    SchemaGroundingError,
    Tier3SummaryItem,
    TieredArticleAnalysis,
    validate_report_grounding,
)
from app.config import Settings, sanitize_secret
from app.database.models import ArticleRecord, ClassificationRecord

logger = logging.getLogger(__name__)


class GeminiAnalysisError(RuntimeError):
    """Controlled error raised when Gemini API fails, times out, hits quota, or returns invalid schema."""

    def __init__(self, message: str, *, error_code: str = "gemini_error") -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass(slots=True)
class AnalysisResult:
    """Validated report output together with the exact included article IDs."""

    report: MarketIntelligenceReport
    model_used: str
    mode: str  # live | mock
    analyzed_article_ids: list[int]


class BaseAnalyzer(ABC):
    """Common interface for live Gemini analyzer and mock test analyzer."""

    @abstractmethod
    def analyze(
        self,
        items: list[tuple[ArticleRecord, ClassificationRecord]],
    ) -> AnalysisResult:
        """Analyze a batch of classified articles and return a validated report."""


class GeminiAnalyzer(BaseAnalyzer):
    """Live analyzer powered by the official `google-genai` SDK."""

    def __init__(self, settings: Settings, client: Any = None) -> None:
        self.settings = settings
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.settings.gemini_api_key:
            raise GeminiAnalysisError(
                "Thiếu GEMINI_API_KEY trong file .env. Vui lòng cấu hình API key hoặc chạy chế độ --mock / --dry-run.",
                error_code="missing_api_key",
            )
        from google import genai
        from google.genai import types

        timeout_ms = max(10_000, self.settings.request_timeout_seconds * 1000)
        self._client = genai.Client(
            api_key=self.settings.gemini_api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        return self._client

    def _classify_exception(self, exc: Exception) -> tuple[str, bool]:
        """Classify exception into (error_code, is_retryable)."""
        msg = str(exc).lower()
        if any(k in msg for k in ("api key", "api_key_invalid", "401", "403", "permission_denied", "unauthenticated")):
            return "auth_error", False
        if any(k in msg for k in ("quota", "resource_exhausted", "429", "rate limit")):
            return "quota_exceeded", True
        if any(k in msg for k in ("timeout", "timed out", "deadline", "503", "504", "500", "unavailable", "connection")):
            return "transient_network_or_server", True
        if any(k in msg for k in ("404", "not found", "model")):
            return "model_not_supported", False
        return "gemini_api_error", False

    def _parse_response(
        self,
        response: Any,
        included_articles: list[ArticleRecord],
    ) -> MarketIntelligenceReport:
        """Strictly parse and validate Gemini response against Pydantic schema + grounding."""
        parsed = getattr(response, "parsed", None)
        report: MarketIntelligenceReport
        if isinstance(parsed, MarketIntelligenceReport):
            report = parsed
        elif isinstance(parsed, dict):
            report = MarketIntelligenceReport.model_validate(parsed)
        else:
            raw_text = (getattr(response, "text", None) or "").strip()
            if not raw_text:
                raise GeminiAnalysisError(
                    "Gemini trả về phản hồi rỗng, không thể dựng báo cáo.",
                    error_code="empty_response",
                )
            # Strip accidental markdown code fences if present
            if raw_text.startswith("```"):
                lines = raw_text.splitlines()
                if len(lines) >= 3 and lines[-1].strip().startswith("```"):
                    raw_text = "\n".join(lines[1:-1]).strip()
            try:
                report = MarketIntelligenceReport.model_validate_json(raw_text)
            except ValidationError as exc:
                raise GeminiAnalysisError(
                    f"JSON trả về từ Gemini không đúng schema quy định: {exc.error_count()} lỗi validation.",
                    error_code="schema_validation_error",
                ) from exc

        article_map = {a.id: a for a in included_articles}
        try:
            return validate_report_grounding(report, article_map)
        except SchemaGroundingError as exc:
            raise GeminiAnalysisError(
                f"Báo cáo từ Gemini vi phạm kiểm tra dẫn nguồn: {exc}",
                error_code="grounding_validation_error",
            ) from exc

    def analyze(
        self,
        items: list[tuple[ArticleRecord, ClassificationRecord]],
    ) -> AnalysisResult:
        if not items:
            raise GeminiAnalysisError("Không có bài viết hợp lệ để gửi sang Gemini.", error_code="empty_batch")

        user_prompt, included_articles = build_analysis_user_prompt(items)
        client = self._get_client()

        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=MarketIntelligenceReport,
            temperature=0.2,
        )

        max_retries = max(0, self.settings.max_retries)
        last_error: GeminiAnalysisError | None = None

        for attempt in range(max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self.settings.gemini_model,
                    contents=user_prompt,
                    config=config,
                )
                report = self._parse_response(response, included_articles)
                return AnalysisResult(
                    report=report,
                    model_used=self.settings.gemini_model,
                    mode="live",
                    analyzed_article_ids=[a.id for a in included_articles],
                )
            except GeminiAnalysisError as exc:
                # Schema / grounding / missing key errors should not blindly retry forever
                last_error = exc
                if exc.error_code in ("schema_validation_error", "empty_response") and attempt < max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
            except Exception as exc:
                err_code, retryable = self._classify_exception(exc)
                safe_msg = sanitize_secret(str(exc), self.settings)
                logger.warning(
                    "Gemini call failed (code=%s, attempt=%d/%d): %s",
                    err_code,
                    attempt + 1,
                    max_retries + 1,
                    safe_msg,
                )
                last_error = GeminiAnalysisError(
                    f"Lỗi Gemini API ({err_code}, model={self.settings.gemini_model}): {safe_msg}",
                    error_code=err_code,
                )
                if retryable and attempt < max_retries:
                    time.sleep(min(2.0 * (2**attempt), 10.0))
                    continue
                raise last_error from exc

        raise last_error or GeminiAnalysisError("Gemini analysis failed unexpectedly.")


class MockGeminiAnalyzer(BaseAnalyzer):
    """Deterministic offline analyzer for --mock and automated integration testing.

    Clearly labels its output as MOCK / TEST MODE so it is never confused with live AI output.
    """

    def __init__(self, model_name: str = "mock-offline-analyzer") -> None:
        self.model_name = model_name

    def analyze(
        self,
        items: list[tuple[ArticleRecord, ClassificationRecord]],
    ) -> AnalysisResult:
        if not items:
            raise GeminiAnalysisError("Không có bài viết để phân tích trong chế độ mock.", error_code="empty_batch")

        tier1: list[TieredArticleAnalysis] = []
        tier2: list[TieredArticleAnalysis] = []
        tier3: list[Tier3SummaryItem] = []
        macro_factors: list[str] = []

        for article, clf in items:
            url = article.original_url or article.normalized_url or ""
            is_tier1 = clf.category in ("Macro", "Regulation", "Market/ETF/Flows", "Security") and clf.relevance_score >= 0.45
            is_tier2 = (not is_tier1) and (clf.relevance_score >= 0.30 or clf.category in ("On-chain", "Derivatives", "Technology"))

            if clf.category == "Macro":
                macro_factors.append(f"[Article #{article.id}] {article.title}")

            if is_tier1 or is_tier2:
                tier_num = 1 if is_tier1 else 2
                direction = (
                    "Bullish"
                    if clf.sentiment_label == "positive"
                    else "Bearish"
                    if clf.sentiment_label == "negative"
                    else "Neutral/Mixed"
                )
                is_structural = clf.category in ("Macro", "Regulation", "Market/ETF/Flows", "Technology")
                info_nature = "type_2_structural_trend" if is_structural else "type_1_short_term_noise"
                btc_dir = direction if ("BTC" in clf.assets_mentioned or "MACRO" in clf.assets_mentioned) else "Neutral/Mixed"
                eth_dir = direction if ("ETH" in clf.assets_mentioned or "MACRO" in clf.assets_mentioned) else "Neutral/Mixed"

                card = TieredArticleAnalysis(
                    article_id=article.id,
                    source_url=url,
                    tier=tier_num,  # type: ignore[arg-type]
                    info_nature=info_nature,  # type: ignore[arg-type]
                    title_summary_vi=f"[MOCK] {article.title}",
                    key_facts=[article.summary[:220] or article.title],
                    tier_rationale=(
                        f"Phân loại tự động (mock) dựa trên nhóm {clf.category} và điểm liên quan {clf.relevance_score:.2f}."
                    ),
                    btc_impact=AssetImpact(
                        direction=btc_dir,  # type: ignore[arg-type]
                        transmission_mechanism=(
                            f"Kênh tác động mô phỏng theo nhóm {clf.category} và khẩu vị rủi ro đối với BTC."
                        ),
                        confidence="Low",
                        evidence_basis="Inference",
                    ),
                    eth_impact=AssetImpact(
                        direction=eth_dir,  # type: ignore[arg-type]
                        transmission_mechanism=(
                            f"Kênh tác động mô phỏng theo nhóm {clf.category} và hoạt động hệ sinh thái ETH."
                        ),
                        confidence="Low",
                        evidence_basis="Inference",
                    ),
                    crowd_inference_chain=(
                        f"Tin A ({article.title[:70]}) → thị trường suy diễn B (tâm lý ngắn hạn) → "
                        "phản ứng C (biến động thanh khoản cục bộ) → rủi ro giá hai chiều"
                        if info_nature == "type_1_short_term_noise"
                        else None
                    ),
                    structural_channel_and_horizon=(
                        f"Kênh cấu trúc ({clf.category}); khung thời gian theo dõi trung hạn."
                        if info_nature == "type_2_structural_trend"
                        else None
                    ),
                    fact_vs_inference_note="Dữ kiện lấy từ tiêu đề/tóm tắt nguồn; đánh giá chiều hướng là suy luận mock để kiểm thử.",
                    uncertainty_and_unverified="Chế độ MOCK không gọi Gemini API thật; cần bổ sung GEMINI_API_KEY cho phân tích thực tế.",
                    verification_status="Unverified/Rumor" if clf.category == "Rumor" else "Partially Verified",
                )
                if tier_num == 1:
                    tier1.append(card)
                else:
                    tier2.append(card)
            else:
                tier3.append(
                    Tier3SummaryItem(
                        article_id=article.id,
                        source_url=url,
                        brief_summary=f"[MOCK] {article.title}",
                        reason_low_impact=f"Điểm liên quan thấp ({clf.relevance_score:.2f}) hoặc tin ngắn ít tác động vĩ mô.",
                    )
                )

        included_ids = [a.id for a, _ in items]
        report = MarketIntelligenceReport(
            executive_summary=(
                f"[MOCK / TEST MODE] Đã xử lý {len(items)} bài viết mới "
                f"({len(tier1)} Tier 1, {len(tier2)} Tier 2, {len(tier3)} Tier 3). "
                "Đây là đầu ra mô phỏng ngoại tuyến để kiểm thử luồng xử lý, KHÔNG phải phân tích thực từ Gemini."
            ),
            btc_overall_state="Trạng thái mô phỏng (Mock): Cần chạy Gemini live để đánh giá sâu cấu trúc dòng tiền BTC.",
            eth_overall_state="Trạng thái mô phỏng (Mock): Cần chạy Gemini live để đánh giá sâu cấu trúc hệ sinh thái ETH.",
            macro_factors=macro_factors or ["Không có tin vĩ mô nổi bật trong lô dữ liệu kiểm thử này."],
            institutional_etf_stablecoin_flows="Chế độ Mock không trích xuất số liệu ETF/stablecoin định lượng ngoài văn bản nguồn.",
            onchain_derivatives_network="Chế độ Mock không tự suy diễn số liệu on-chain/derivatives ngoài các nguồn đã bật.",
            upcoming_catalysts=["Kiểm tra các sự kiện vĩ mô/nâng cấp được đề cập trực tiếp trong các bài Tier 1–2."],
            tier1_items=tier1,
            tier2_items=tier2,
            tier3_items=tier3,
            scenarios=ScenarioSet(
                bullish_case=ScenarioCase(
                    title="Kịch bản tích cực (Mock)",
                    description="Dòng tin hỗ trợ thanh khoản và tổ chức tiếp tục duy trì mà không xuất hiện cú sốc pháp lý/bảo mật.",
                    confirmation_signals=["Các nguồn chính thống xác nhận dòng vốn ròng dương hoặc tín hiệu vĩ mô nới lỏng."],
                    invalidation_conditions=["Xuất hiện tin bác bỏ hoặc dữ liệu vĩ mô đảo chiều thắt chặt."],
                    supporting_article_ids=included_ids[:3],
                ),
                base_case=ScenarioCase(
                    title="Kịch bản cơ sở (Mock)",
                    description="Thị trường phân hóa và hấp thụ thông tin trong biên độ hẹp khi chưa có catalyst cấu trúc rõ rệt.",
                    confirmation_signals=["Tin tức hai chiều đan xen và độ tin cậy hướng đi ở mức Neutral/Mixed."],
                    invalidation_conditions=["Xuất hiện sự kiện Tier 1 có xác nhận chính thức làm thay đổi kỳ vọng thanh khoản."],
                    supporting_article_ids=included_ids[:3],
                ),
                bearish_case=ScenarioCase(
                    title="Kịch bản tiêu cực (Mock)",
                    description="Rủi ro vĩ mô thắt chặt, pháp lý bất lợi hoặc sự cố bảo mật kích hoạt áp lực giảm đòn bẩy.",
                    confirmation_signals=["Gia tăng tin tức tiêu cực được xác minh ở nhóm Macro/Regulation/Security."],
                    invalidation_conditions=["Rủi ro được kiểm soát nhanh và thanh khoản tổ chức ổn định trở lại."],
                    supporting_article_ids=included_ids[:3],
                ),
            ),
            uncertainties_and_data_gaps=[
                "Báo cáo được tạo ở chế độ MOCK/TEST (không tiêu tốn Gemini API).",
                "Dữ liệu X và CryptoQuant chỉ có mặt khi người dùng cấu hình API key hợp lệ và bật nguồn trong config/sources.yaml.",
            ],
            disclaimer=(
                "[MOCK / TEST MODE] Đây là đầu ra mô phỏng phục vụ kiểm thử hệ thống, "
                "KHÔNG phải phân tích thị trường thực và KHÔNG phải khuyến nghị đầu tư."
            ),
        )

        validate_report_grounding(report, {a.id: a for a, _ in items})
        return AnalysisResult(
            report=report,
            model_used=self.model_name,
            mode="mock",
            analyzed_article_ids=included_ids,
        )
