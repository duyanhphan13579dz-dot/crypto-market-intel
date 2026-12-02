"""Tests for Gemini structured output Pydantic schema, grounding validation, and secret sanitization."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.analysis.gemini import GeminiAnalysisError, GeminiAnalyzer
from app.analysis.schemas import MarketIntelligenceReport, SchemaGroundingError, validate_report_grounding
from app.config import Settings, sanitize_secret
from app.database.models import ArticleRecord, ArticleStatus, ClassificationRecord


def _sample_article(article_id: int = 10) -> ArticleRecord:
    return ArticleRecord(
        id=article_id,
        source_id="coindesk_rss",
        source_name="CoinDesk",
        source_type="rss",
        external_id=f"ext-{article_id}",
        dedup_key=f"ext:coindesk:{article_id}",
        url_fingerprint="fp1",
        title_fingerprint="fp2",
        content_fingerprint="fp3",
        original_url="https://coindesk.com/markets/btc-fomc",
        normalized_url="https://coindesk.com/markets/btc-fomc",
        title="FOMC holds rates steady while hinting at liquidity easing",
        normalized_title="fomc holds rates steady while hinting at liquidity easing",
        summary="Chair Powell noted progress on inflation and slower balance sheet runoff.",
        content="Chair Powell noted progress on inflation and slower balance sheet runoff.",
        author=None,
        language="en",
        published_at="2026-12-01T14:00:00Z",
        fetched_at="2026-12-01T14:05:00Z",
        checked_at="2026-12-01T14:05:00Z",
        first_run_id="run_1",
        last_run_id="run_1",
        status=ArticleStatus.CLASSIFIED,
        filter_reason=None,
        retry_count=0,
        last_error=None,
        manual_reanalyze=False,
    )


def _valid_report_payload(article_id: int = 10) -> dict:
    return {
        "executive_summary": "FOMC giữ nguyên lãi suất và phát tín hiệu giảm tốc thu hẹp bảng cân đối kế toán.",
        "btc_overall_state": "Thiên hướng hỗ trợ nhờ kỳ vọng cải thiện thanh khoản USD.",
        "eth_overall_state": "Hưởng lợi gián tiếp từ khẩu vị rủi ro, chưa có catalyst riêng của mạng lưới.",
        "macro_factors": ["FOMC giữ lãi suất và giảm tốc QT."],
        "institutional_etf_stablecoin_flows": "Không có dữ liệu dòng tiền ETF/stablecoin định lượng trong lô tin này.",
        "onchain_derivatives_network": "Không có dữ liệu on-chain/phái sinh trong lô tin này.",
        "upcoming_catalysts": ["Biên bản họp FOMC và dữ liệu CPI kế tiếp."],
        "tier1_items": [
            {
                "article_id": article_id,
                "source_url": "https://coindesk.com/markets/btc-fomc",
                "tier": 1,
                "info_nature": "type_2_structural_trend",
                "title_summary_vi": "FOMC giữ nguyên lãi suất và phát tín hiệu nới lỏng tốc độ thu hẹp thanh khoản.",
                "key_facts": ["FOMC giữ lãi suất ổn định", "Giảm tốc thu hẹp bảng cân đối kế toán"],
                "tier_rationale": "Tác động trực tiếp đến thanh khoản toàn cầu và chi phí vốn của tài sản rủi ro.",
                "btc_impact": {
                    "direction": "Bullish",
                    "transmission_mechanism": "Giảm áp lực chi phí vốn và hỗ trợ thanh khoản USD cho BTC.",
                    "confidence": "Medium",
                    "evidence_basis": "Mixed",
                },
                "eth_impact": {
                    "direction": "Neutral/Mixed",
                    "transmission_mechanism": "Hưởng lợi chung từ khẩu vị rủi ro nhưng chưa có dữ liệu dòng vốn riêng cho ETH.",
                    "confidence": "Low",
                    "evidence_basis": "Inference",
                },
                "crowd_inference_chain": None,
                "structural_channel_and_horizon": "Chính sách tiền tệ và thanh khoản USD; khung tác động nhiều tuần đến quý.",
                "fact_vs_inference_note": "Dữ kiện: phát biểu FOMC; Suy luận: mức độ truyền dẫn sang giá BTC/ETH.",
                "uncertainty_and_unverified": "Chưa rõ lộ trình cắt giảm lãi suất cụ thể trong các kỳ họp tới.",
                "verification_status": "Verified",
            }
        ],
        "tier2_items": [],
        "tier3_items": [],
        "scenarios": {
            "bullish_case": {
                "title": "Thanh khoản nới lỏng dần",
                "description": "Lạm phát tiếp tục hạ nhiệt giúp kỳ vọng lãi suất giảm được củng cố.",
                "confirmation_signals": ["Lợi suất trái phiếu Mỹ giảm và dòng vốn tổ chức tăng."],
                "invalidation_conditions": ["CPI bật tăng trở lại buộc Fed quay lại giọng điệu diều hâu."],
                "supporting_article_ids": [article_id],
            },
            "base_case": {
                "title": "Tích lũy chờ dữ liệu lạm phát",
                "description": "Thị trường dao động hai chiều khi chờ số liệu CPI mới.",
                "confirmation_signals": ["Khối lượng ổn định, không xuất hiện cú sốc vĩ mô mới."],
                "invalidation_conditions": ["Bất ngờ lớn về lạm phát hoặc pháp lý."],
                "supporting_article_ids": [article_id],
            },
            "bearish_case": {
                "title": "Lạm phát dai dẳng trở lại",
                "description": "Lãi suất duy trì mức cao lâu hơn làm suy giảm khẩu vị rủi ro.",
                "confirmation_signals": ["Lợi suất tăng mạnh và DXY đi lên."],
                "invalidation_conditions": ["Dữ liệu việc làm và lạm phát hạ nhiệt nhanh."],
                "supporting_article_ids": [article_id],
            },
        },
        "uncertainties_and_data_gaps": ["Thiếu dữ liệu dòng tiền ETF và on-chain trong lô tin đầu vào."],
        "disclaimer": "Công cụ tổng hợp thông tin nghiên cứu, không phải tư vấn đầu tư.",
    }


def test_schema_validation_and_grounding_check() -> None:
    art = _sample_article(10)
    report = MarketIntelligenceReport.model_validate(_valid_report_payload(10))
    checked = validate_report_grounding(report, {10: art})
    assert checked.tier1_items[0].source_url == art.original_url

    # Unknown / hallucinated article_id must be rejected
    bad_payload = _valid_report_payload(999)
    bad_report = MarketIntelligenceReport.model_validate(bad_payload)
    with pytest.raises(SchemaGroundingError):
        validate_report_grounding(bad_report, {10: art})


def test_schema_rejects_invalid_direction() -> None:
    payload = _valid_report_payload(10)
    payload["tier1_items"][0]["btc_impact"]["direction"] = "Moonshot"
    with pytest.raises(ValidationError):
        MarketIntelligenceReport.model_validate(payload)


def test_gemini_analyzer_rejects_malformed_json_response() -> None:
    class BadJsonClient:
        class models:
            @staticmethod
            def generate_content(**kwargs):
                return SimpleNamespace(parsed=None, text="{not valid json")

    settings = Settings(gemini_api_key="AIzaSyFakeSecretKey123456", max_retries=0)
    analyzer = GeminiAnalyzer(settings=settings, client=BadJsonClient())
    art = _sample_article(10)
    clf = ClassificationRecord(
        article_id=10,
        run_id="run_1",
        engine="lightweight",
        model_name="lexicon",
        category="Macro",
        secondary_categories=[],
        sentiment_label="positive",
        sentiment_score=0.5,
        confidence=0.7,
        relevance_score=0.8,
        spam_score=0.0,
        assets_mentioned=["BTC", "MACRO"],
        created_at="2026-12-01T14:05:00Z",
    )

    with pytest.raises(GeminiAnalysisError) as exc_info:
        analyzer.analyze([(art, clf)])
    assert exc_info.value.error_code == "schema_validation_error"


def test_sanitize_secret_scrubs_api_keys() -> None:
    settings = Settings(gemini_api_key="SUPER_SECRET_GEMINI_KEY_999")
    scrubbed = sanitize_secret("Auth error with key SUPER_SECRET_GEMINI_KEY_999", settings)
    assert "SUPER_SECRET_GEMINI_KEY_999" not in scrubbed
    assert "***REDACTED***" in scrubbed
