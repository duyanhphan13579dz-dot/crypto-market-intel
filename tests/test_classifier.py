"""Tests for pluggable NLP classifier adapters and spam/relevance filtering."""

from __future__ import annotations

from app.config import Settings
from app.database.models import ArticleRecord, ArticleStatus
from app.processing.classifier import (
    DisabledClassifier,
    LightweightClassifier,
    VALID_CATEGORIES,
    build_classifier,
    map_hf_sentiment_label,
)
from app.processing.filters import should_filter_article


def _make_article(title: str, summary: str = "", article_id: int = 1) -> ArticleRecord:
    return ArticleRecord(
        id=article_id,
        source_id="test_rss",
        source_name="Test RSS",
        source_type="rss",
        external_id=f"ext-{article_id}",
        dedup_key=f"ext:test:{article_id}",
        url_fingerprint="fp-url",
        title_fingerprint="fp-title",
        content_fingerprint="fp-content",
        original_url="https://example.com/a",
        normalized_url="https://example.com/a",
        title=title,
        normalized_title=title.lower(),
        summary=summary,
        content=summary,
        author=None,
        language="en",
        published_at="2026-12-01T10:00:00Z",
        fetched_at="2026-12-01T10:05:00Z",
        checked_at="2026-12-01T10:05:00Z",
        first_run_id="run_test",
        last_run_id="run_test",
        status=ArticleStatus.CHECKED,
        filter_reason=None,
        retry_count=0,
        last_error=None,
        manual_reanalyze=False,
        raw_metadata={"group": "news"},
    )


def test_lightweight_classifier_categories_and_assets() -> None:
    clf = LightweightClassifier()

    macro_art = _make_article(
        "Federal Reserve Powell signals rate cut as CPI inflation cools",
        "Lower treasury yields boosted Bitcoin and Ethereum risk appetite.",
        article_id=1,
    )
    res_macro = clf.classify(macro_art, "run_1")
    assert res_macro.category == "Macro"
    assert res_macro.category in VALID_CATEGORIES
    assert "BTC" in res_macro.assets_mentioned
    assert "ETH" in res_macro.assets_mentioned
    assert "MACRO" in res_macro.assets_mentioned
    assert res_macro.relevance_score >= 0.7

    etf_art = _make_article(
        "BlackRock Spot Bitcoin ETF sees $500M daily net inflow",
        "Institutional demand for IBIT surged to a monthly high.",
        article_id=2,
    )
    res_etf = clf.classify(etf_art, "run_1")
    assert res_etf.category == "Market/ETF/Flows"
    assert res_etf.sentiment_label == "positive"

    spam_art = _make_article(
        "SPONSORED: Claim Free 1000x Meme Coin Presale Airdrop Now!",
        "Use referral code for sign up bonus in our crypto casino.",
        article_id=3,
    )
    res_spam = clf.classify(spam_art, "run_1")
    is_filtered, reason = should_filter_article(res_spam, spam_threshold=0.70, min_relevance_score=0.10)
    assert is_filtered is True
    assert reason and "spam_score" in reason


def test_hf_label_mapping_and_factory() -> None:
    assert map_hf_sentiment_label("Bullish", 0.91) == ("positive", 0.91)
    assert map_hf_sentiment_label("Bearish", 0.84) == ("negative", -0.84)
    assert map_hf_sentiment_label("Neutral", 0.77) == ("neutral", 0.0)

    disabled = build_classifier(Settings(nlp_engine="disabled"))
    assert isinstance(disabled, DisabledClassifier)
    rec = disabled.classify(_make_article("Bitcoin network update"), "run_1")
    assert rec.category == "Other"
    assert rec.engine == "disabled"
