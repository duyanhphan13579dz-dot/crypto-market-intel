"""Tests for URL normalization and multi-layer SQLite deduplication."""

from __future__ import annotations

from app.database.db import Database
from app.database.models import RawArticle
from app.database.repository import Repository
from app.processing.dedup import Deduplicator
from app.processing.normalize import normalize_url


def test_normalize_url_strips_tracking_and_canonicalizes() -> None:
    u1 = "http://www.CoinDesk.com/markets/2026/12/01/btc-etf/?utm_source=x&utm_medium=social&fbclid=abc#section"
    u2 = "https://coindesk.com/markets/2026/12/01/btc-etf"
    assert normalize_url(u1) == u2
    assert normalize_url(u2) == u2

    # Non-tracking query params are preserved and sorted deterministically
    u3 = "https://example.com/news?b=2&utm_campaign=launch&a=1&ref=twitter"
    assert normalize_url(u3) == "https://example.com/news?a=1&b=2"


def test_multi_layer_dedup_across_runs() -> None:
    db = Database(":memory:")
    repo = Repository(db)
    deduper = Deduplicator(repo)

    # First run inserts 2 distinct articles
    batch1 = [
        RawArticle(
            source_id="coindesk_rss",
            source_name="CoinDesk",
            source_type="rss",
            external_id="cd-1001",
            title="Spot Bitcoin ETF Sees Record Institutional Inflows",
            url="https://www.coindesk.com/markets/btc-etf-inflows/?utm_source=rss",
            summary="BlackRock and Fidelity Bitcoin ETFs recorded strong net inflows.",
            published_at="2026-12-01T10:00:00Z",
        ),
        RawArticle(
            source_id="theblock_rss",
            source_name="The Block",
            source_type="rss",
            external_id=None,
            title="Ethereum Pectra Upgrade Moves to Final Testnet",
            url="https://theblock.co/post/eth-pectra-testnet",
            summary="Core developers confirm timeline for Ethereum Pectra upgrade.",
            published_at="2026-12-01T11:00:00Z",
        ),
    ]
    res1 = deduper.process_batch(batch1, run_id="run_1")
    assert len(res1.new_articles) == 2
    assert res1.duplicate_count == 0

    # Second run:
    # 1) Same external_id
    # 2) Different external_id + tracking URL variant of article 2 -> caught by url_fingerprint
    # 3) Different source & URL, identical normalized title -> caught by title_fingerprint
    batch2 = [
        RawArticle(
            source_id="coindesk_rss",
            source_name="CoinDesk",
            source_type="rss",
            external_id="cd-1001",
            title="Spot Bitcoin ETF Sees Record Institutional Inflows (Updated)",
            url="https://www.coindesk.com/markets/btc-etf-inflows-updated",
            summary="Updated headline with same external ID.",
        ),
        RawArticle(
            source_id="theblock_rss",
            source_name="The Block",
            source_type="rss",
            external_id="tb-different-id",
            title="Ethereum Upgrade News",
            url="http://www.theblock.co/post/eth-pectra-testnet/?fbclid=xyz123&ref=x#top",
            summary="Same canonical URL with tracking query params.",
        ),
        RawArticle(
            source_id="cointelegraph_rss",
            source_name="Cointelegraph",
            source_type="rss",
            external_id="ct-999",
            title="Spot Bitcoin ETF Sees Record Institutional Inflows!",
            url="https://cointelegraph.com/syndicated/btc-etf-inflows",
            summary="Syndicated copy with same headline.",
        ),
    ]
    res2 = deduper.process_batch(batch2, run_id="run_2")
    assert len(res2.new_articles) == 0
    assert res2.duplicate_count == 3
    assert res2.duplicate_reasons.get("db_dedup_key", 0) == 1
    assert res2.duplicate_reasons.get("db_url_fingerprint", 0) == 1
    assert res2.duplicate_reasons.get("db_title_fingerprint", 0) == 1

    # Manual override allows re-including a specific article when requested by user
    first_id = res1.new_articles[0].id
    assert repo.mark_manual_reanalyze(first_id, True)
    res3 = deduper.process_batch([], run_id="run_3")
    assert [a.id for a in res3.reanalyze_articles] == [first_id]
    db.close()
