"""End-to-end integration tests for shared pipeline (CLI/Web), dedup non-reanalysis, error handling, and FastAPI UI."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.analysis.gemini import AnalysisResult, BaseAnalyzer, GeminiAnalysisError, MockGeminiAnalyzer
from app.config import Settings, SourceConfig
from app.database.db import Database
from app.database.models import ArticleStatus, ScanRunStatus
from app.ingestion.manager import IngestionManager
from app.ingestion.rss import RssConnector
from app.main import create_app
from app.reporting.service import IntelligenceService


def _build_rss_xml(tracking_suffix: str = "") -> str:
    now_str = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S +0000")
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Mock Crypto News</title>
    <item>
      <guid>article-btc-1</guid>
      <title>BlackRock Spot Bitcoin ETF Records Strong Net Inflows</title>
      <link>https://coindesk.com/markets/btc-etf-inflows{tracking_suffix}</link>
      <description>Institutional Bitcoin ETF demand rose sharply while macro yields eased.</description>
      <pubDate>{now_str}</pubDate>
    </item>
    <item>
      <guid>article-eth-2</guid>
      <title>Ethereum Staking Validators Rise Ahead of Network Upgrade</title>
      <link>https://theblock.co/post/eth-staking-upgrade{tracking_suffix}</link>
      <description>ETH staking participation increased alongside Layer 2 fee reductions.</description>
      <pubDate>{now_str}</pubDate>
    </item>
    <item>
      <guid>article-spam-3</guid>
      <title>SPONSORED: Claim Free 1000x Presale Airdrop Promo Code!</title>
      <link>https://spam.example/airdrop{tracking_suffix}</link>
      <description>Sign up bonus and casino giveaway.</description>
      <pubDate>{now_str}</pubDate>
    </item>
  </channel>
</rss>
"""


class CountingMockAnalyzer(BaseAnalyzer):
    """Wraps MockGeminiAnalyzer while counting calls to prove duplicates never hit Gemini."""

    def __init__(self, should_fail: bool = False) -> None:
        self.calls = 0
        self.should_fail = should_fail
        self._inner = MockGeminiAnalyzer()

    def analyze(self, items) -> AnalysisResult:
        self.calls += 1
        if self.should_fail:
            raise GeminiAnalysisError("Quota exceeded (429)", error_code="quota_exceeded")
        return self._inner.analyze(items)


def _make_service(
    tmp_path: Path,
    rss_xml: str,
    analyzer: BaseAnalyzer,
    *,
    gemini_api_key: str = "TEST_KEY_SHOULD_STAY_HIDDEN",
) -> IntelligenceService:
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=rss_xml)

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    manager = IngestionManager(connectors={"rss": RssConnector(http_client=client)})
    settings = Settings(
        gemini_api_key=gemini_api_key,
        gemini_model="gemini-2.5-flash",
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        reports_dir=tmp_path / "reports",
        nlp_engine="lightweight",
    )
    sources = [
        SourceConfig(
            id="mock_coindesk",
            name="Mock CoinDesk",
            connector="rss",
            enabled=True,
            url="https://mock.local/rss",
            max_retries=0,
            min_interval_seconds=0.0,
        )
    ]
    return IntelligenceService(
        settings=settings,
        db=Database(settings.sqlite_path),
        ingestion_manager=manager,
        analyzer=analyzer,
        sources_override=sources,
    )


def test_second_scan_skips_duplicates_and_never_recalls_gemini(tmp_path: Path) -> None:
    analyzer = CountingMockAnalyzer()
    service = _make_service(tmp_path, _build_rss_xml(""), analyzer)

    # First scan: 3 fetched (2 valid + 1 spam filtered), 2 sent to analyzer
    out1 = service.run_scan(trigger_source="cli")
    assert out1.run.status == ScanRunStatus.COMPLETED
    assert out1.run.articles_fetched == 3
    assert out1.run.articles_new == 3
    assert out1.run.articles_filtered == 1
    assert out1.run.articles_analyzed == 2
    assert out1.report is not None
    assert Path(out1.report.markdown_path or "").exists()
    assert analyzer.calls == 1

    # Second scan with tracking query params on same URLs: 0 new, analyzer NOT called again!
    service2 = _make_service(tmp_path, _build_rss_xml("?utm_source=x&fbclid=123"), analyzer)
    out2 = service2.run_scan(trigger_source="cli")
    assert out2.run.status == ScanRunStatus.NO_NEW_ARTICLES
    assert out2.run.articles_new == 0
    assert out2.run.articles_duplicate == 3
    assert out2.report is None
    assert analyzer.calls == 1  # Strictly untouched!


def test_gemini_failure_preserves_articles_and_creates_no_fake_report(tmp_path: Path) -> None:
    failing_analyzer = CountingMockAnalyzer(should_fail=True)
    service = _make_service(tmp_path, _build_rss_xml(""), failing_analyzer)

    outcome = service.run_scan(trigger_source="cli")
    assert outcome.run.status == ScanRunStatus.FAILED
    assert outcome.report is None
    assert outcome.error_message and "Quota exceeded" in outcome.error_message
    assert outcome.run.articles_new == 3
    assert outcome.run.articles_failed == 2

    # Verify articles were preserved in SQLite with explicit failed status (not analyzed!)
    failed_articles = service.repo.list_articles(status=ArticleStatus.FAILED)
    assert len(failed_articles) == 2
    assert all(a["retry_count"] == 1 for a in failed_articles)

    # Now simulate recovery when user explicitly runs with retry_failed=True
    recovered_analyzer = CountingMockAnalyzer(should_fail=False)
    service_retry = _make_service(tmp_path, _build_rss_xml(""), recovered_analyzer)
    out_retry = service_retry.run_scan(trigger_source="cli", retry_failed=True)
    assert out_retry.run.status == ScanRunStatus.COMPLETED
    assert out_retry.report is not None
    assert out_retry.run.articles_analyzed == 2


def test_dry_run_never_calls_gemini(tmp_path: Path) -> None:
    analyzer = CountingMockAnalyzer()
    service = _make_service(tmp_path, _build_rss_xml(""), analyzer)

    out = service.run_scan(trigger_source="cli", dry_run=True)
    assert out.run.status == ScanRunStatus.DRY_RUN_DONE
    assert out.eligible_count == 2
    assert out.report is None
    assert analyzer.calls == 0


def test_web_app_routes_render_and_never_expose_api_key(tmp_path: Path) -> None:
    secret_key = "AIzaSy_DO_NOT_LEAK_THIS_KEY_987654"
    analyzer = CountingMockAnalyzer()
    service = _make_service(tmp_path, _build_rss_xml(""), analyzer, gemini_api_key=secret_key)

    # Run one scan first so report & history exist
    out = service.run_scan(trigger_source="cli")
    assert out.report is not None

    # Recreate FastAPI app from same SQLite DB (simulating restart persistence)
    app = create_app(settings=service.settings, service=service)
    client = TestClient(app)

    for path in (
        "/",
        "/reports",
        f"/reports/{out.run.id}",
        f"/reports/{out.run.id}?tier=1&asset=BTC",
        "/history",
        "/articles",
        "/config",
    ):
        resp = client.get(path)
        assert resp.status_code == 200, f"Failed on {path}"
        assert secret_key not in resp.text, f"Secret leaked on {path}!"

    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["has_gemini_key"] is True

    # Check article detail page
    articles = service.repo.list_articles()
    detail_resp = client.get(f"/articles/{articles[0]['id']}")
    assert detail_resp.status_code == 200
    assert secret_key not in detail_resp.text


def test_cli_unified_start_parser() -> None:
    from app.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["start", "--scan", "--port", "8088", "--no-browser"])
    assert args.command == "start"
    assert args.scan is True
    assert args.port == 8088
    assert args.no_browser is True
