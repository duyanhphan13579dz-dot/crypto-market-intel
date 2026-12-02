"""Tests for RSS parsing, credential checks, unsupported connectors, and per-source error isolation."""

from __future__ import annotations

from datetime import datetime, timezone

import httpx

from app.config import Settings, SourceConfig
from app.ingestion.base import BaseConnector, ConnectorResult
from app.ingestion.cryptoquant import CryptoQuantConnector
from app.ingestion.manager import IngestionManager
from app.ingestion.rss import RssConnector, parse_rss_content
from app.ingestion.x_api import XApiConnector

SAMPLE_RSS_XML = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Sample Crypto Feed</title>
    <item>
      <guid>item-001</guid>
      <title>Fed Signals Potential Rate Cut Amid Cooling CPI Data</title>
      <link>https://example.com/fed-rate-cut?utm_source=rss</link>
      <description>&lt;p&gt;Federal Reserve officials noted easing inflation pressures.&lt;/p&gt;</description>
      <pubDate>{datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S +0000")}</pubDate>
    </item>
    <item>
      <guid>item-002</guid>
      <title>Ethereum Layer 2 Activity Reaches New Milestone</title>
      <link>https://example.com/eth-l2</link>
      <description>Arbitrum and Base transactions climbed steadily.</description>
      <pubDate>{datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S +0000")}</pubDate>
    </item>
  </channel>
</rss>
"""


class FailingConnector(BaseConnector):
    connector_type = "failing"

    def fetch(self, source: SourceConfig, settings: Settings) -> ConnectorResult:
        raise RuntimeError("Simulated network outage")


def test_parse_rss_content_extracts_clean_articles() -> None:
    source = SourceConfig(
        id="sample_rss",
        name="Sample RSS",
        connector="rss",
        url="https://example.com/rss",
        max_articles=10,
        lookback_hours=72,
    )
    articles = parse_rss_content(SAMPLE_RSS_XML, source)
    assert len(articles) == 2
    assert articles[0].external_id == "item-001"
    assert "<p>" not in articles[0].summary
    assert "Federal Reserve" in articles[0].summary


def test_ingestion_manager_isolates_source_failures() -> None:
    def _mock_handler(request: httpx.Request) -> httpx.Response:
        if "broken.example" in str(request.url):
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(200, text=SAMPLE_RSS_XML)

    mock_client = httpx.Client(transport=httpx.MockTransport(_mock_handler))
    rss_conn = RssConnector(http_client=mock_client)
    manager = IngestionManager(
        connectors={
            "rss": rss_conn,
            "failing": FailingConnector(),
            "x_api": XApiConnector(http_client=mock_client),
            "cryptoquant_api": CryptoQuantConnector(http_client=mock_client),
            "unsupported": IngestionManager().connectors["unsupported"],
        }
    )

    sources = [
        SourceConfig(id="bad_rss", name="Broken RSS", connector="rss", url="https://broken.example/rss", max_retries=0),
        SourceConfig(id="crash_src", name="Crash Source", connector="failing", url="https://crash.example"),
        SourceConfig(id="good_rss", name="Good RSS", connector="rss", url="https://good.example/rss", max_retries=0),
        SourceConfig(id="x_no_key", name="X API", connector="x_api", api_key_env="X_BEARER_TOKEN"),
        SourceConfig(id="cq_no_key", name="CryptoQuant", connector="cryptoquant_api", api_key_env="CRYPTOQUANT_API_KEY"),
        SourceConfig(id="folo", name="Folo.in", connector="unsupported"),
    ]
    settings = Settings(x_bearer_token="", cryptoquant_api_key="")

    articles, results = manager.fetch_all(sources, settings)
    mock_client.close()

    by_id = {r.source_id: r for r in results}
    assert by_id["bad_rss"].status == "error"
    assert by_id["crash_src"].status == "error"
    assert by_id["good_rss"].status == "ok"
    assert by_id["x_no_key"].status == "missing_credentials"
    assert by_id["cq_no_key"].status == "missing_credentials"
    assert by_id["folo"].status == "unsupported"
    # Good source still delivered its 2 articles despite 2 broken sources ahead of it
    assert len(articles) == 2
