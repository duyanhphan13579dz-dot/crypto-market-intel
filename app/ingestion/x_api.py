"""Official X API v2 connector (authenticated, rate-limit compliant; no Nitter/scraping)."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from app.config import Settings, SourceConfig, sanitize_secret
from app.database.models import RawArticle
from app.ingestion.base import BaseConnector, ConnectorResult, http_get_with_retry, is_within_lookback
from app.processing.normalize import clean_text, normalize_published_at


class XApiConnector(BaseConnector):
    """Fetches posts via official X API v2 using X_BEARER_TOKEN."""

    connector_type = "x_api"

    def __init__(self, http_client: httpx.Client | None = None) -> None:
        self._http_client = http_client

    def _get_token(self, source: SourceConfig, settings: Settings) -> str:
        if source.api_key_env:
            val = os.getenv(source.api_key_env, "").strip()
            if val:
                return val
        return settings.x_bearer_token.strip()

    def _tweet_to_article(
        self,
        tweet: dict[str, Any],
        users_by_id: dict[str, dict[str, Any]],
        source: SourceConfig,
    ) -> RawArticle | None:
        tweet_id = str(tweet.get("id") or "").strip()
        text = clean_text(tweet.get("text", ""))
        if not tweet_id or not text:
            return None

        published_iso = normalize_published_at(tweet.get("created_at"))
        if not is_within_lookback(published_iso, source.lookback_hours):
            return None

        author_id = str(tweet.get("author_id") or "")
        user = users_by_id.get(author_id, {})
        username = user.get("username") or author_id or "x_user"
        url = f"https://x.com/{username}/status/{tweet_id}"

        headline = text if len(text) <= 140 else text[:137].rstrip() + "..."
        return RawArticle(
            source_id=source.id,
            source_name=f"{source.name} (@{username})",
            source_type=self.connector_type,
            title=headline,
            url=url,
            external_id=tweet_id,
            summary=text,
            content=text,
            author=f"@{username}",
            published_at=published_iso,
            raw_metadata={
                "group": source.group,
                "public_metrics": tweet.get("public_metrics", {}),
                "author_username": username,
            },
        )

    def fetch(self, source: SourceConfig, settings: Settings) -> ConnectorResult:
        started = time.perf_counter()
        token = self._get_token(source, settings)
        if not token:
            return ConnectorResult(
                source_id=source.id,
                source_name=source.name,
                connector=self.connector_type,
                status="missing_credentials",
                message=f"Missing {source.api_key_env or 'X_BEARER_TOKEN'} in .env; skipping X API source.",
            )

        base_url = (source.url or "https://api.x.com/2").rstrip("/")
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        opts = source.options or {}
        list_id = str(opts.get("list_id") or "").strip()
        usernames: list[str] = [str(u).lstrip("@").strip() for u in (opts.get("usernames") or []) if str(u).strip()]
        search_query = str(opts.get("search_query") or "").strip()

        max_results = max(10, min(source.max_articles, 100))
        common_params = {
            "max_results": max_results,
            "tweet.fields": "created_at,author_id,public_metrics,lang",
            "expansions": "author_id",
            "user.fields": "username,name",
        }

        articles: list[RawArticle] = []
        try:
            if list_id:
                resp = http_get_with_retry(
                    f"{base_url}/lists/{list_id}/tweets",
                    headers=headers,
                    params=common_params,
                    timeout_seconds=source.timeout_seconds,
                    max_retries=source.max_retries,
                    retry_backoff_seconds=source.retry_backoff_seconds,
                    client=self._http_client,
                    settings=settings,
                )
                payload = resp.json()
                users = {u["id"]: u for u in payload.get("includes", {}).get("users", []) if "id" in u}
                for tweet in payload.get("data", []):
                    art = self._tweet_to_article(tweet, users, source)
                    if art:
                        articles.append(art)
            elif usernames:
                per_user = max(5, min(20, max_results // max(1, len(usernames))))
                for idx, username in enumerate(usernames):
                    if idx > 0 and source.min_interval_seconds > 0:
                        time.sleep(source.min_interval_seconds)
                    user_resp = http_get_with_retry(
                        f"{base_url}/users/by/username/{username}",
                        headers=headers,
                        timeout_seconds=source.timeout_seconds,
                        max_retries=source.max_retries,
                        retry_backoff_seconds=source.retry_backoff_seconds,
                        client=self._http_client,
                        settings=settings,
                    )
                    user_data = user_resp.json().get("data") or {}
                    uid = user_data.get("id")
                    if not uid:
                        continue
                    tweets_resp = http_get_with_retry(
                        f"{base_url}/users/{uid}/tweets",
                        headers=headers,
                        params={
                            "max_results": per_user,
                            "exclude": "retweets,replies",
                            "tweet.fields": "created_at,author_id,public_metrics,lang",
                        },
                        timeout_seconds=source.timeout_seconds,
                        max_retries=source.max_retries,
                        retry_backoff_seconds=source.retry_backoff_seconds,
                        client=self._http_client,
                        settings=settings,
                    )
                    payload = tweets_resp.json()
                    users = {uid: {"id": uid, "username": username}}
                    for tweet in payload.get("data", []):
                        art = self._tweet_to_article(tweet, users, source)
                        if art:
                            articles.append(art)
            elif search_query:
                resp = http_get_with_retry(
                    f"{base_url}/tweets/search/recent",
                    headers=headers,
                    params={**common_params, "query": search_query},
                    timeout_seconds=source.timeout_seconds,
                    max_retries=source.max_retries,
                    retry_backoff_seconds=source.retry_backoff_seconds,
                    client=self._http_client,
                    settings=settings,
                )
                payload = resp.json()
                users = {u["id"]: u for u in payload.get("includes", {}).get("users", []) if "id" in u}
                for tweet in payload.get("data", []):
                    art = self._tweet_to_article(tweet, users, source)
                    if art:
                        articles.append(art)
            else:
                return ConnectorResult(
                    source_id=source.id,
                    source_name=source.name,
                    connector=self.connector_type,
                    status="error",
                    error="Configure list_id, usernames, or search_query under options in config/sources.yaml",
                )

            articles = articles[: source.max_articles]
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return ConnectorResult(
                source_id=source.id,
                source_name=source.name,
                connector=self.connector_type,
                status="ok",
                articles=articles,
                message=f"Fetched {len(articles)} posts via official X API v2",
                duration_ms=elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return ConnectorResult(
                source_id=source.id,
                source_name=source.name,
                connector=self.connector_type,
                status="error",
                error=sanitize_secret(str(exc), settings),
                duration_ms=elapsed_ms,
            )
