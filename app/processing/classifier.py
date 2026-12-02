"""Pluggable NLP preprocessing & classification adapter (lightweight, CryptoBERT, FinBERT, webhook, disabled)."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from typing import Any

import httpx

from app.config import Settings, sanitize_secret
from app.database.models import ArticleRecord, ClassificationRecord
from app.database.repository import utc_now_iso
from app.processing.filters import compute_relevance_score, compute_spam_score, detect_assets

logger = logging.getLogger(__name__)

VALID_CATEGORIES = (
    "Macro",
    "On-chain",
    "Regulation",
    "Market/ETF/Flows",
    "Derivatives",
    "Technology",
    "Security",
    "Rumor",
    "Other",
)

CATEGORY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Macro",
        re.compile(
            r"\b(fed|fomc|federal reserve|powell|cpi|pce|inflation|interest rate|rate cut|rate hike|"
            r"treasury|bond yield|dxy|dollar index|liquidity|recession|gdp|payroll|nfp|ecb|boj|tariff|"
            r"central bank|lãi suất|lạm phát|vĩ mô|thanh khoản)\b",
            re.I,
        ),
    ),
    (
        "Regulation",
        re.compile(
            r"\b(sec|cftc|doj|finCEN|mica|regulation|regulatory|lawsuit|subpoena|enforcement|congress|"
            r"senate|bill|license|ban|tax|compliance|sanction|stablecoin bill|pháp lý|quy định|cấm)\b",
            re.I,
        ),
    ),
    (
        "Market/ETF/Flows",
        re.compile(
            r"\b(etf|spot bitcoin|spot ether|blackrock|ibit|fidelity|fbtc|grayscale|gbtc|inflow|outflow|"
            r"institutional|treasury reserve|microstrategy|strategy|fund flow|aum|netflow|stablecoin mint|"
            r"dòng vốn|dòng tiền|quỹ etf)\b",
            re.I,
        ),
    ),
    (
        "On-chain",
        re.compile(
            r"\b(on-chain|onchain|whale|exchange reserve|exchange inflow|exchange outflow|miner|hashrate|"
            r"active addresses|tvl|staking|validator|utxo|mvrv|sopr|nupl|wallet transfer|cryptoquant|glassnode)\b",
            re.I,
        ),
    ),
    (
        "Derivatives",
        re.compile(
            r"\b(futures|perpetual|perp|funding rate|open interest|liquidation|short squeeze|long squeeze|"
            r"options|expiry|max pain|implied volatility|cme|deribit|basis trade|phái sinh|thanh lý)\b",
            re.I,
        ),
    ),
    (
        "Security",
        re.compile(
            r"\b(hack|hacked|exploit|breach|drained|vulnerability|rug pull|phishing|ransomware|stolen|"
            r"security incident|bridge attack|lỗ hổng|tấn công mạng|bị hack)\b",
            re.I,
        ),
    ),
    (
        "Technology",
        re.compile(
            r"\b(upgrade|hard fork|eip-\d+|bip-\d+|pectra|dencun|layer[- ]?2|rollup|zk[- ]?rollup|mainnet|"
            r"testnet|protocol|node|client|scaling|consensus|nâng cấp|công nghệ)\b",
            re.I,
        ),
    ),
    (
        "Rumor",
        re.compile(
            r"\b(rumor|rumour|unconfirmed|allegedly|speculation|leaked|sources say|reportedly|whisper|"
            r"tin đồn|chưa xác nhận|rò rỉ)\b",
            re.I,
        ),
    ),
)

POSITIVE_TERMS = re.compile(
    r"\b(surge|rally|inflow|approval|approved|adoption|record high|all-time high|breakout|rate cut|"
    r"dovish|easing|accumulation|bullish|launch|partnership|growth|expansion|upgrade|support|"
    r"tăng mạnh|dòng vốn vào|phê duyệt|tích cực|nới lỏng)\b",
    re.I,
)

NEGATIVE_TERMS = re.compile(
    r"\b(plunge|crash|drop|outflow|reject|rejected|lawsuit|sue|hack|exploit|ban|hawkish|rate hike|"
    r"tightening|liquidation|bankruptcy|insolvency|bearish|sell-off|selloff|warning|inflation rises|"
    r"sụt giảm|dòng vốn rút|bị kiện|bị hack|siết chặt|tiêu cực)\b",
    re.I,
)


def classify_categories(text: str) -> tuple[str, list[str]]:
    """Assign primary and secondary categories using weighted keyword matches."""
    scores: list[tuple[int, str]] = []
    for category, pattern in CATEGORY_RULES:
        hits = len(pattern.findall(text))
        if hits > 0:
            scores.append((hits, category))

    if not scores:
        return "Other", []

    scores.sort(key=lambda pair: pair[0], reverse=True)
    primary = scores[0][1]
    secondary = [cat for _, cat in scores[1:3]]
    return primary, secondary


def lexical_sentiment(text: str) -> tuple[str, float, float]:
    """Return (label, score in [-1, 1], confidence in [0, 1])."""
    pos = len(POSITIVE_TERMS.findall(text))
    neg = len(NEGATIVE_TERMS.findall(text))
    total = pos + neg
    if total == 0:
        return "neutral", 0.0, 0.45

    raw_score = (pos - neg) / total
    confidence = min(0.85, 0.50 + 0.08 * total)
    if raw_score > 0.15:
        label = "positive"
    elif raw_score < -0.15:
        label = "negative"
    else:
        label = "neutral"
    return label, round(raw_score, 3), round(confidence, 3)


def map_hf_sentiment_label(raw_label: str, raw_score: float) -> tuple[str, float]:
    """Normalize CryptoBERT/FinBERT/HuggingFace sentiment labels into unified schema."""
    normalized = (raw_label or "").strip().lower()
    score = max(0.0, min(1.0, float(raw_score)))
    if normalized in ("bullish", "positive", "pos", "label_2"):
        return "positive", round(score, 3)
    if normalized in ("bearish", "negative", "neg", "label_0"):
        return "negative", round(-score, 3)
    return "neutral", 0.0


class BaseNLPClassifier(ABC):
    """Pluggable NLP classification interface."""

    engine_name: str = "base"
    model_name: str = "base"

    @abstractmethod
    def classify(self, article: ArticleRecord, run_id: str) -> ClassificationRecord:
        """Classify a single article without modifying the downstream pipeline."""


class LightweightClassifier(BaseNLPClassifier):
    """Fast local heuristic/lexicon classifier with zero heavy model downloads."""

    engine_name = "lightweight"
    model_name = "crypto-macro-lexicon-v1"

    def classify(self, article: ArticleRecord, run_id: str) -> ClassificationRecord:
        combined = f"{article.title}. {article.summary}"
        assets = detect_assets(combined)
        spam_score, _ = compute_spam_score(article.title, article.summary)
        source_group = str(article.raw_metadata.get("group", "news"))
        relevance = compute_relevance_score(article.title, article.summary, assets, source_group=source_group)
        primary_cat, secondary_cats = classify_categories(combined)
        sent_label, sent_score, conf = lexical_sentiment(combined)

        return ClassificationRecord(
            article_id=article.id,
            run_id=run_id,
            engine=self.engine_name,
            model_name=self.model_name,
            category=primary_cat,
            secondary_categories=secondary_cats,
            sentiment_label=sent_label,
            sentiment_score=sent_score,
            confidence=conf,
            relevance_score=relevance,
            spam_score=spam_score,
            assets_mentioned=assets,
            created_at=utc_now_iso(),
        )


class HuggingFaceClassifier(BaseNLPClassifier):
    """Lazy-loaded Hugging Face sentiment adapter (CryptoBERT / FinBERT / custom model).

    Models are NEVER loaded at application startup; loading happens only on first
    classify() call and falls back cleanly to LightweightClassifier if torch/transformers
    are unavailable on a resource-constrained Windows PC.
    """

    DEFAULT_MODELS = {
        "cryptobert": "ElKulako/cryptobert",
        "finbert": "ProsusAI/finbert",
    }

    def __init__(self, engine: str, model_override: str = "") -> None:
        self.engine_name = engine
        self.model_name = model_override.strip() or self.DEFAULT_MODELS.get(engine, "ElKulako/cryptobert")
        self._hf_pipeline: Any = None
        self._load_failed: bool = False
        self._fallback = LightweightClassifier()

    def _ensure_loaded(self) -> Any:
        if self._hf_pipeline is not None or self._load_failed:
            return self._hf_pipeline
        try:
            from transformers import pipeline  # type: ignore[import-not-found]

            logger.info("Lazy-loading Hugging Face NLP model '%s'...", self.model_name)
            self._hf_pipeline = pipeline(
                "text-classification",
                model=self.model_name,
                tokenizer=self.model_name,
                truncation=True,
                max_length=256,
            )
        except Exception as exc:
            self._load_failed = True
            logger.warning(
                "Could not load Hugging Face model '%s' (%s). Falling back to lightweight NLP engine.",
                self.model_name,
                exc,
            )
        return self._hf_pipeline

    def classify(self, article: ArticleRecord, run_id: str) -> ClassificationRecord:
        base_record = self._fallback.classify(article, run_id)
        pipe = self._ensure_loaded()
        if pipe is None:
            base_record.engine = f"{self.engine_name}_fallback_lightweight"
            return base_record

        text = f"{article.title}. {article.summary}"[:600]
        try:
            output = pipe(text)
            first = output[0] if isinstance(output, list) and output else {}
            raw_label = str(first.get("label", "neutral"))
            raw_conf = float(first.get("score", 0.5))
            sent_label, sent_score = map_hf_sentiment_label(raw_label, raw_conf)

            base_record.engine = self.engine_name
            base_record.model_name = self.model_name
            base_record.sentiment_label = sent_label
            base_record.sentiment_score = sent_score
            base_record.confidence = round(max(0.0, min(1.0, raw_conf)), 3)
            return base_record
        except Exception as exc:
            logger.warning("HF inference failed for article %d: %s; keeping lightweight result.", article.id, exc)
            base_record.engine = f"{self.engine_name}_fallback_lightweight"
            return base_record


class WebhookClassifier(BaseNLPClassifier):
    """External HTTP webhook classifier adapter."""

    engine_name = "webhook"

    def __init__(self, settings: Settings, http_client: httpx.Client | None = None) -> None:
        self.url = settings.classifier_webhook_url
        self.token = settings.classifier_webhook_token
        self.timeout = settings.request_timeout_seconds
        self.settings = settings
        self.model_name = self.url or "webhook-unconfigured"
        self._http_client = http_client
        self._fallback = LightweightClassifier()

    def classify(self, article: ArticleRecord, run_id: str) -> ClassificationRecord:
        base_record = self._fallback.classify(article, run_id)
        if not self.url:
            base_record.engine = "webhook_fallback_lightweight"
            return base_record

        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        payload = {
            "article_id": article.id,
            "title": article.title,
            "summary": article.summary,
            "language": article.language,
            "source_id": article.source_id,
        }
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=httpx.Timeout(self.timeout))
        try:
            resp = client.post(self.url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            category = str(data.get("category", base_record.category))
            if category not in VALID_CATEGORIES:
                category = base_record.category
            sent_label = str(data.get("sentiment_label", base_record.sentiment_label)).lower()
            if sent_label not in ("positive", "negative", "neutral"):
                sent_label = base_record.sentiment_label

            base_record.engine = self.engine_name
            base_record.model_name = str(data.get("model_name", self.url))
            base_record.category = category
            base_record.sentiment_label = sent_label
            base_record.sentiment_score = float(data.get("sentiment_score", base_record.sentiment_score))
            base_record.confidence = float(data.get("confidence", base_record.confidence))
            if "spam_score" in data:
                base_record.spam_score = float(data["spam_score"])
            if "relevance_score" in data:
                base_record.relevance_score = float(data["relevance_score"])
            return base_record
        except Exception as exc:
            logger.warning(
                "Webhook classifier failed (%s); falling back to lightweight engine.",
                sanitize_secret(str(exc), self.settings),
            )
            base_record.engine = "webhook_fallback_lightweight"
            return base_record
        finally:
            if owns_client:
                client.close()


class DisabledClassifier(BaseNLPClassifier):
    """Minimal pass-through when user disables NLP engine to save resources."""

    engine_name = "disabled"
    model_name = "none"

    def classify(self, article: ArticleRecord, run_id: str) -> ClassificationRecord:
        combined = f"{article.title}. {article.summary}"
        assets = detect_assets(combined)
        spam_score, _ = compute_spam_score(article.title, article.summary)
        relevance = compute_relevance_score(article.title, article.summary, assets)
        return ClassificationRecord(
            article_id=article.id,
            run_id=run_id,
            engine=self.engine_name,
            model_name=self.model_name,
            category="Other",
            secondary_categories=[],
            sentiment_label="neutral",
            sentiment_score=0.0,
            confidence=0.0,
            relevance_score=relevance,
            spam_score=spam_score,
            assets_mentioned=assets,
            created_at=utc_now_iso(),
        )


def build_classifier(settings: Settings) -> BaseNLPClassifier:
    """Instantiate configured NLP adapter without downloading models eagerly."""
    engine = (settings.nlp_engine or "lightweight").strip().lower()
    if engine in ("cryptobert", "finbert", "huggingface"):
        return HuggingFaceClassifier(engine=engine, model_override=settings.nlp_model)
    if engine == "webhook":
        return WebhookClassifier(settings=settings)
    if engine in ("disabled", "none", "off"):
        return DisabledClassifier()
    return LightweightClassifier()
