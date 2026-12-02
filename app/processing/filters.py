"""Spam/promo filtering and BTC/ETH/Macro relevance prioritization."""

from __future__ import annotations

import re

from app.database.models import ArticleRecord, ClassificationRecord

SPAM_PATTERNS: tuple[tuple[re.Pattern[str], float, str], ...] = (
    (re.compile(r"\b(sponsored|press release|paid post|partner content|advertisement)\b", re.I), 0.75, "sponsored_content"),
    (re.compile(r"\b(airdrop|claim free|giveaway|promo code|referral code|sign[- ]?up bonus|100x gem|1000x)\b", re.I), 0.85, "promo_airdrop"),
    (re.compile(r"\b(presale|ico live|buy now before|next dogecoin|meme coin presale)\b", re.I), 0.80, "presale_hype"),
    (re.compile(r"\b(price prediction \d{4}|can .+ reach \$\d+)\b", re.I), 0.65, "clickbait_prediction"),
    (re.compile(r"\b(casino|gambling|betting bonus|slot game)\b", re.I), 0.90, "gambling_spam"),
    (re.compile(r"(tặng coin miễn phí|kèo x100|đăng ký nhận thưởng|bài tài trợ|quảng cáo)", re.I), 0.85, "vi_promo_spam"),
)

ASSET_PATTERNS: dict[str, re.Pattern[str]] = {
    "BTC": re.compile(r"\b(btc|bitcoin|satoshi|lightning network|spot bitcoin etf|bitcoin etf)\b", re.I),
    "ETH": re.compile(r"\b(eth|ethereum|ether|vitalik|eip-\d+|l2|layer[- ]?2|arbitrum|optimism|base|staking eth)\b", re.I),
    "STABLECOIN": re.compile(r"\b(usdt|usdc|tether|circle|stablecoin|dai|pyusd)\b", re.I),
    "MACRO": re.compile(
        r"\b(fed|fomc|federal reserve|powell|cpi|pce|inflation|interest rate|rate cut|rate hike|"
        r"treasury|yield|dxy|dollar index|liquidity|recession|payroll|nfp|ecb|boj|tariff|gdp|"
        r"lãi suất|lạm phát|cục dự trữ liên bang|thanh khoản|vĩ mô)\b",
        re.I,
    ),
    "SOL": re.compile(r"\b(sol|solana)\b", re.I),
    "XRP": re.compile(r"\b(xrp|ripple)\b", re.I),
}

HIGH_SIGNAL_KEYWORDS = re.compile(
    r"\b(etf|blackrock|fidelity|sec|cftc|doj|fomc|cpi|pce|powell|federal reserve|rate cut|rate hike|"
    r"liquidity|inflow|outflow|liquidation|open interest|funding rate|exchange reserve|whale|hack|exploit|"
    r"bankruptcy|sanction|stablecoin supply|treasury yield|halving|upgrade|hard fork|pectra|dencun)\b",
    re.I,
)


def detect_assets(text: str) -> list[str]:
    """Extract key assets/themes mentioned in an article."""
    found: list[str] = []
    for asset, pattern in ASSET_PATTERNS.items():
        if pattern.search(text):
            found.append(asset)
    return found


def compute_spam_score(title: str, summary: str) -> tuple[float, list[str]]:
    """Return spam probability in [0, 1] and matched spam reasons."""
    combined = f"{title}\n{summary}"
    score = 0.0
    reasons: list[str] = []

    for pattern, weight, label in SPAM_PATTERNS:
        if pattern.search(combined):
            score = max(score, weight)
            reasons.append(label)

    # Excessively shouty or emoji/punctuation heavy titles
    letters = [c for c in title if c.isalpha()]
    if len(letters) >= 12:
        upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
        if upper_ratio > 0.78:
            score = min(1.0, score + 0.25)
            reasons.append("excessive_caps")

    if len(title.strip()) < 12:
        score = min(1.0, score + 0.35)
        reasons.append("too_short")

    return round(min(1.0, score), 3), reasons


def compute_relevance_score(
    title: str,
    summary: str,
    assets: list[str],
    source_group: str = "news",
) -> float:
    """Compute relevance in [0, 1] prioritizing BTC, ETH, and Macro market drivers."""
    combined = f"{title}\n{summary}"
    score = 0.15

    if "BTC" in assets:
        score += 0.35
    if "ETH" in assets:
        score += 0.30
    if "MACRO" in assets or source_group == "macro":
        score += 0.30
    if "STABLECOIN" in assets:
        score += 0.15

    signal_hits = len(HIGH_SIGNAL_KEYWORDS.findall(combined))
    score += min(0.30, signal_hits * 0.08)

    return round(min(1.0, score), 3)


def should_filter_article(
    classification: ClassificationRecord,
    *,
    spam_threshold: float,
    min_relevance_score: float,
) -> tuple[bool, str | None]:
    """Decide whether an article should be filtered out prior to Gemini analysis."""
    if classification.spam_score >= spam_threshold:
        return True, f"spam_score={classification.spam_score:.2f} >= {spam_threshold:.2f}"
    if classification.relevance_score < min_relevance_score:
        return True, f"relevance_score={classification.relevance_score:.2f} < {min_relevance_score:.2f}"
    return False, None


def prioritize_for_gemini(
    items: list[tuple[ArticleRecord, ClassificationRecord]],
    max_articles: int,
) -> tuple[list[tuple[ArticleRecord, ClassificationRecord]], list[tuple[ArticleRecord, ClassificationRecord]]]:
    """Select the highest-priority articles for Gemini within batch cap.

    Returns (selected, deferred_or_overflow).
    """

    def _sort_key(pair: tuple[ArticleRecord, ClassificationRecord]) -> tuple[float, int, str]:
        article, clf = pair
        btc_eth_macro_bonus = 1 if any(a in clf.assets_mentioned for a in ("BTC", "ETH", "MACRO")) else 0
        pub = article.published_at or article.fetched_at
        return (clf.relevance_score, btc_eth_macro_bonus, pub)

    ranked = sorted(items, key=_sort_key, reverse=True)
    return ranked[:max_articles], ranked[max_articles:]
