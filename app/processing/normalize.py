"""URL normalization, text cleanup, language detection, and fingerprinting."""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# Common tracking / referral / social sharing query parameters stripped during URL canonicalization
TRACKING_QUERY_PARAMS = frozenset(
    {
        "fbclid",
        "gclid",
        "dclid",
        "msclkid",
        "twclid",
        "igshid",
        "mc_cid",
        "mc_eid",
        "ref",
        "ref_src",
        "ref_url",
        "referrer",
        "source",
        "src",
        "campaign",
        "s",
        "t",
        "share",
        "taid",
        "via",
        "si",
        "feature",
        "mkt_tok",
        "yclid",
        "vero_id",
        "hsctatracking",
        "_hsenc",
        "_hsmi",
        "guccounter",
        "guce_referrer",
        "guce_referrer_sig",
    }
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^\w\s]", re.UNICODE)
_VIETNAMESE_DIACRITIC_RE = re.compile(
    r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]",
    re.IGNORECASE,
)


def clean_text(text: str | None) -> str:
    """Strip HTML tags, unescape HTML entities, and normalize whitespace."""
    if not text:
        return ""
    unescaped = html.unescape(text)
    stripped = _HTML_TAG_RE.sub(" ", unescaped)
    normalized = unicodedata.normalize("NFKC", stripped)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def normalize_title(title: str | None) -> str:
    """Produce a canonical lowercase alphanumeric form of a headline for dedup."""
    cleaned = clean_text(title).lower()
    no_punct = _NON_ALNUM_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", no_punct).strip()


def normalize_url(url: str | None) -> str | None:
    """Canonicalize URL by removing tracking parameters, fragments, www., and trailing slashes."""
    if not url:
        return None
    raw = url.strip()
    if not raw:
        return None

    parts = urlsplit(raw)
    if not parts.netloc:
        return None

    scheme = parts.scheme.lower()
    if scheme == "http":
        scheme = "https"

    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]

    port = parts.port
    if port and not ((scheme == "https" and port == 443) or (scheme == "http" and port == 80)):
        netloc = f"{host}:{port}"
    else:
        netloc = host

    # Collapse redundant slashes and strip trailing slash (except root)
    path = re.sub(r"/{2,}", "/", parts.path or "/")
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    if path == "/":
        path = ""

    # Filter tracking params and sort remaining query params deterministically
    kept_params: list[tuple[str, str]] = []
    for key, value in parse_qsl(parts.query, keep_blank_values=False):
        lower_key = key.lower()
        if lower_key.startswith("utm_") or lower_key.startswith("ga_") or lower_key in TRACKING_QUERY_PARAMS:
            continue
        kept_params.append((key, value))
    kept_params.sort(key=lambda kv: (kv[0].lower(), kv[1]))
    query = urlencode(kept_params, doseq=True)

    return urlunsplit((scheme, netloc, path, query, ""))


def normalize_published_at(raw_value: str | None) -> str | None:
    """Convert RFC-2822 or ISO timestamps into canonical UTC ISO-8601 string."""
    if not raw_value:
        return None
    val = raw_value.strip()
    if not val:
        return None

    try:
        dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()
    except ValueError:
        pass

    try:
        dt = parsedate_to_datetime(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()
    except (TypeError, ValueError):
        return None


def detect_language(text: str) -> str:
    """Lightweight language detection for English, Vietnamese, or other."""
    sample = (text or "").strip()
    if not sample:
        return "unknown"
    if _VIETNAMESE_DIACRITIC_RE.search(sample):
        return "vi"
    ascii_letters = sum(1 for ch in sample if ch.isascii() and ch.isalpha())
    total_letters = sum(1 for ch in sample if ch.isalpha())
    if total_letters == 0:
        return "unknown"
    if ascii_letters / total_letters >= 0.85:
        return "en"
    return "other"


def sha256_hex(value: str) -> str:
    """Return lowercase SHA-256 hex digest."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def build_fingerprints(
    *,
    source_id: str,
    external_id: str | None,
    normalized_url: str | None,
    normalized_title: str,
    summary: str,
    published_at: str | None,
) -> dict[str, str | None]:
    """Compute multi-layer deduplication keys and fingerprints.

    Priority for primary `dedup_key`:
    1. `source_id + external_id` when the source supplies a stable external ID.
    2. Canonicalized URL hash when URL is available.
    3. Fallback hash of `source_id + normalized_title + published_date_bucket`.
    """
    ext = (external_id or "").strip()
    url_fp = sha256_hex(normalized_url) if normalized_url else None
    title_fp = sha256_hex(normalized_title)

    clean_summary_prefix = normalize_title(summary)[:240]
    content_seed = f"{normalized_title}|{clean_summary_prefix}".strip("|")
    content_fp = sha256_hex(content_seed) if content_seed else None

    pub_bucket = (published_at or "")[:10]  # YYYY-MM-DD when available
    if ext:
        dedup_key = f"ext:{source_id}:{sha256_hex(ext)[:32]}"
    elif url_fp:
        dedup_key = f"url:{url_fp[:40]}"
    else:
        fallback_seed = f"{source_id}|{normalized_title}|{pub_bucket}"
        dedup_key = f"title:{sha256_hex(fallback_seed)[:40]}"

    return {
        "dedup_key": dedup_key,
        "url_fingerprint": url_fp,
        "title_fingerprint": title_fp,
        "content_fingerprint": content_fp,
    }
