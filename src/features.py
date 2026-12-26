"""URL and domain-based feature extraction pipeline for phishing detection.

Extracts 18 numeric features commonly used in lexical URL phishing classifiers,
with no live network calls so inference stays fast, safe, and deterministic.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from typing import Dict, Iterable, List
from urllib.parse import urlparse

FEATURE_NAMES: List[str] = [
    "url_length",
    "hostname_length",
    "path_length",
    "num_dots",
    "num_hyphens",
    "num_underscores",
    "num_slashes",
    "num_digits",
    "digit_ratio",
    "num_special_chars",
    "has_ip_address",
    "has_at_symbol",
    "uses_https",
    "subdomain_count",
    "is_shortener",
    "suspicious_keyword_count",
    "suspicious_tld",
    "shannon_entropy",
]

SHORTENER_DOMAINS = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "cutt.ly",
        "rb.gy",
        "shorturl.at",
        "tiny.cc",
    }
)

SUSPICIOUS_KEYWORDS = (
    "login",
    "signin",
    "verify",
    "verification",
    "update",
    "secure",
    "security",
    "account",
    "banking",
    "bank",
    "password",
    "passwd",
    "confirm",
    "wallet",
    "paypal",
    "support",
    "suspended",
    "unlock",
    "refund",
    "invoice",
    "webscr",
    "billing",
    "bonus",
    "claim",
)

SUSPICIOUS_TLDS = frozenset(
    {
        "tk",
        "ml",
        "ga",
        "cf",
        "gq",
        "xyz",
        "top",
        "click",
        "zip",
        "work",
        "support",
        "buzz",
        "info",
        "loan",
        "monster",
        "rest",
        "cam",
        "icu",
        "site",
        "online",
    }
)

MULTI_PART_TLDS = frozenset(
    {
        "co.in",
        "co.uk",
        "org.uk",
        "ac.in",
        "gov.in",
        "net.in",
        "com.au",
        "co.jp",
        "com.br",
    }
)

SPECIAL_CHARS_PATTERN = re.compile(r"[@?=&%~+;]")


def normalize_url(raw_url: str) -> str:
    """Trim whitespace and add a default scheme when omitted."""
    if not isinstance(raw_url, str):
        raise ValueError("URL must be a string.")
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("URL cannot be empty.")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", cleaned):
        cleaned = "http://" + cleaned
    return cleaned


def _is_ip_address(hostname: str) -> bool:
    if not hostname:
        return False
    host = hostname.strip("[]")
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return round(
        -sum((count / length) * math.log2(count / length) for count in counts.values()),
        4,
    )


def _count_subdomains(hostname: str) -> int:
    if not hostname or _is_ip_address(hostname):
        return 0
    parts = [part for part in hostname.lower().split(".") if part]
    if len(parts) <= 2:
        return 0
    last_two = ".".join(parts[-2:])
    if last_two in MULTI_PART_TLDS:
        return max(0, len(parts) - 3)
    return max(0, len(parts) - 2)


def _extract_tld(hostname: str) -> str:
    if not hostname or _is_ip_address(hostname) or "." not in hostname:
        return ""
    return hostname.rsplit(".", 1)[-1].lower()


def extract_features(raw_url: str) -> Dict[str, float]:
    """Extract all 18 lexical and domain-based features from a single URL."""
    url = normalize_url(raw_url)
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    lower_url = url.lower()

    url_length = len(url)
    num_digits = sum(ch.isdigit() for ch in (hostname + path + query))
    tld = _extract_tld(hostname)
    keyword_hits = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower_url)

    return {
        "url_length": float(url_length),
        "hostname_length": float(len(hostname)),
        "path_length": float(len(path)),
        "num_dots": float(hostname.count(".")),
        "num_hyphens": float(hostname.count("-")),
        "num_underscores": float(url.count("_")),
        "num_slashes": float(path.count("/")),
        "num_digits": float(num_digits),
        "digit_ratio": round(num_digits / max(url_length, 1), 4),
        "num_special_chars": float(len(SPECIAL_CHARS_PATTERN.findall(url))),
        "has_ip_address": 1.0 if _is_ip_address(hostname) else 0.0,
        "has_at_symbol": 1.0 if "@" in url else 0.0,
        "uses_https": 1.0 if parsed.scheme.lower() == "https" else 0.0,
        "subdomain_count": float(_count_subdomains(hostname)),
        "is_shortener": 1.0 if hostname in SHORTENER_DOMAINS else 0.0,
        "suspicious_keyword_count": float(keyword_hits),
        "suspicious_tld": 1.0 if tld in SUSPICIOUS_TLDS else 0.0,
        "shannon_entropy": _shannon_entropy(hostname),
    }


def extract_feature_matrix(urls: Iterable[str]) -> List[List[float]]:
    """Extract ordered feature vectors matching FEATURE_NAMES for a batch of URLs."""
    rows: List[List[float]] = []
    for url in urls:
        feat = extract_features(url)
        rows.append([feat[name] for name in FEATURE_NAMES])
    return rows


def explain_risk_signals(features: Dict[str, float]) -> List[str]:
    """Return human-readable risk signals derived from extracted URL features."""
    signals: List[str] = []
    if features["has_ip_address"]:
        signals.append("Uses a raw IP address instead of a registered domain name.")
    if features["has_at_symbol"]:
        signals.append("Contains '@' symbol, which can disguise the true destination host.")
    if not features["uses_https"]:
        signals.append("Does not use HTTPS encryption.")
    if features["is_shortener"]:
        signals.append("Uses a URL shortening service that hides the target URL.")
    if features["suspicious_tld"]:
        signals.append("Uses a top-level domain frequently abused in phishing campaigns.")
    if features["suspicious_keyword_count"] >= 1:
        count = int(features["suspicious_keyword_count"])
        signals.append(f"Contains {count} high-risk keyword(s) common in credential lures.")
    if features["subdomain_count"] >= 2:
        signals.append("Uses excessive subdomains to imitate a trusted brand.")
    if features["num_hyphens"] >= 2:
        signals.append("Contains multiple hyphens in the hostname.")
    if features["url_length"] >= 75:
        signals.append("Unusually long URL length (75+ characters).")
    if features["shannon_entropy"] >= 3.7:
        signals.append("High hostname entropy (looks randomized or obfuscated).")
    if features["digit_ratio"] >= 0.15:
        signals.append("Elevated proportion of numeric digits in the URL.")
    return signals
