"""Generate a reproducible synthetic URL dataset for phishing classification demos.

This allows the entire training, evaluation, and testing pipeline to run offline
out of the box. To train on real-world public feeds (e.g., UCI Phishing Websites,
PhishTank, OpenPhish, or Tranco), pass your CSV via:
    python src/train.py --data path/to/your_urls.csv
Expected CSV columns: ``url`` and ``label`` (0 = legitimate, 1 = phishing).
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import List, Tuple

LEGIT_DOMAINS = [
    "github.com",
    "microsoft.com",
    "google.com",
    "wikipedia.org",
    "python.org",
    "stackoverflow.com",
    "linkedin.com",
    "amazon.in",
    "flipkart.com",
    "bbc.com",
    "reuters.com",
    "mozilla.org",
    "cloudflare.com",
    "docs.python.org",
    "developer.mozilla.org",
    "wipro.com",
    "isro.gov.in",
    "nptel.ac.in",
    "coursera.org",
    "kaggle.com",
    "medium.com",
    "nytimes.com",
    "adobe.com",
    "apple.com",
    "npmjs.com",
    "pypi.org",
    "oracle.com",
    "ibm.com",
    "stripe.com",
    "digitalocean.com",
]

LEGIT_PATHS = [
    "",
    "/",
    "/about",
    "/docs/getting-started",
    "/pricing",
    "/blog/engineering-updates",
    "/products/analytics",
    "/help/articles/1024",
    "/en-US/docs/Web/JavaScript",
    "/projects/data-pipeline",
    "/search?q=sql+optimization",
    "/users/profile",
    "/releases/2026",
    "/contact",
    "/courses/machine-learning",
    "/in/en/careers",
    "/news/technology/ai-trends",
    "/guides/python-pandas",
    "/support/faq",
    "/account/login",  # Realistic hard negative: legit site with login path
    "/security/overview",  # Hard negative: legit security documentation
    "/verify/email-help",  # Hard negative
]

TARGET_BRANDS = [
    "paypal",
    "amazon",
    "microsoft",
    "apple",
    "google",
    "hdfc",
    "sbi",
    "icici",
    "linkedin",
    "netflix",
    "chase",
    "wellsfargo",
    "instagram",
    "facebook",
    "outlook",
]

PHISH_WORDS = [
    "secure",
    "verify",
    "login",
    "signin",
    "update",
    "account",
    "banking",
    "confirm",
    "unlock",
    "support",
    "suspended",
    "billing",
    "wallet",
    "password",
    "refund",
    "invoice",
]

PHISH_TLDS = ["tk", "xyz", "top", "click", "ml", "ga", "cf", "gq", "info", "online", "site", "buzz", "zip", "support", "icu"]
COMMON_TLDS = ["com", "net", "org", "co"]
SHORTENERS = ["bit.ly", "tinyurl.com", "t.co", "is.gd", "rb.gy", "cutt.ly"]


def _rand_token(rng: random.Random, min_len: int = 6, max_len: int = 12) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(min_len, max_len)))


def _make_legit_url(rng: random.Random) -> str:
    domain = rng.choice(LEGIT_DOMAINS)
    path = rng.choice(LEGIT_PATHS)
    # Realistic mix of HTTPS and occasional HTTP, TLDs, shorteners, and marketing query strings
    scheme = "https" if rng.random() < 0.80 else "http"
    roll = rng.random()
    if roll < 0.14:
        domain = f"{rng.choice(['news', 'tech', 'open', 'cloud', 'help'])}-{rng.choice(['hub', 'portal', 'notes', 'lab', 'center'])}.{rng.choice(COMMON_TLDS + ['info', 'online', 'site'])}"
    elif roll < 0.20:
        # Legitimate brand campaign shared via shortener
        return f"https://{rng.choice(SHORTENERS)}/{_rand_token(rng, 6, 8)}"
    elif roll < 0.26:
        # Legitimate multi-subdomain portal with login/support keywords
        sub = rng.choice(["app.portal", "auth.cloud", "support.help", "docs.dev"])
        base = rng.choice(["microsoft.com", "github.com", "google.com", "wipro.com", "oracle.com", "coursera.org"])
        domain = f"{sub}.{base}"
        path = rng.choice(["/account/login", "/security/verify", "/support/billing", "/docs/api-v2"])
    elif rng.random() < 0.16:
        sub = rng.choice(["www", "docs", "blog", "learn", "app"])
        if not domain.startswith(sub + ".") and domain.count(".") == 1:
            domain = f"{sub}.{domain}"
    if rng.random() < 0.18 and "?" not in path:
        path = f"{path}?utm_campaign={_rand_token(rng, 6, 12)}&id={rng.randint(10, 9999)}"
    if rng.random() < 0.12 and not path:
        path = f"/articles/2026/10/data-quality-and-sql-optimization-best-practices-{rng.randint(100, 999)}"
    return f"{scheme}://{domain}{path}"


def _make_phishing_url(rng: random.Random) -> str:
    pattern = rng.choices(
        ["brand_tld", "subdomain_spoof", "ip_host", "shortener", "at_trick", "randomized_host", "stealth_com"],
        weights=[24, 18, 10, 10, 6, 12, 20],
        k=1,
    )[0]
    brand = rng.choice(TARGET_BRANDS)
    w1, w2 = rng.sample(PHISH_WORDS, 2)
    scheme = "http" if rng.random() < 0.52 else "https"

    if pattern == "stealth_com":
        # Harder phishing URL: HTTPS + standard .com/.org/.net + subtle lure
        tld = rng.choice(COMMON_TLDS)
        sep = rng.choice(["", "-"])
        suffix = rng.choice(["help", "center", "care", "portal", "app", "service", "team", "desk"])
        host = f"{brand}{sep}{suffix}.{tld}" if rng.random() < 0.65 else f"my{brand}{suffix}.{tld}"
        path = rng.choice(["/", "/home", f"/{w1}", f"/portal/{w1}", f"/user/{w2}?ref={rng.randint(10, 999)}"])
        return f"https://{host}{path}"

    if pattern == "brand_tld":
        tld = rng.choice(PHISH_TLDS)
        host = f"{brand}-{w1}-{w2}.{tld}" if rng.random() < 0.6 else f"{w1}-{brand}.{tld}"
        path = f"/{w1}/auth?session={_rand_token(rng, 10, 20)}&ref={rng.randint(1000, 99999)}"
        return f"{scheme}://{host}{path}"

    if pattern == "subdomain_spoof":
        tld = rng.choice(PHISH_TLDS + COMMON_TLDS)
        domain = f"{_rand_token(rng, 5, 9)}.{tld}"
        sub = f"{brand}.{w1}.{w2}" if rng.random() < 0.6 else f"{brand}-{w1}.security-check"
        path = f"/webscr/{w2}.php?user={_rand_token(rng, 6, 10)}&confirm=true"
        return f"{scheme}://{sub}.{domain}{path}"

    if pattern == "ip_host":
        octets = [
            rng.choice([45, 91, 103, 142, 185, 198, 203]),
            rng.randint(1, 254),
            rng.randint(1, 254),
            rng.randint(1, 254),
        ]
        host = ".".join(str(x) for x in octets)
        port = f":{rng.choice([8080, 8443, 8000])}" if rng.random() < 0.35 else ""
        return f"{scheme}://{host}{port}/{brand}/{w1}/{w2}.html?id={rng.randint(10000, 999999)}"

    if pattern == "shortener":
        short = rng.choice(SHORTENERS)
        code = _rand_token(rng, 6, 9)
        return f"{scheme}://{short}/{code}"

    if pattern == "at_trick":
        fake = f"www.{brand}.com"
        real_tld = rng.choice(PHISH_TLDS)
        real_host = f"{w1}-{_rand_token(rng, 5, 9)}.{real_tld}"
        return f"{scheme}://{fake}@{real_host}/{w2}?token={_rand_token(rng, 8, 16)}"

    # randomized_host
    tld = rng.choice(PHISH_TLDS)
    rand_host = f"{_rand_token(rng, 10, 18)}-{rng.randint(10, 999)}.{tld}"
    path = f"/{w1}_{w2}/index.php?cmd={brand}&token={_rand_token(rng, 12, 22)}"
    return f"{scheme}://{rand_host}{path}"


def generate_dataset(n_samples: int = 3000, seed: int = 42) -> List[Tuple[str, int]]:
    """Create a balanced dataset of unique (url, label) pairs."""
    if n_samples < 20:
        raise ValueError("n_samples must be at least 20.")
    rng = random.Random(seed)
    target_each = n_samples // 2

    legit_set = set()
    phish_set = set()
    max_attempts = n_samples * 10
    attempts = 0

    while len(legit_set) < target_each and attempts < max_attempts:
        legit_set.add(_make_legit_url(rng))
        attempts += 1

    attempts = 0
    while len(phish_set) < target_each and attempts < max_attempts:
        phish_set.add(_make_phishing_url(rng))
        attempts += 1

    rows = [(url, 0) for url in sorted(legit_set)] + [(url, 1) for url in sorted(phish_set)]
    rng.shuffle(rows)
    return rows


def save_dataset(rows: List[Tuple[str, int]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["url", "label"])
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic phishing URL dataset.")
    parser.add_argument("--samples", type=int, default=3000, help="Total URLs to generate (balanced 50/50).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "urls_dataset.csv",
        help="Destination CSV path.",
    )
    args = parser.parse_args()

    rows = generate_dataset(n_samples=args.samples, seed=args.seed)
    save_dataset(rows, args.output)
    legit_count = sum(1 for _, label in rows if label == 0)
    phish_count = sum(1 for _, label in rows if label == 1)
    print(f"Saved {len(rows)} URLs ({legit_count} legitimate, {phish_count} phishing) to {args.output}")


if __name__ == "__main__":
    main()
