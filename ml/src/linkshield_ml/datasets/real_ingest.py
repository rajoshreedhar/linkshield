"""Real-world public phishing & benign URL feed parsers and dataset builder.

Used strictly for offline training dataset preparation (ml/scripts/ingest_real_datasets.py).
Never imported by the zero-network backend inference engine.
"""

from __future__ import annotations

import csv
import io
import random
from typing import Iterable

import pandas as pd

from linkshield_ml.datasets.validation import validate_dataset
from linkshield_ml.parsing.url_parser import parse_url

# Realistic benign paths including hard negatives (login, OAuth, account, search)
_BENIGN_TEMPLATES: tuple[str, ...] = (
    "https://{domain}/",
    "https://www.{domain}/about",
    "https://{domain}/docs/getting-started",
    "https://{domain}/login?next=%2Fdashboard",
    "https://accounts.{domain}/signin?ref=nav",
    "https://{domain}/search?q=security&page=2",
    "https://{domain}/products/pricing",
    "https://{domain}/support/contact",
    "https://app.{domain}/account/settings?tab=profile",
)


def parse_openphish_feed(text: str) -> list[str]:
    """Parse newline-delimited OpenPhish URL feed."""
    urls: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and stripped.startswith(("http://", "https://")):
            urls.append(stripped)
    return urls


def parse_urlhaus_feed(text: str) -> list[str]:
    """Parse URLhaus plain-text online URL feed, ignoring comment lines."""
    urls: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith(("http://", "https://")):
            urls.append(stripped)
    return urls


def parse_tranco_csv(text: str, *, max_domains: int = 3000) -> list[str]:
    """Parse Tranco rank,domain CSV and return up to ``max_domains`` hostnames."""
    domains: list[str] = []
    reader = csv.reader(io.StringIO(text))
    for row in reader:
        if len(row) < 2:
            continue
        domain = row[1].strip().lower()
        if domain and "." in domain and not any(ch.isspace() for ch in domain):
            domains.append(domain)
            if len(domains) >= max_domains:
                break
    return domains


def expand_benign_domains(
    domains: Iterable[str],
    *,
    urls_per_domain: int = 3,
    seed: int = 42,
) -> list[str]:
    """Deterministically expand benign domains into realistic URLs including hard negatives."""
    rng = random.Random(seed)
    urls: list[str] = []
    k = max(1, min(urls_per_domain, len(_BENIGN_TEMPLATES)))
    for domain in domains:
        chosen = rng.sample(_BENIGN_TEMPLATES, k=k)
        for template in chosen:
            urls.append(template.format(domain=domain))
    return urls


def build_real_dataset_dataframe(
    phishing_urls: Iterable[tuple[str, str]],
    benign_urls: Iterable[tuple[str, str]],
    *,
    max_per_class: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Deduplicate, balance, assign ``effective_entity``, and validate a real-world dataset.

    Inputs are iterables of ``(url, source_tag)`` tuples.
    """
    rng = random.Random(seed)
    seen_urls: set[str] = set()

    def _collect(items: Iterable[tuple[str, str]], label: int) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for raw_url, source in items:
            u = raw_url.strip()
            if not u or len(u) > 2048 or any(ch.isspace() for ch in u) or u in seen_urls:
                continue
            parsed = parse_url(u)
            if not parsed.is_valid_structure or not parsed.hostname:
                continue
            seen_urls.add(u)
            rows.append(
                {
                    "url": u,
                    "label": label,
                    "effective_entity": parsed.effective_entity,
                    "source": source,
                }
            )
        rng.shuffle(rows)
        return rows[:max_per_class]

    phish_rows = _collect(phishing_urls, label=1)
    benign_rows = _collect(benign_urls, label=0)

    combined = phish_rows + benign_rows
    rng.shuffle(combined)
    df = pd.DataFrame(combined, columns=["url", "label", "effective_entity", "source"])
    validate_dataset(df)
    return df
