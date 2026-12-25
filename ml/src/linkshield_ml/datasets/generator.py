"""Deterministic synthetic URL dataset generator with overlapping class characteristics.

Important: Synthetic data is strictly for pipeline development, schema verification,
and grouped-evaluation testing. Never cite metrics on synthetic data as real-world
phishing detection performance.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import string

import pandas as pd

from linkshield_ml.parsing.url_parser import parse_url

_BENIGN_WORDS = (
    "cloud", "data", "portal", "docs", "news", "media", "shop", "market", "studio",
    "labs", "tech", "craft", "north", "river", "summit", "harbor", "cedar", "atlas",
    "orbit", "pulse", "spark", "horizon", "beacon", "vertex", "lattice", "mosaic",
    "bridge", "grove", "trail", "delta", "meadow", "canyon", "cobalt", "amber",
)

_BRAND_WORDS = (
    "paypal", "apple", "microsoft", "google", "amazon", "netflix", "chase",
    "dropbox", "docusign", "linkedin", "outlook", "icloud", "stripe", "github",
)

_ACTION_WORDS = (
    "login", "signin", "verify", "account", "update", "secure", "confirm",
    "billing", "wallet", "auth", "recover", "support", "session", "portal",
)

_BENIGN_PATHS = (
    "docs", "about", "blog", "products", "pricing", "help", "articles", "guide",
    "account", "login", "settings", "dashboard", "search", "catalog", "status",
    "releases", "community", "contact", "faq", "resources",
)

_TLDS_COMMON = ("com", "org", "net", "io", "co", "dev", "app", "co.uk", "de", "ca")
_TLDS_ALT = ("xyz", "top", "info", "online", "site", "club", "icu", "biz", "vip", "pro")

_SHARED_HOSTS = ("github.io", "pages.dev", "vercel.app", "netlify.app", "web.app", "herokuapp.com")
_SHORTENERS = ("bit.ly", "tinyurl.com", "t.co", "is.gd", "rebrand.ly")
_PUNYCODE_LABELS = ("xn--bcher-kva", "xn--mnchen-3ya", "xn--80ak6aa92e", "xn--p1ai", "xn--e1afmkfd")


@dataclass(frozen=True)
class GeneratorConfig:
    """Configuration for deterministic synthetic URL dataset generation."""

    seed: int = 42
    num_entities: int = 800
    min_urls_per_entity: int = 3
    max_urls_per_entity: int = 9
    phishing_entity_ratio: float = 0.45
    source_tag: str = "synthetic_v1"


def _rand_token(rng: random.Random, min_len: int, max_len: int, alphabet: str) -> str:
    length = rng.randint(min_len, max_len)
    return "".join(rng.choice(alphabet) for _ in range(length))


def _build_benign_entity_urls(
    rng: random.Random,
    entity_idx: int,
    count: int,
) -> list[str]:
    """Generate multiple realistic benign URLs belonging to one entity."""
    urls: list[str] = []
    archetype = rng.random()

    if archetype < 0.04:
        # Legitimate Punycode / IDN domain
        puny = rng.choice(_PUNYCODE_LABELS)
        tld = rng.choice(_TLDS_COMMON[:5])
        base_domain = f"{puny}-{entity_idx}.{tld}"
        scheme = "https"
    elif archetype < 0.07:
        # Legitimate IP-based internal/appliance URL (hard negative)
        octet3 = (entity_idx // 200) % 250 + 1
        octet4 = (entity_idx % 200) + 10
        base_domain = f"198.51.{octet3}.{octet4}"
        scheme = "https" if rng.random() < 0.6 else "http"
    elif archetype < 0.12:
        # Legitimate shared hosting tenant
        sh = rng.choice(_SHARED_HOSTS)
        tenant = f"{rng.choice(_BENIGN_WORDS)}-{entity_idx}"
        base_domain = f"{tenant}.{sh}"
        scheme = "https"
    else:
        w1 = rng.choice(_BENIGN_WORDS)
        w2 = rng.choice(_BENIGN_WORDS)
        sep = "-" if rng.random() < 0.2 else ""
        suffix_num = str(entity_idx) if rng.random() < 0.65 else f"{entity_idx}x"
        tld = rng.choice(_TLDS_COMMON if rng.random() < 0.88 else _TLDS_ALT)
        base_domain = f"{w1}{sep}{w2}{suffix_num}.{tld}"
        scheme = "https" if rng.random() < 0.90 else "http"

    for i in range(count):
        # Occasional subdomains even for benign entities
        sub = ""
        if "." in base_domain and not base_domain[0].isdigit() and rng.random() < 0.35:
            sub_choices = ("www", "docs", "app", "api", "support", "accounts", "m", "cdn")
            depth = 1 if rng.random() < 0.85 else 2
            sub = ".".join(rng.choices(sub_choices, k=depth)) + "."

        port_part = ""
        if rng.random() < 0.03:
            port_part = f":{rng.choice((8080, 8443, 3000))}"

        path_depth = rng.randint(1, 3)
        segs = [rng.choice(_BENIGN_PATHS) for _ in range(path_depth)]
        segs.append(f"item-{i}-{_rand_token(rng, 3, 6, string.ascii_lowercase + string.digits)}")
        path = "/" + "/".join(segs)

        query = ""
        if rng.random() < 0.35:
            q_parts = [f"page={rng.randint(1, 20)}", f"ref={rng.choice(('home', 'nav', 'docs', 'email'))}"]
            if rng.random() < 0.25:
                q_parts.append(f"redirect=%2F{rng.choice(_BENIGN_PATHS)}%2F{i}")
            query = "?" + "&".join(q_parts)

        urls.append(f"{scheme}://{sub}{base_domain}{port_part}{path}{query}")

    return urls


def _build_phishing_entity_urls(
    rng: random.Random,
    entity_idx: int,
    count: int,
) -> list[str]:
    """Generate multiple phishing-like URLs belonging to one entity with varied patterns."""
    urls: list[str] = []
    archetype = rng.random()

    if archetype < 0.12:
        # Direct IP host phishing
        octet3 = (entity_idx // 200) % 250 + 1
        octet4 = (entity_idx % 200) + 10
        base_domain = f"203.0.{octet3}.{octet4}"
        scheme = "http" if rng.random() < 0.65 else "https"
    elif archetype < 0.22:
        # Punycode phishing domain
        puny = rng.choice(_PUNYCODE_LABELS)
        tld = rng.choice(_TLDS_ALT + _TLDS_COMMON[:3])
        base_domain = f"{puny}-sec-{entity_idx}.{tld}"
        scheme = "https" if rng.random() < 0.5 else "http"
    elif archetype < 0.32:
        # Shared-hosting phishing lure
        sh = rng.choice(_SHARED_HOSTS)
        brand = rng.choice(_BRAND_WORDS)
        action = rng.choice(_ACTION_WORDS)
        base_domain = f"{brand}-{action}-{entity_idx}.{sh}"
        scheme = "https"
    else:
        # Lookalike / hyphenated / high-digit domain
        w1 = rng.choice(_ACTION_WORDS + _BENIGN_WORDS)
        w2 = rng.choice(_ACTION_WORDS + _BENIGN_WORDS)
        digits = _rand_token(rng, 2, 5, string.digits)
        tld = rng.choice(_TLDS_ALT if rng.random() < 0.65 else _TLDS_COMMON)
        base_domain = f"{w1}-{w2}-{digits}-{entity_idx}.{tld}"
        scheme = "http" if rng.random() < 0.55 else "https"

    for i in range(count):
        sub = ""
        if "." in base_domain and not base_domain[0].isdigit() and rng.random() < 0.70:
            brand = rng.choice(_BRAND_WORDS)
            action = rng.choice(_ACTION_WORDS)
            extra = _rand_token(rng, 4, 10, string.ascii_lowercase + string.digits)
            depth = rng.choice((1, 2, 3))
            if depth == 1:
                sub = f"{brand}-{action}."
            elif depth == 2:
                sub = f"{brand}.{action}-{extra}."
            else:
                sub = f"secure.{brand}.{action}-{extra}."

        userinfo = ""
        if rng.random() < 0.22:
            brand = rng.choice(_BRAND_WORDS)
            userinfo = f"{brand}.com@"

        port_part = ""
        if rng.random() < 0.18:
            port_part = f":{rng.choice((8080, 8000, 8888, 8443, 9090))}"

        path_tokens = [rng.choice(_ACTION_WORDS) for _ in range(rng.randint(1, 3))]
        if rng.random() < 0.6:
            path_tokens.append(_rand_token(rng, 10, 22, string.ascii_letters + string.digits))
        else:
            path_tokens.append(f"step-{i}")
        path = "/" + "/".join(path_tokens)

        query = ""
        if rng.random() < 0.65:
            tok = _rand_token(rng, 12, 24, string.ascii_letters + string.digits)
            q_parts = [f"session={tok}", f"id={entity_idx}_{i}"]
            if rng.random() < 0.4:
                q_parts.append("redirect=https%3A%2F%2Fverify%2Eaccount%2Fstep")
            if rng.random() < 0.35:
                q_parts.append(f"token={_rand_token(rng, 8, 16, string.ascii_lowercase + string.digits)}")
            query = "?" + "&".join(q_parts)

        urls.append(f"{scheme}://{userinfo}{sub}{base_domain}{port_part}{path}{query}")

    return urls


def generate_synthetic_dataset(config: GeneratorConfig | None = None) -> pd.DataFrame:
    """Generate a deterministic, deduplicated synthetic URL dataset.

    Returns a DataFrame with columns: ``url``, ``label``, ``effective_entity``, ``source``.
    """
    cfg = config or GeneratorConfig()
    rng = random.Random(cfg.seed)

    records: list[dict[str, object]] = []
    seen_urls: set[str] = set()

    num_phish_entities = int(round(cfg.num_entities * cfg.phishing_entity_ratio))
    num_benign_entities = cfg.num_entities - num_phish_entities

    # Generate benign entities
    for idx in range(num_benign_entities):
        n_urls = rng.randint(cfg.min_urls_per_entity, cfg.max_urls_per_entity)
        for url in _build_benign_entity_urls(rng, idx, n_urls):
            if url not in seen_urls:
                seen_urls.add(url)
                parsed = parse_url(url)
                records.append(
                    {
                        "url": url,
                        "label": 0,
                        "effective_entity": parsed.effective_entity,
                        "source": cfg.source_tag,
                    }
                )

    # Generate phishing entities
    for idx in range(num_phish_entities):
        n_urls = rng.randint(cfg.min_urls_per_entity, cfg.max_urls_per_entity)
        for url in _build_phishing_entity_urls(rng, idx + 10_000, n_urls):
            if url not in seen_urls:
                seen_urls.add(url)
                parsed = parse_url(url)
                records.append(
                    {
                        "url": url,
                        "label": 1,
                        "effective_entity": parsed.effective_entity,
                        "source": cfg.source_tag,
                    }
                )

    # Add a small mix of URL shorteners across both classes (overlapping characteristic)
    for idx, shortener in enumerate(_SHORTENERS):
        for j in range(6):
            code = _rand_token(rng, 6, 9, string.ascii_letters + string.digits)
            label = 0 if (idx + j) % 2 == 0 else 1
            url = f"https://{shortener}/{code}"
            if url not in seen_urls:
                seen_urls.add(url)
                parsed = parse_url(url)
                records.append(
                    {
                        "url": url,
                        "label": label,
                        "effective_entity": parsed.effective_entity,
                        "source": cfg.source_tag,
                    }
                )

    rng.shuffle(records)
    return pd.DataFrame(records, columns=["url", "label", "effective_entity", "source"])
