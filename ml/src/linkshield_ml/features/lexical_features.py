"""Deterministic lexical feature extraction from a parsed URL."""

from __future__ import annotations

import re
from urllib.parse import parse_qsl

from linkshield_ml.features.entropy import shannon_entropy
from linkshield_ml.parsing.url_parser import ParsedURL, parse_url

URL_SHORTENERS: frozenset[str] = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "adf.ly",
        "rebrand.ly",
        "cutt.ly",
        "rb.gy",
        "shorturl.at",
        "tiny.cc",
        "bl.ink",
        "lnkd.in",
    }
)

BRAND_TOKENS: tuple[str, ...] = (
    "paypal",
    "apple",
    "microsoft",
    "google",
    "amazon",
    "netflix",
    "chase",
    "wellsfargo",
    "bankofamerica",
    "citibank",
    "dropbox",
    "docusign",
    "linkedin",
    "instagram",
    "facebook",
    "outlook",
    "office365",
    "icloud",
    "stripe",
    "github",
)

SUSPICIOUS_KEYWORDS: tuple[str, ...] = (
    "login",
    "signin",
    "verify",
    "verification",
    "account",
    "update",
    "secure",
    "confirm",
    "password",
    "credential",
    "billing",
    "wallet",
    "suspend",
    "unlock",
    "webscr",
    "banking",
    "auth",
    "recover",
    "validate",
    "support",
)

_PERCENT_ENCODED_RE = re.compile(r"%[0-9a-fA-F]{2}")
_SUSPICIOUS_CHARS = frozenset("@%~;=!$")


def _count_brand_mismatch(parsed: ParsedURL) -> int:
    """Detect if a brand token appears in subdomain/path/userinfo but not the registrable domain."""
    reg_domain_base = parsed.domain.lower()
    outside_domain = f"{parsed.userinfo} {parsed.subdomain} {parsed.path} {parsed.query}".lower()
    for brand in BRAND_TOKENS:
        if brand in outside_domain and brand not in reg_domain_base:
            return 1
    return 0


def _count_suspicious_keywords(url_lower: str) -> int:
    return sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in url_lower)


def _has_embedded_credential(parsed: ParsedURL) -> int:
    if parsed.has_userinfo:
        return 1
    query_lower = parsed.query.lower()
    for key, _ in parse_qsl(query_lower, keep_blank_values=True):
        if key in {"password", "passwd", "pwd", "token", "session", "auth", "secret", "pass"}:
            return 1
    return 0


def extract_lexical_features(url: str | ParsedURL) -> dict[str, float | int]:
    """Extract the full ordered dictionary of numeric lexical features for a URL."""
    parsed = url if isinstance(url, ParsedURL) else parse_url(url)
    norm = parsed.normalized_url
    url_len = len(norm)
    hostname = parsed.hostname
    path = parsed.path
    query = parsed.query
    fragment = parsed.fragment

    dot_count = norm.count(".")
    hyphen_count = norm.count("-")
    underscore_count = norm.count("_")
    digit_count = sum(ch.isdigit() for ch in norm)
    special_char_count = sum(not ch.isalnum() for ch in norm)
    alpha_count = sum(ch.isalpha() for ch in norm)
    uppercase_count = sum(ch.isupper() for ch in norm)

    digit_ratio = round(digit_count / url_len, 6) if url_len > 0 else 0.0
    uppercase_ratio = round(uppercase_count / alpha_count, 6) if alpha_count > 0 else 0.0

    has_https = 1 if parsed.scheme == "https" else 0
    has_non_standard_port = 1 if (parsed.port is not None and parsed.port not in {80, 443}) else 0

    subdomain_labels = [lbl for lbl in parsed.subdomain.split(".") if lbl]
    subdomain_count = len(subdomain_labels)

    path_segments = [seg for seg in path.split("/") if seg]
    query_params = parse_qsl(query, keep_blank_values=True) if query else []

    suspicious_char_count = sum(ch in _SUSPICIOUS_CHARS for ch in norm)
    encoded_char_count = len(_PERCENT_ENCODED_RE.findall(norm))
    suspicious_keyword_count = _count_suspicious_keywords(norm.lower())

    is_shortener = 1 if (parsed.registered_domain in URL_SHORTENERS or hostname in URL_SHORTENERS) else 0

    return {
        # URL structure
        "url_length": url_len,
        "hostname_length": len(hostname),
        "path_length": len(path),
        "query_length": len(query),
        "fragment_length": len(fragment),
        "dot_count": dot_count,
        "hyphen_count": hyphen_count,
        "underscore_count": underscore_count,
        "digit_count": digit_count,
        "special_char_count": special_char_count,
        "digit_ratio": digit_ratio,
        "uppercase_ratio": uppercase_ratio,
        "has_https": has_https,
        "has_non_standard_port": has_non_standard_port,
        # Domain structure
        "subdomain_count": subdomain_count,
        "registrable_domain_length": len(parsed.registered_domain),
        "tld_length": len(parsed.suffix),
        "domain_entropy": shannon_entropy(hostname),
        "subdomain_entropy": shannon_entropy(parsed.subdomain),
        "has_punycode": int(parsed.has_punycode),
        "has_non_ascii_host": int(parsed.has_non_ascii_host),
        "mixed_script_host": int(parsed.mixed_script_host),
        "has_ip_host": int(parsed.has_ip_host),
        "has_userinfo": int(parsed.has_userinfo),
        "hyphen_in_domain_count": hostname.count("-"),
        "digit_in_domain_count": sum(ch.isdigit() for ch in hostname),
        # Path and query
        "path_entropy": shannon_entropy(path),
        "query_entropy": shannon_entropy(query),
        "path_segment_count": len(path_segments),
        "query_param_count": len(query_params),
        "suspicious_char_count": suspicious_char_count,
        "encoded_char_count": encoded_char_count,
        "suspicious_keyword_count": suspicious_keyword_count,
        # Trust-boundary heuristics
        "brand_mismatch_indicator": _count_brand_mismatch(parsed),
        "embedded_credential_indicator": _has_embedded_credential(parsed),
        "is_shortener": is_shortener,
        "shared_hosting_indicator": int(parsed.is_shared_hosting),
    }
