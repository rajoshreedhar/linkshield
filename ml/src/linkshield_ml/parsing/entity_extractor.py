"""Offline effective-entity extraction using a pinned local Public Suffix List snapshot.

Grouping Policy
---------------
1. Standard domains with a valid registrable domain (domain + public suffix) map to
   their lowercased registrable domain (e.g., ``login.sub.example.co.uk`` -> ``example.co.uk``).
2. IPv4 and IPv6 literals map to ``ip:<canonical_ip>`` so distinct IP hosts never collapse
   into one group while alternate textual encodings of the same IP group together.
3. Single-label or local hosts without a public suffix (e.g., ``localhost``, ``intranet``)
   map to ``local:<lowercased_host>``.
4. Malformed or empty hosts map to ``invalid:<sha256_prefix_12>`` derived from the raw URL,
   ensuring unrelated malformed inputs are never placed into a single generic group.
5. Shared hosting policy: By default, ``effective_entity`` uses the registrable domain.
   Tenant-aware grouping (e.g., keeping the tenant subdomain for known shared hosts) is
   opt-in via ``tenant_aware_shared_hosting=True`` and should only be enabled when dataset
   evidence supports tenant-level separation.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import ipaddress

import tldextract

# Well-known multi-tenant shared-hosting suffixes where tenant-aware grouping can be
# optionally enabled when dataset evidence supports it.
SHARED_HOSTING_DOMAINS: frozenset[str] = frozenset(
    {
        "github.io",
        "gitlab.io",
        "pages.dev",
        "web.app",
        "firebaseapp.com",
        "vercel.app",
        "netlify.app",
        "herokuapp.com",
        "azurewebsites.net",
        "cloudfront.net",
        "amazonaws.com",
        "blogspot.com",
        "wordpress.com",
        "sites.google.com",
        "storage.googleapis.com",
        "workers.dev",
        "glitch.me",
        "weebly.com",
        "wixsite.com",
    }
)


@dataclass(frozen=True)
class EntityExtractionResult:
    """Structured domain and effective-entity extraction result."""

    subdomain: str
    domain: str
    suffix: str
    registered_domain: str
    effective_entity: str
    has_ip_host: bool
    ip_version: int | None
    is_shared_hosting: bool


@lru_cache(maxsize=1)
def get_offline_extractor() -> tldextract.TLDExtract:
    """Return a cached, strictly offline TLDExtract instance.

    ``suffix_list_urls=()`` disables all runtime HTTP fetches of the Public Suffix List,
    ``cache_dir=None`` avoids writing cache files, and ``fallback_to_snapshot=True`` forces
    use of the pinned local snapshot bundled with ``tldextract``.
    """
    return tldextract.TLDExtract(
        suffix_list_urls=(),
        cache_dir=None,
        fallback_to_snapshot=True,
    )


def _parse_ip_literal(hostname: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Return a parsed IP address if ``hostname`` is an IPv4 or IPv6 literal."""
    if not hostname:
        return None
    candidate = hostname.strip("[]")
    try:
        return ipaddress.ip_address(candidate)
    except ValueError:
        return None


def _invalid_entity_key(raw_url: str) -> str:
    """Generate a deterministic per-input fallback group for malformed hosts."""
    digest = hashlib.sha256(raw_url.strip().encode("utf-8", errors="replace")).hexdigest()[:12]
    return f"invalid:{digest}"


def extract_entity(
    hostname: str,
    raw_url: str = "",
    *,
    tenant_aware_shared_hosting: bool = False,
) -> EntityExtractionResult:
    """Extract registrable domain and ``effective_entity`` offline from a hostname."""
    cleaned_host = hostname.strip().rstrip(".").lower()

    if not cleaned_host:
        return EntityExtractionResult(
            subdomain="",
            domain="",
            suffix="",
            registered_domain="",
            effective_entity=_invalid_entity_key(raw_url),
            has_ip_host=False,
            ip_version=None,
            is_shared_hosting=False,
        )

    ip_obj = _parse_ip_literal(cleaned_host)
    if ip_obj is not None:
        return EntityExtractionResult(
            subdomain="",
            domain=str(ip_obj),
            suffix="",
            registered_domain="",
            effective_entity=f"ip:{ip_obj}",
            has_ip_host=True,
            ip_version=ip_obj.version,
            is_shared_hosting=False,
        )

    # Reject hosts containing whitespace or control characters as malformed
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned_host):
        return EntityExtractionResult(
            subdomain="",
            domain="",
            suffix="",
            registered_domain="",
            effective_entity=_invalid_entity_key(raw_url or cleaned_host),
            has_ip_host=False,
            ip_version=None,
            is_shared_hosting=False,
        )

    extractor = get_offline_extractor()
    extracted = extractor(cleaned_host)

    subdomain = extracted.subdomain.lower()
    domain = extracted.domain.lower()
    suffix = extracted.suffix.lower()
    registered_domain = extracted.top_domain_under_public_suffix.lower()

    # Check shared-hosting indicators against both registered_domain and full suffix
    is_shared_hosting = (
        registered_domain in SHARED_HOSTING_DOMAINS
        or suffix in SHARED_HOSTING_DOMAINS
        or any(cleaned_host == sh or cleaned_host.endswith(f".{sh}") for sh in SHARED_HOSTING_DOMAINS)
    )

    if registered_domain:
        effective_entity = registered_domain
        if tenant_aware_shared_hosting and is_shared_hosting and subdomain:
            first_tenant_label = subdomain.split(".")[-1]
            effective_entity = f"{first_tenant_label}.{registered_domain}"
    elif domain and not suffix and "." not in cleaned_host:
        # Local or single-label hostname (e.g., localhost, intranet)
        effective_entity = f"local:{cleaned_host}"
    else:
        effective_entity = _invalid_entity_key(raw_url or cleaned_host)

    return EntityExtractionResult(
        subdomain=subdomain,
        domain=domain,
        suffix=suffix,
        registered_domain=registered_domain,
        effective_entity=effective_entity,
        has_ip_host=False,
        ip_version=None,
        is_shared_hosting=is_shared_hosting,
    )
