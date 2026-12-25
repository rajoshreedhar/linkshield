"""Offline lexical URL parser shared across ML training and backend inference."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit

from linkshield_ml.parsing.entity_extractor import extract_entity
from linkshield_ml.parsing.idn_analyzer import analyze_idn


@dataclass(frozen=True)
class ParsedURL:
    """Canonical offline representation of a parsed URL."""

    raw_url: str
    normalized_url: str
    scheme: str
    netloc: str
    hostname: str
    port: int | None
    path: str
    query: str
    fragment: str
    has_userinfo: bool
    userinfo: str
    has_ip_host: bool
    ip_version: int | None
    subdomain: str
    domain: str
    suffix: str
    registered_domain: str
    effective_entity: str
    is_shared_hosting: bool
    has_punycode: bool
    has_non_ascii_host: bool
    punycode_label_count: int
    mixed_script_host: bool
    is_valid_structure: bool


def _extract_userinfo_and_hostport(netloc: str) -> tuple[str, str]:
    """Split netloc into (userinfo, hostport) using the rightmost '@'."""
    if "@" in netloc:
        userinfo, hostport = netloc.rsplit("@", 1)
        return userinfo, hostport
    return "", netloc


def _extract_host_and_port(hostport: str) -> tuple[str, int | None, bool]:
    """Extract hostname and optional integer port from hostport without DNS calls."""
    if not hostport:
        return "", None, False

    # IPv6 literal in brackets: [::1]:8080
    if hostport.startswith("["):
        closing = hostport.find("]")
        if closing == -1:
            return hostport, None, False
        host = hostport[1:closing]
        remainder = hostport[closing + 1 :]
        if not remainder:
            return host, None, True
        if remainder.startswith(":"):
            port_str = remainder[1:]
            if port_str.isdigit():
                port_val = int(port_str)
                if 1 <= port_val <= 65535:
                    return host, port_val, True
            return host, None, False
        return host, None, False

    if ":" in hostport:
        host, port_str = hostport.rsplit(":", 1)
        if port_str.isdigit():
            port_val = int(port_str)
            if 1 <= port_val <= 65535:
                return host, port_val, True
        return host, None, False

    return hostport, None, True


def parse_url(
    url: str,
    *,
    tenant_aware_shared_hosting: bool = False,
) -> ParsedURL:
    """Parse a URL string strictly offline with zero network or DNS interaction."""
    raw_url = url if isinstance(url, str) else str(url)
    stripped = raw_url.strip()

    if not stripped:
        entity = extract_entity("", raw_url=raw_url)
        return ParsedURL(
            raw_url=raw_url,
            normalized_url="",
            scheme="",
            netloc="",
            hostname="",
            port=None,
            path="",
            query="",
            fragment="",
            has_userinfo=False,
            userinfo="",
            has_ip_host=False,
            ip_version=None,
            subdomain="",
            domain="",
            suffix="",
            registered_domain="",
            effective_entity=entity.effective_entity,
            is_shared_hosting=False,
            has_punycode=False,
            has_non_ascii_host=False,
            punycode_label_count=0,
            mixed_script_host=False,
            is_valid_structure=False,
        )

    # Support scheme-less URLs (e.g. "example.com/login") while preserving actual scheme=""
    has_scheme = "://" in stripped
    parse_target = stripped if has_scheme else f"http://{stripped}"

    try:
        split = urlsplit(parse_target)
        scheme = split.scheme.lower() if has_scheme else ""
        netloc = split.netloc
        path = split.path
        query = split.query
        fragment = split.fragment
        valid_split = True
    except ValueError:
        scheme = ""
        netloc = ""
        path = stripped
        query = ""
        fragment = ""
        valid_split = False

    userinfo, hostport = _extract_userinfo_and_hostport(netloc)
    hostname, port, valid_hostport = _extract_host_and_port(hostport)
    hostname_lower = hostname.strip().rstrip(".").lower()

    entity = extract_entity(
        hostname_lower,
        raw_url=stripped,
        tenant_aware_shared_hosting=tenant_aware_shared_hosting,
    )
    idn = analyze_idn(hostname_lower)

    is_valid_structure = (
        valid_split
        and valid_hostport
        and bool(hostname_lower)
        and not any(ch.isspace() for ch in stripped)
    )

    return ParsedURL(
        raw_url=raw_url,
        normalized_url=stripped,
        scheme=scheme,
        netloc=netloc,
        hostname=hostname_lower,
        port=port,
        path=path,
        query=query,
        fragment=fragment,
        has_userinfo=bool(userinfo) or ("@" in netloc),
        userinfo=userinfo,
        has_ip_host=entity.has_ip_host,
        ip_version=entity.ip_version,
        subdomain=entity.subdomain,
        domain=entity.domain,
        suffix=entity.suffix,
        registered_domain=entity.registered_domain,
        effective_entity=entity.effective_entity,
        is_shared_hosting=entity.is_shared_hosting,
        has_punycode=idn.has_punycode,
        has_non_ascii_host=idn.has_non_ascii,
        punycode_label_count=idn.punycode_label_count,
        mixed_script_host=idn.mixed_script,
        is_valid_structure=is_valid_structure,
    )
