"""Unit tests for offline URL parsing, IDN analysis, and effective-entity extraction."""

from __future__ import annotations

import socket

import pytest

from linkshield_ml.parsing import analyze_idn, extract_entity, parse_url


def test_parse_standard_url() -> None:
    parsed = parse_url("https://docs.sub.example.co.uk:8443/v1/login?next=/home#top")
    assert parsed.is_valid_structure is True
    assert parsed.scheme == "https"
    assert parsed.hostname == "docs.sub.example.co.uk"
    assert parsed.port == 8443
    assert parsed.path == "/v1/login"
    assert parsed.query == "next=/home"
    assert parsed.fragment == "top"
    assert parsed.subdomain == "docs.sub"
    assert parsed.domain == "example"
    assert parsed.suffix == "co.uk"
    assert parsed.registered_domain == "example.co.uk"
    assert parsed.effective_entity == "example.co.uk"
    assert parsed.has_userinfo is False
    assert parsed.has_ip_host is False
    assert parsed.has_punycode is False


def test_parse_userinfo_obfuscation() -> None:
    parsed = parse_url("https://paypal.com@evil-host.com/account/verify")
    assert parsed.has_userinfo is True
    assert parsed.userinfo == "paypal.com"
    assert parsed.hostname == "evil-host.com"
    assert parsed.effective_entity == "evil-host.com"


def test_parse_ipv4_and_ipv6_literals() -> None:
    v4 = parse_url("http://192.168.1.45:8080/admin")
    assert v4.has_ip_host is True
    assert v4.ip_version == 4
    assert v4.effective_entity == "ip:192.168.1.45"
    assert v4.port == 8080

    v6 = parse_url("http://[2001:0db8:0000:0000:0000:0000:0000:0001]:443/login")
    assert v6.has_ip_host is True
    assert v6.ip_version == 6
    assert v6.effective_entity == "ip:2001:db8::1"
    assert v6.port == 443


def test_parse_punycode_and_idn() -> None:
    # xn--80ak6aa92e decodes to Cyrillic "аррӏе"
    parsed = parse_url("https://xn--80ak6aa92e.com/signin")
    assert parsed.has_punycode is True
    assert parsed.punycode_label_count == 1
    assert parsed.has_non_ascii_host is True
    assert parsed.effective_entity == "xn--80ak6aa92e.com"

    mixed = analyze_idn("xn--p1ai.example.com")
    assert mixed.has_punycode is True
    assert mixed.mixed_script is True


def test_parse_shared_hosting_default_vs_tenant_aware() -> None:
    default_parsed = parse_url("https://tenant-a.pages.dev/login")
    assert default_parsed.is_shared_hosting is True
    assert default_parsed.effective_entity == "pages.dev"

    tenant_parsed = parse_url(
        "https://tenant-a.pages.dev/login",
        tenant_aware_shared_hosting=True,
    )
    assert tenant_parsed.is_shared_hosting is True
    assert tenant_parsed.effective_entity == "tenant-a.pages.dev"


def test_malformed_hosts_do_not_collapse_into_one_group() -> None:
    bad_a = extract_entity("", raw_url="http://:80/bad-a")
    bad_b = extract_entity("", raw_url="http://:80/bad-b")
    assert bad_a.effective_entity.startswith("invalid:")
    assert bad_b.effective_entity.startswith("invalid:")
    assert bad_a.effective_entity != bad_b.effective_entity


def test_parser_operates_strictly_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify neither socket nor requests is invoked during URL parsing."""

    def _forbid_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("Network call attempted during offline URL parsing!")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    monkeypatch.setattr(socket, "getaddrinfo", _forbid_network)

    parsed = parse_url("https://accounts.secure-portal.example.org/auth?id=42")
    assert parsed.effective_entity == "example.org"
