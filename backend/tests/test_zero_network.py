"""Zero-network security tests guaranteeing submitted URLs are never contacted."""

from __future__ import annotations

import socket
import urllib.request

from fastapi.testclient import TestClient
import httpx
import pytest
import requests

from app.main import create_app


def test_scan_never_performs_dns_or_http_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Monkeypatch socket, urllib, requests, and httpx outbound calls and assert scanning works."""
    app = create_app()

    def _forbid(*args: object, **kwargs: object) -> None:
        raise AssertionError("Forbidden outbound network or DNS call detected during URL scan!")

    with TestClient(app) as client:
        monkeypatch.setattr(socket, "create_connection", _forbid)
        monkeypatch.setattr(socket, "getaddrinfo", _forbid)
        monkeypatch.setattr(socket, "gethostbyname", _forbid)
        monkeypatch.setattr(urllib.request, "urlopen", _forbid)
        monkeypatch.setattr(requests, "get", _forbid)
        monkeypatch.setattr(requests, "post", _forbid)
        monkeypatch.setattr(requests.Session, "request", _forbid)
        monkeypatch.setattr(httpx, "get", _forbid)
        monkeypatch.setattr(httpx, "post", _forbid)

        test_urls = [
            "https://nonexistent-target-domain-xyz123.com/login",
            "http://paypal.com@203.0.113.42:8080/verify?token=secret",
            "https://xn--80ak6aa92e.com/account/update",
        ]
        for url in test_urls:
            resp = client.post("/scan-url", json={"url": url})
            assert resp.status_code == 200
            assert resp.json()["verdict"] in {"Safe", "Suspicious", "High Risk"}
