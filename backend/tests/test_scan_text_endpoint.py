"""Tests for POST /scan-text email/message URL extraction and zero-network bulk triage."""

from __future__ import annotations

import socket

from fastapi.testclient import TestClient
import pytest

from app.main import create_app


def test_scan_text_extracts_sorts_and_triages_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app()

    def _forbid(*args: object, **kwargs: object) -> None:
        raise AssertionError("Forbidden network call during /scan-text!")

    sample_email = """
    Dear customer,
    Review your statement at https://example.com/docs/billing or verify immediately at
    hxxp://paypal[.]com@192.168.1.50:8080/login/verify?session=98a7bc65de43!
    Also check https://xn--80ak6aa92e.com/signin
    """

    with TestClient(app) as client:
        monkeypatch.setattr(socket, "create_connection", _forbid)
        monkeypatch.setattr(socket, "getaddrinfo", _forbid)

        resp = client.post("/scan-text", json={"text": sample_email, "max_urls": 10})
        assert resp.status_code == 200
        body = resp.json()
        assert body["extracted_count"] == 3
        assert body["scanned_count"] == 3
        assert body["highest_verdict"] in {"Safe", "Suspicious", "High Risk"}
        probs = [item["risk_probability"] for item in body["results"]]
        assert probs == sorted(probs, reverse=True)
        assert sum(body["summary_counts"].values()) == 3


def test_scan_text_handles_message_without_urls() -> None:
    app = create_app()
    with TestClient(app) as client:
        resp = client.post("/scan-text", json={"text": "Hello, no links in this email."})
        assert resp.status_code == 200
        body = resp.json()
        assert body["extracted_count"] == 0
        assert body["scanned_count"] == 0
        assert body["highest_verdict"] is None
        assert body["results"] == []
