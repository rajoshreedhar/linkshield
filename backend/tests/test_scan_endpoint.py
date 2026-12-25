"""Integration tests for POST /scan-url covering edge cases and error contracts."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app


def test_scan_valid_benign_and_suspicious_urls() -> None:
    app = create_app()
    with TestClient(app) as client:
        for url in (
            "https://example.com/docs/getting-started",
            "http://paypal.com@192.168.1.50:8080/login/verify?session=98a7bc65de43f210",
            "https://xn--80ak6aa92e.com/signin",
            "https://tenant-a.pages.dev/portal/auth?next=%2Fhome&ref=email&id=99",
        ):
            resp = client.post("/scan-url", json={"url": url})
            assert resp.status_code == 200
            data = resp.json()
            assert data["scan_id"].startswith("scan_")
            assert data["submitted_url"] == url
            assert data["verdict"] in {"Safe", "Suspicious", "High Risk"}
            assert 0.0 <= data["risk_probability"] <= 1.0
            assert data["confidence_label"] in {"Low", "Moderate", "High"}
            assert 0.0 <= data["model_scores"]["lightgbm"] <= 1.0
            assert 0.0 <= data["model_scores"]["cnn"] <= 1.0
            assert data["model_scores"]["ensemble"] == data["risk_probability"]
            assert len(data["attributions"]) == 6
            assert data["metadata"]["model_version"] == "1.0.0"
            assert data["metadata"]["llm_invoked"] is False
            assert data["latency_ms"] >= 0.0


def test_scan_is_deterministic_for_identical_input() -> None:
    app = create_app()
    url = "https://accounts.example.org/login?next=/dashboard"
    with TestClient(app) as client:
        r1 = client.post("/scan-url", json={"url": url}).json()
        r2 = client.post("/scan-url", json={"url": url}).json()
        assert r1["verdict"] == r2["verdict"]
        assert r1["risk_probability"] == r2["risk_probability"]
        assert r1["model_scores"] == r2["model_scores"]
        assert r1["attributions"] == r2["attributions"]


def test_scan_rejects_invalid_empty_overlong_and_extra_fields() -> None:
    app = create_app()
    with TestClient(app) as client:
        # Empty string -> 422 schema validation error
        r_empty = client.post("/scan-url", json={"url": ""})
        assert r_empty.status_code == 422
        assert r_empty.json()["error"]["code"] == "VALIDATION_ERROR"

        # Overlong URL (>2048 chars) -> 422
        r_long = client.post("/scan-url", json={"url": "https://example.com/" + "a" * 2100})
        assert r_long.status_code == 422

        # Extra unexpected field -> 422 (extra="forbid")
        r_extra = client.post("/scan-url", json={"url": "https://example.com", "extra": 1})
        assert r_extra.status_code == 422

        # Malformed URL / whitespace -> 400 INVALID_URL
        r_bad = client.post("/scan-url", json={"url": "not a valid url"})
        assert r_bad.status_code == 400
        assert r_bad.json()["error"]["code"] == "INVALID_URL"

        # Unsupported scheme -> 400 INVALID_URL
        r_js = client.post("/scan-url", json={"url": "javascript://alert(1)"})
        assert r_js.status_code == 400
        assert r_js.json()["error"]["code"] == "INVALID_URL"
