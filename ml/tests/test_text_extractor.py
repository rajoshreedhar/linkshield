"""Unit tests for offline URL extraction from emails and pasted text."""

from __future__ import annotations

from linkshield_ml.parsing import extract_urls_from_text


def test_extract_urls_from_email_snippet_with_dedup_and_defanged() -> None:
    email_text = """
    Hi team,
    Please review https://example.com/docs/report.pdf, and ignore this suspicious link:
    hxxp://paypal[.]com@192.168.1.50:8080/login/verify?session=abc123).
    Duplicate link: https://example.com/docs/report.pdf
    Also see www.github.com/org/repo!
    """
    urls = extract_urls_from_text(email_text)
    assert urls == [
        "https://example.com/docs/report.pdf",
        "http://paypal.com@192.168.1.50:8080/login/verify?session=abc123",
        "https://www.github.com/org/repo",
    ]


def test_extract_urls_respects_max_urls_and_empty_input() -> None:
    assert extract_urls_from_text("") == []
    assert extract_urls_from_text("No links in this message at all.") == []

    many = " ".join(f"https://site{i}.example.com/p" for i in range(100))
    assert len(extract_urls_from_text(many, max_urls=10)) == 10
