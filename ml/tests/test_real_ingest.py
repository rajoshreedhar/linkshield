"""Offline unit tests for real-world phishing & Tranco benign feed ingestion."""

from __future__ import annotations

from linkshield_ml.datasets.real_ingest import (
    build_real_dataset_dataframe,
    expand_benign_domains,
    parse_openphish_feed,
    parse_tranco_csv,
    parse_urlhaus_feed,
)


def test_feed_parsers_and_dataset_builder() -> None:
    openphish_sample = """
    http://verify-paypal-991.xyz/login
    https://secure-update.pages.dev/account
    invalid-line
    """
    urlhaus_sample = """
    # URLhaus online feed
    http://203.0.113.55:8080/payload.bin
    http://bad-host-123.top/signin
    """
    tranco_sample = """1,google.com
2,wikipedia.org
3,github.com
4,mozilla.org
"""

    op_urls = parse_openphish_feed(openphish_sample)
    uh_urls = parse_urlhaus_feed(urlhaus_sample)
    domains = parse_tranco_csv(tranco_sample, max_domains=10)
    benign_urls = expand_benign_domains(domains, urls_per_domain=2, seed=42)

    assert len(op_urls) == 2
    assert len(uh_urls) == 2
    assert domains == ["google.com", "wikipedia.org", "github.com", "mozilla.org"]
    assert len(benign_urls) == 8

    df = build_real_dataset_dataframe(
        [(u, "openphish") for u in op_urls] + [(u, "urlhaus") for u in uh_urls],
        [(u, "tranco") for u in benign_urls],
        max_per_class=10,
        seed=42,
    )
    assert len(df) == 12
    assert set(df["label"].unique()) == {0, 1}
    assert "ip:203.0.113.55" in set(df["effective_entity"])
    assert "google.com" in set(df["effective_entity"])
