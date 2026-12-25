"""Offline Punycode and Internationalized Domain Name (IDN) analysis."""

from __future__ import annotations

from dataclasses import dataclass
import unicodedata


@dataclass(frozen=True)
class IDNAnalysis:
    """Results of lexical IDN / Punycode inspection on a hostname."""

    has_punycode: bool
    has_non_ascii: bool
    punycode_label_count: int
    mixed_script: bool
    decoded_hostname: str


def _detect_script(char: str) -> str | None:
    """Return a coarse Unicode script bucket for a letter character."""
    if not char.isalpha():
        return None
    name = unicodedata.name(char, "")
    for script in ("LATIN", "CYRILLIC", "GREEK", "ARABIC", "HEBREW", "CJK", "HIRAGANA", "KATAKANA", "HANGUL"):
        if script in name:
            return script
    return "OTHER"


def analyze_idn(hostname: str) -> IDNAnalysis:
    """Analyze a hostname for Punycode (`xn--`), non-ASCII characters, and mixed scripts.

    Operates strictly offline using Python standard library codecs and unicodedata.
    """
    if not hostname:
        return IDNAnalysis(
            has_punycode=False,
            has_non_ascii=False,
            punycode_label_count=0,
            mixed_script=False,
            decoded_hostname="",
        )

    cleaned = hostname.strip().rstrip(".").lower()
    labels = [label for label in cleaned.split(".") if label]

    punycode_count = 0
    decoded_labels: list[str] = []
    has_non_ascii = any(ord(ch) > 127 for ch in cleaned)

    for label in labels:
        if label.startswith("xn--"):
            punycode_count += 1
            try:
                decoded = label.encode("ascii").decode("idna")
            except (UnicodeError, UnicodeDecodeError):
                decoded = label
            decoded_labels.append(decoded)
        else:
            decoded_labels.append(label)

    decoded_hostname = ".".join(decoded_labels)

    scripts: set[str] = set()
    for ch in decoded_hostname:
        script = _detect_script(ch)
        if script is not None:
            scripts.add(script)

    return IDNAnalysis(
        has_punycode=punycode_count > 0,
        has_non_ascii=has_non_ascii or any(ord(ch) > 127 for ch in decoded_hostname),
        punycode_label_count=punycode_count,
        mixed_script=len(scripts) > 1,
        decoded_hostname=decoded_hostname,
    )
