"""Offline extraction of URLs (including defanged IOCs) from raw email or message text."""

from __future__ import annotations

import re

_URL_CANDIDATE_RE = re.compile(
    r"(?:(?:https?|hxxps?|ftp)://|www\.)[^\s<>\"'`]+",
    re.IGNORECASE,
)

_TRAILING_PUNCT = ".,;:!?)]}>\"'"


def _refang_url(raw: str) -> str:
    """Convert common analyst-defanged URL forms back to standard syntax without contacting them."""
    text = raw.strip()
    text = re.sub(r"^hxxps://", "https://", text, flags=re.IGNORECASE)
    text = re.sub(r"^hxxp://", "http://", text, flags=re.IGNORECASE)
    text = text.replace("[.]", ".").replace("(.)", ".")
    if text.lower().startswith("www."):
        text = f"https://{text}"
    return text


def extract_urls_from_text(text: str, *, max_urls: int = 50) -> list[str]:
    """Extract, normalize, and deduplicate URLs from raw text strictly offline."""
    if not text or not isinstance(text, str):
        return []

    seen: set[str] = set()
    extracted: list[str] = []

    for match in _URL_CANDIDATE_RE.finditer(text):
        candidate = match.group(0).rstrip(_TRAILING_PUNCT)
        # Handle balanced parentheses if trailing ')' was stripped too aggressively
        while candidate.endswith(")") and candidate.count(")") > candidate.count("("):
            candidate = candidate[:-1]

        normalized = _refang_url(candidate)
        if normalized and normalized not in seen:
            seen.add(normalized)
            extracted.append(normalized)
            if len(extracted) >= max_urls:
                break

    return extracted
