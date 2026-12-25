"""Offline URL validation and security guards."""

from __future__ import annotations

from linkshield_ml.parsing.url_parser import ParsedURL, parse_url

from app.core.exceptions import InvalidURLError

_ALLOWED_SCHEMES = frozenset({"", "http", "https", "ftp"})


def validate_and_parse_url(raw_url: str, *, max_length: int = 2048) -> ParsedURL:
    """Validate structure and parse a submitted URL strictly offline.

    Raises ``InvalidURLError`` (HTTP 400) for empty, overlong, whitespace-containing,
    control-character-containing, unsupported-scheme, or hostless inputs.
    """
    if not isinstance(raw_url, str):
        raise InvalidURLError("Submitted URL must be a string.")

    stripped = raw_url.strip()
    if not stripped:
        raise InvalidURLError("Submitted URL cannot be empty.")

    if len(stripped) > max_length:
        raise InvalidURLError(f"Submitted URL exceeds maximum allowed length of {max_length} characters.")

    if any(ch.isspace() or ord(ch) < 32 for ch in stripped):
        raise InvalidURLError("Submitted URL must not contain whitespace or control characters.")

    parsed = parse_url(stripped)
    if not parsed.is_valid_structure or not parsed.hostname:
        raise InvalidURLError("The submitted input could not be parsed as a valid URL.")

    if parsed.scheme not in _ALLOWED_SCHEMES:
        raise InvalidURLError(f"Unsupported URL scheme '{parsed.scheme}'.")

    # Require at least one dot for non-IP hostnames (e.g., reject bare words like 'not-a-url')
    if not parsed.has_ip_host and "." not in parsed.hostname and parsed.hostname != "localhost":
        raise InvalidURLError("The submitted URL must include a valid hostname.")

    return parsed
