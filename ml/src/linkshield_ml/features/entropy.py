"""Shannon entropy helpers for lexical URL analysis."""

from __future__ import annotations

from collections import Counter
import math


def shannon_entropy(text: str) -> float:
    """Compute base-2 Shannon entropy of a string. Returns 0.0 for empty strings."""
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    entropy = 0.0
    for count in counts.values():
        prob = count / length
        entropy -= prob * math.log2(prob)
    return round(entropy, 6)
