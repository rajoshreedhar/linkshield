"""Deterministic rule-based fallback explainer grounded in approved feature descriptions."""

from __future__ import annotations

from app.schemas.scan import Attribution


def build_fallback_explanation(
    verdict: str,
    attributions: list[Attribution],
) -> str:
    """Generate a concise, deterministic plain-English explanation from SHAP attributions."""
    risk_drivers = [a for a in attributions if a.direction == "risk_increasing"]
    selected = risk_drivers[:3] if risk_drivers else attributions[:3]

    if selected:
        bullets = "\n".join(f"- {attr.description}" for attr in selected)
        header = f"This URL was flagged as {verdict} based on lexical indicators including:\n{bullets}"
    else:
        header = f"This URL was flagged as {verdict} based on its lexical structure."

    return (
        f"{header}\n\n"
        "These are structural risk indicators from offline lexical analysis, not proof of malicious activity. "
        "Avoid entering credentials or payment information until the sender and destination have been independently verified."
    )
