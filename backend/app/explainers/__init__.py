"""Gated plain-English explanation assistants (grounded LLM + deterministic fallback)."""

from app.explainers.fallback_explainer import build_fallback_explanation
from app.explainers.llm_explainer import generate_gated_explanation
from app.explainers.prompt_builder import SYSTEM_PROMPT, build_grounded_user_prompt

__all__ = [
    "SYSTEM_PROMPT",
    "build_fallback_explanation",
    "build_grounded_user_prompt",
    "generate_gated_explanation",
]
