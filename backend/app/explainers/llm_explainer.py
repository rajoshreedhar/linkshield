"""Server-gated LLM explainer with strict timeouts, output validation, and fallback."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from app.core.config import Settings
from app.explainers.fallback_explainer import build_fallback_explanation
from app.explainers.prompt_builder import SYSTEM_PROMPT, build_grounded_user_prompt
from app.schemas.scan import Attribution, Explanation

logger = logging.getLogger("linkshield")

FLAGGED_VERDICTS = frozenset({"Suspicious", "High Risk"})
_MAX_EXPLANATION_CHARS = 1200


def _call_gemini(
    system_prompt: str,
    user_prompt: str,
    settings: Settings,
) -> str:
    """Call Gemini Generative Language API with strict timeout and bounded output."""
    model = settings.llm_model or "gemini-2.0-flash"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": settings.llm_api_key,
    }
    payload: dict[str, Any] = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": settings.llm_max_tokens,
        },
    }
    with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
        response = client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()

    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Gemini response missing candidates.")
    parts = candidates[0].get("content", {}).get("parts", [])
    if not isinstance(parts, list) or not parts:
        raise ValueError("Gemini response missing text parts.")
    text = parts[0].get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Gemini returned empty explanation text.")
    return text.strip()


def _call_openai(
    system_prompt: str,
    user_prompt: str,
    settings: Settings,
) -> str:
    """Call OpenAI Chat Completions API with strict timeout and bounded output."""
    model = settings.llm_model or "gpt-4o-mini"
    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {settings.llm_api_key}",
    }
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": settings.llm_max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
        response = client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("OpenAI response missing choices.")
    text = choices[0].get("message", {}).get("content")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("OpenAI returned empty explanation text.")
    return text.strip()


def _invoke_provider(
    system_prompt: str,
    user_prompt: str,
    settings: Settings,
) -> str:
    provider = settings.llm_provider.strip().lower()
    if provider == "gemini":
        return _call_gemini(system_prompt, user_prompt, settings)
    if provider == "openai":
        return _call_openai(system_prompt, user_prompt, settings)
    raise ValueError(f"Unsupported LLM provider: {provider}")


def _validate_explanation_text(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Provider returned blank explanation.")
    if len(cleaned) > _MAX_EXPLANATION_CHARS:
        cleaned = cleaned[:_MAX_EXPLANATION_CHARS].rsplit(" ", 1)[0].rstrip() + "..."
    return cleaned


def generate_gated_explanation(
    verdict: str,
    risk_probability: float,
    attributions: list[Attribution],
    settings: Settings,
) -> tuple[Explanation, bool]:
    """Enforce server-side verdict gate and produce either LLM or deterministic fallback text.

    Returns ``(Explanation, llm_invoked)``.
    - ``Safe`` verdicts NEVER invoke the LLM (``status="not_required"``).
    - ``Suspicious`` and ``High Risk`` verdicts invoke the configured LLM only when
      ``LLM_ENABLED=true`` and ``LLM_API_KEY`` is set; any missing config, timeout,
      network error, or invalid response gracefully falls back to deterministic rules.
    """
    if verdict not in FLAGGED_VERDICTS:
        return Explanation(status="not_required", text=None, provider=None), False

    fallback_text = build_fallback_explanation(verdict, attributions)

    if not settings.llm_enabled or not settings.llm_api_key.strip():
        return (
            Explanation(
                status="fallback",
                text=fallback_text,
                provider="rule_based",
            ),
            False,
        )

    user_prompt = build_grounded_user_prompt(verdict, risk_probability, attributions)
    try:
        raw_text = _invoke_provider(SYSTEM_PROMPT, user_prompt, settings)
        validated_text = _validate_explanation_text(raw_text)
        return (
            Explanation(
                status="generated",
                text=validated_text,
                provider=settings.llm_provider.strip().lower(),
            ),
            True,
        )
    except Exception as exc:
        logger.warning(
            "llm_explanation_fallback",
            extra={
                "extra_fields": {
                    "provider": settings.llm_provider,
                    "reason": type(exc).__name__,
                }
            },
        )
        return (
            Explanation(
                status="fallback",
                text=fallback_text,
                provider="rule_based",
            ),
            False,
        )
