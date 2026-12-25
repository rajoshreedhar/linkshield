# LinkShield Threat Model & Security Guarantees

## Core Security Statement

> LinkShield analyzes URL strings without contacting the submitted destination. This protects against target-side network interaction during scanning, but does not guarantee that the application has no network activity. The backend may communicate with its hosting platform, and the optional explanation module may communicate with a configured LLM provider.

## In-Scope Threats & Mitigations

| Threat | Mitigation |
| --- | --- |
| **SSRF / Target Beaconing / Tracking Pixels** | Submitted URLs are never passed to HTTP clients, browsers, or DNS resolvers. `tldextract` runs with `suffix_list_urls=()` and `cache_dir=None`. Verified via `backend/tests/test_zero_network.py` (monkeypatching `socket`, `urllib`, `requests`, `httpx`) and network-isolated execution. |
| **Prompt Injection via Crafted URLs** | The optional LLM explainer (`app/explainers/prompt_builder.py`) never interpolates raw URL strings into prompt instructions. Only structured numeric/boolean TreeSHAP findings and approved feature descriptions are passed. |
| **LLM Verdict Tampering / Hallucination** | Server-side gate skips the LLM for all `Safe` URLs. For `Suspicious`/`High Risk`, the LLM runs *after* scoring and cannot modify `verdict` or `risk_probability`. Timeouts or invalid responses fall back to deterministic rule-based text. |
| **Unsafe Artifact Deserialization** | No `.pkl` artifacts are loaded in production. Calibration uses JSON, LightGBM uses text booster format (`model.txt`), CNN uses ONNX (`linkshield_cnn.onnx`), and every file's SHA-256 digest is verified against `manifest.json` at startup. |
| **Credential / Query-String Leakage in Logs** | `redact_url_for_logging()` strips userinfo (`@`), query strings, and fragments before writing structured JSON logs. |
| **Secret Exposure** | `LLM_API_KEY` stays strictly server-side; frontend only consumes `NEXT_PUBLIC_API_URL`. Error responses never expose internal paths or stack traces. |
| **Container Privilege Escalation** | `backend/Dockerfile` runs Uvicorn as non-root user `linkshield` on `python:3.11-slim`. |

## Out-of-Scope Limitations

- LinkShield does not inspect webpage HTML, JavaScript, TLS certificates, WHOIS age, or DNS records.
- A phishing page hosted on a clean, short URL on a legitimate compromised domain may score `Safe` lexically.
- Conversely, legitimate URLs with unusually long query strings or Punycode may score `Suspicious`. Lexical triage is an indicator, not proof.
