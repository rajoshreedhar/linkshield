# LinkShield — Zero-Hour Phishing URL Triage Engine

LinkShield is an offline-first, lexical-only phishing URL triage engine. It scores suspicious URLs without opening them, performing DNS lookups, or relying on external reputation blocklists.

## Core Principles

- **Zero target-network interaction**: Submitted URLs are never opened, resolved via DNS, fetched, or contacted.
- **Domain-grouped evaluation**: Uses `effective_entity` grouping (`StratifiedGroupKFold`) to prevent domain leakage between train/validation/test splits.
- **Calibrated ensemble**: Combines LightGBM (structured lexical features) with a character-level 1D-CNN (exported to ONNX Runtime for CPU inference).
- **Explainable verdicts**: TreeSHAP feature attribution for LightGBM plus an optional, server-gated plain-English LLM explainer for flagged URLs only (`Suspicious` / `High Risk`).

## Monorepo Layout

- `ml/`: Shared URL parsing, lexical feature extraction, dataset pipeline, model training, calibration, evaluation, and ONNX export.
- `backend/`: FastAPI zero-network inference API.
- `frontend/`: Next.js dark security-console Bento UI.
- `docs/`: Architecture, threat model, dataset card, model card, and API reference.

## Quickstart (Phase 1)

```bash
python3 -m venv .venv
source .venv/bin/activate
cd ml
pip install -e .
python scripts/generate_sample_data.py
python scripts/validate_dataset.py
pytest tests/ -v
```
