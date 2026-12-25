# LinkShield Architecture

LinkShield is an offline-first, lexical-only phishing URL triage engine designed for zero target-network interaction, domain-grouped evaluation, calibrated ensemble inference, and grounded explainability.

## Inference Data Flow

```text
Submitted URL
  │
  ▼
Pydantic v2 Validation (length <= 2048, extra="forbid") + Offline Security Check
  │
  ▼
Shared Offline Lexical Parser (linkshield_ml.parsing)
  ├── tldextract with pinned local PSL snapshot (suffix_list_urls=())
  ├── effective_entity extraction (registrable domain / ip:<addr> / local:<host> / invalid:<hash>)
  ├── userinfo (@), IP literal, Punycode / IDN & mixed-script analysis
  └── 37 deterministic lexical features (feature_version = 1.0.0)
  │
  ├───────────────────────────────┐
  ▼                               ▼
LightGBM Booster              Character 1D-CNN
(37 lexical features)         (256-char int64 sequence)
  │                               │
TreeSHAP Attribution          ONNX Runtime (CPUExecutionProvider)
  │                               │
  ▼                               ▼
JSON Calibrator (LGB)         JSON Calibrator (CNN)
  └───────────────┬───────────────┘
                  ▼
       Calibrated Ensemble (alpha * P_lgb + (1 - alpha) * P_cnn)
                  ▼
       Post-Ensemble JSON Calibrator
                  ▼
       Low-FPR Thresholding (T_suspicious, T_high_risk)
         ├── Safe        ──► LLM Gate Skipped (0 LLM calls)
         ├── Suspicious  ──► Optional Gated LLM Explainer (or Deterministic Fallback)
         └── High Risk   ──► Optional Gated LLM Explainer (or Deterministic Fallback)
                  ▼
       FastAPI JSON Response (POST /scan-url)
                  ▼
       Next.js Dark Security-Console Bento UI
```

## Key Architectural Invariants

1. **Shared Training & Inference Code**: Both `ml/` scripts and `backend/` services import `linkshield_ml.parsing` and `linkshield_ml.features` directly—no duplicated feature logic.
2. **Startup-Only Artifact Loading**: All models, calibrators, thresholds, tokenizers, TreeSHAP explainers, and audit reports load once inside FastAPI's `lifespan` handler after verifying every SHA-256 checksum in `ml/artifacts/manifest.json`.
3. **Safe Artifact Serialization**: Calibration mappings are stored as plain JSON (`platt` or `isotonic` parameters) instead of pickle files.
4. **Backend Single Source of Truth**: Verdicts and thresholds are computed strictly on the backend; the frontend renders backend contracts without duplicating scoring logic.
