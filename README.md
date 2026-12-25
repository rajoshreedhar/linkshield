# LinkShield — Zero-Hour Phishing URL Triage Engine

LinkShield is an offline-first, lexical-only phishing URL triage engine. It scores suspicious URLs **without opening them, resolving DNS, or querying external reputation blocklists**, combining a calibrated **LightGBM + Character 1D-CNN (ONNX)** ensemble, **TreeSHAP** feature attributions, **domain-grouped leakage auditing**, a **server-gated plain-English LLM explainer**, and a **Next.js dark security-console Bento UI**.

> **Security Boundary:** LinkShield analyzes URL strings without contacting the submitted destination. This protects against target-side network interaction during scanning, but does not guarantee that the application has no network activity. The backend may communicate with its hosting platform, and the optional explanation module may communicate with a configured LLM provider.

---

## Architecture & Tech Stack

- **ML Pipeline (`ml/`)**: Python 3.11+, offline `tldextract` (pinned local PSL snapshot), LightGBM, PyTorch (CPU), ONNX + ONNX Runtime, scikit-learn (`StratifiedGroupKFold`, Platt/Isotonic JSON calibration), SHAP.
- **Backend (`backend/`)**: FastAPI, Pydantic v2, Uvicorn, startup-only SHA-256 manifest verification, query-redacted JSON logging, server-side LLM verdict gate with deterministic fallback.
- **Frontend (`frontend/`)**: Next.js 15 App Router, TypeScript, Tailwind CSS v4, Lucide icons, Inter & JetBrains Mono, mobile-first Bento console.
- **Docs (`docs/`)**: [Architecture](docs/architecture.md) · [Threat Model](docs/threat-model.md) · [Dataset Card](docs/dataset-card.md) · [Model Card](docs/model-card.md) · [API Reference](docs/api-reference.md).

---

## Quickstart (Local Development)

### 1. Python Environment & ML Pipeline
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r ml/requirements.txt
pip install -e ml/ --no-build-isolation

cd ml
python scripts/generate_sample_data.py
python scripts/validate_dataset.py
python scripts/train_lightgbm.py
python scripts/train_cnn.py
python scripts/calibrate_models.py
python scripts/train_ensemble.py
python scripts/evaluate_grouped.py
python scripts/benchmark_leakage.py
python scripts/export_onnx.py
python scripts/evaluate_final.py
pytest tests/ -v
```

### 2. Backend API (FastAPI)
```bash
pip install -r backend/requirements.txt
cd backend
cp .env.example .env
PYTHONPATH=. uvicorn app.main:app --reload --port 8000
```

Run backend tests (including zero-network & LLM gate suites):
```bash
cd backend
PYTHONPATH=. pytest tests/ -v
```

### 3. Frontend Console (Next.js)
```bash
cd frontend
cp .env.example .env.local
npm install
npx tsc --noEmit
npm run lint
npm run build
npm run dev
```

---

## Docker & Deployment

### Backend (Hugging Face Spaces / Render / Docker)
Build from the repository root so `backend/Dockerfile` can package both `ml/src`, `ml/artifacts`, and `backend/app`:

```bash
docker build -f backend/Dockerfile -t linkshield-backend .
docker run -p 7860:7860 \
  -e FRONTEND_ORIGIN=https://your-app.vercel.app \
  -e LLM_ENABLED=false \
  linkshield-backend
```

Verify health:
```bash
curl http://localhost:7860/health
```

### Frontend (Vercel)
1. Set Root Directory to `frontend`.
2. Configure environment variable `NEXT_PUBLIC_API_URL=https://your-backend-service.example`.
3. Never place private LLM API keys in `NEXT_PUBLIC_` variables.

---

## Limitations

- The bundled `v1.0.0` artifacts are trained on `linkshield-synthetic-v1` to verify the end-to-end grouped-validation pipeline. Do not present synthetic metrics as real-world phishing detection performance—retrain on real collected datasets before production triage.
- Lexical indicators highlight suspicious structure; they never constitute definitive proof of malicious intent.
