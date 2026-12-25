FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ENVIRONMENT=production \
    HOST=0.0.0.0 \
    PORT=7860 \
    MODEL_ARTIFACT_DIR=/app/artifacts

WORKDIR /app

# Install minimal runtime system libs required by LightGBM (libgomp1)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd --create-home --shell /usr/sbin/nologin linkshield

# Install shared linkshield_ml package (runtime parser, features, calibration, thresholds)
COPY ml/pyproject.toml /app/ml/pyproject.toml
COPY ml/src /app/ml/src
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir /app/ml

# Install backend runtime dependencies (excluding dev/test packages)
COPY backend/requirements.txt /app/backend/requirements.txt
RUN grep -vE '^(pytest|httpx)' /app/backend/requirements.txt > /tmp/runtime-requirements.txt && \
    echo "httpx>=0.27.0" >> /tmp/runtime-requirements.txt && \
    pip install --no-cache-dir -r /tmp/runtime-requirements.txt && \
    rm -f /tmp/runtime-requirements.txt

# Copy backend source and verified versioned model artifacts
COPY backend/app /app/app
COPY ml/artifacts /app/artifacts

RUN chown -R linkshield:linkshield /app
USER linkshield

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; p = os.environ.get('PORT', '7860'); urllib.request.urlopen(f'http://127.0.0.1:{p}/health', timeout=3)"

CMD ["sh", "-c", "uvicorn app.main:app --host ${HOST:-0.0.0.0} --port ${PORT:-7860}"]
