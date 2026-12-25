# LinkShield API Reference

Base URL (local): `http://localhost:8000` (Docker default: `http://localhost:7860`).

## `GET /health`

Verifies application startup, manifest checksums, LightGBM booster, ONNX Runtime session, and feature schema availability.

- **200 OK**:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_version": "1.0.0"
}
```
- **503 Service Unavailable**: Returned when required artifacts are unavailable.

## `POST /scan-url`

Scores a submitted URL using zero-network lexical analysis.

### Request
```json
{
  "url": "https://example.com/login"
}
```
- `url`: required string, `1 <= len <= 2048`. Extra JSON fields are forbidden (`422`).

### Response (`200 OK`)
Returns `scan_id`, `submitted_url`, `verdict` (`Safe` | `Suspicious` | `High Risk`), `risk_probability` (`[0, 1]`), `confidence_label` (`Low` | `Moderate` | `High`), `model_scores` (`lightgbm`, `cnn`, `ensemble`), `thresholds` (`suspicious`, `high_risk`), `features` (10 summary lexical indicators), `attributions` (top-6 LightGBM TreeSHAP features), `explanation` (`generated` | `fallback` | `not_required` | `unavailable`), `metadata` (`model_version`, `feature_version`, `llm_invoked`), and `latency_ms`.

## `POST /scan-text`

Safely extracts all URLs (including analyst-defanged `hxxp://` and `[.]` links) from pasted email bodies or message logs strictly in memory and triages each using the zero-network pipeline.

### Request
```json
{
  "text": "Review https://example.com/docs or hxxp://paypal[.]com@192.168.1.50/login",
  "max_urls": 25
}
```
- `text`: required string (`1 <= len <= 20000`). `max_urls`: integer `1..50` (default `25`).

### Response (`200 OK`)
Returns `extracted_count`, `scanned_count`, `highest_verdict`, `summary_counts` (`Safe`, `Suspicious`, `High Risk`), `results` (array of `ScanResponse` sorted by descending `risk_probability`), and `latency_ms`.

## `GET /audit-metrics`

Serves the precomputed versioned random-vs-grouped leakage evaluation report (`ml/artifacts/audit_metrics.json`). Never recalculates evaluation per request and never exposes raw URLs.

## Error Contract

All errors return:
```json
{
  "error": {
    "code": "INVALID_URL",
    "message": "The submitted input could not be parsed as a valid URL.",
    "request_id": "req_a1b2c3d4e5f6"
  }
}
```

| HTTP Status | Code | Meaning |
| --- | --- | --- |
| `400` | `INVALID_URL` | Malformed, empty, unsupported-scheme, or hostless URL |
| `422` | `VALIDATION_ERROR` | Request schema validation failure |
| `500` | `INTERNAL_ERROR` | Unexpected internal error |
| `503` | `MODEL_UNAVAILABLE` | Model artifacts not loaded |
