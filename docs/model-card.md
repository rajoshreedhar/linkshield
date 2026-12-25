# LinkShield Model Card (`v1.0.0`)

## Model Overview

LinkShield `v1.0.0` is a calibrated two-branch lexical URL classifier:
1. **LightGBM (`lightgbm/model.txt`)**: Gradient-boosted decision trees trained on 37 versioned deterministic lexical features (`feature_version = 1.0.0`). Never consumes raw domain identity or high-cardinality entity strings.
2. **Character-Level 1D-CNN (`cnn/linkshield_cnn.onnx`)**: PyTorch neural network (Embedding `32` → Conv1D `64, k=3` → Conv1D `128, k=5` → Global Max Pool → Dense `64` + Dropout `0.3` → Sigmoid) operating on fixed 256-character ASCII token sequences, exported to CPU ONNX Runtime with verified numerical parity (`max_abs_diff = 1.2e-7`).

## Evaluation & Leakage Control

- **Splitting**: 80/20 group-disjoint dev/test holdout on `effective_entity` (`entity_overlap = 0`), followed by 5-fold `StratifiedGroupKFold` on the dev partition.
- **Calibration**: Individual Platt vs. Isotonic comparison on group-disjoint dev OOF predictions (minimizing Brier score / log loss), persisted as JSON (`calibration/lightgbm.json`, `calibration/cnn.json`, `calibration/ensemble.json`).
- **Thresholds**: Selected strictly on validation OOF predictions under explicit FPR budgets (`suspicious_max_fpr = 0.05`, `high_risk_max_fpr = 0.01`, `min_recall_objective = 0.80`), persisted in `thresholds/production.json`.
- **Explainability**: TreeSHAP (`shap.TreeExplainer`) explains the **LightGBM component specifically** (not the CNN branch), returning top-6 features ranked by `|impact|`.

## Intended Use & Limitations

- **Intended Use**: Rapid zero-network lexical triage to surface structural phishing indicators before a user or analyst interacts with an untrusted link.
- **Out-of-Scope Use**: Definitive legal/forensic attribution, automated account suspension without human review, or real-world deployment using the current synthetic-trained weights without retraining on real phishing/benign corpora.
- **Known Failure Cases**:
  - Compromised legitimate domains hosting phishing pages on clean short paths.
  - Legitimate enterprise SSO/OAuth URLs with high-entropy tokens and long query strings.
  - Non-ASCII legitimate internationalized domains triggering Punycode indicators.
