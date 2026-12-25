# LinkShield ML Pipeline

Contains the shared offline URL parser, deterministic lexical feature extractor, effective-entity grouping logic, synthetic dataset generator, validator, and model training scripts.

## Setup

```bash
cd ml
pip install -e .
python scripts/generate_sample_data.py
python scripts/validate_dataset.py
pytest tests/ -v
```
