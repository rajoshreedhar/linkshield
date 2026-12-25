.PHONY: help ml-install ml-data ml-validate ml-test

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

help:
	@echo "LinkShield Makefile targets:"
	@echo "  ml-install   - Install ML package in editable mode"
	@echo "  ml-data      - Generate deterministic sample dataset"
	@echo "  ml-validate  - Validate generated sample dataset"
	@echo "  ml-test      - Run ML unit tests"

ml-install:
	cd ml && ../$(PYTHON) -m pip install -e .

ml-data:
	cd ml && ../$(PYTHON) scripts/generate_sample_data.py

ml-validate:
	cd ml && ../$(PYTHON) scripts/validate_dataset.py

ml-test:
	cd ml && ../$(PYTEST) tests/ -v
