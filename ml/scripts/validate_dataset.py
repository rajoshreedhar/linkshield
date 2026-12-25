"""CLI script to validate the LinkShield dataset and check generator reproducibility."""

from __future__ import annotations

import json
from pathlib import Path
import yaml

from linkshield_ml.datasets.generator import GeneratorConfig, generate_synthetic_dataset
from linkshield_ml.datasets.loader import load_dataset
from linkshield_ml.datasets.validation import validate_dataset


def main() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    config_path = ml_root / "configs" / "dataset.yaml"
    with config_path.open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh)

    dataset_path = ml_root / raw_cfg["output_path"]
    df = load_dataset(dataset_path)
    report = validate_dataset(df)

    # Reproducibility check: regenerating with the same config must match exactly
    cfg = GeneratorConfig(
        seed=int(raw_cfg["seed"]),
        num_entities=int(raw_cfg["num_entities"]),
        min_urls_per_entity=int(raw_cfg["min_urls_per_entity"]),
        max_urls_per_entity=int(raw_cfg["max_urls_per_entity"]),
        phishing_entity_ratio=float(raw_cfg["phishing_entity_ratio"]),
        source_tag=str(raw_cfg["source_tag"]),
    )
    regen = generate_synthetic_dataset(cfg)
    if not df["url"].tolist() == regen["url"].tolist() or not df["label"].tolist() == regen["label"].tolist():
        raise ValueError("Reproducibility check failed: regenerated dataset does not match saved file.")

    report["reproducible"] = True
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
