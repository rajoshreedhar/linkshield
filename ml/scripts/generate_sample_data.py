"""CLI script to generate the deterministic LinkShield sample dataset."""

from __future__ import annotations

from pathlib import Path
import yaml

from linkshield_ml.datasets.generator import GeneratorConfig, generate_synthetic_dataset
from linkshield_ml.datasets.loader import save_dataset


def main() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    config_path = ml_root / "configs" / "dataset.yaml"
    with config_path.open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh)

    cfg = GeneratorConfig(
        seed=int(raw_cfg["seed"]),
        num_entities=int(raw_cfg["num_entities"]),
        min_urls_per_entity=int(raw_cfg["min_urls_per_entity"]),
        max_urls_per_entity=int(raw_cfg["max_urls_per_entity"]),
        phishing_entity_ratio=float(raw_cfg["phishing_entity_ratio"]),
        source_tag=str(raw_cfg["source_tag"]),
    )

    df = generate_synthetic_dataset(cfg)
    output_path = ml_root / raw_cfg["output_path"]
    saved_path = save_dataset(df, output_path)

    print(
        f"Generated {len(df)} URLs across {df['effective_entity'].nunique()} unique entities "
        f"(positive rate={df['label'].mean():.3f}) -> {saved_path}"
    )


if __name__ == "__main__":
    main()
