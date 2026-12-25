"""Train Character-level 1D-CNN with StratifiedGroupKFold on the development partition."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch
import yaml

from linkshield_ml.datasets.loader import load_dataset
from linkshield_ml.evaluation.grouped_cv import split_dev_test_grouped
from linkshield_ml.evaluation.metrics import compute_classification_metrics
from linkshield_ml.models.char_cnn import (
    CharTokenizer,
    train_char_cnn,
    train_char_cnn_grouped_cv,
)


def main() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    ds_cfg = yaml.safe_load((ml_root / "configs" / "dataset.yaml").read_text(encoding="utf-8"))
    cnn_cfg = yaml.safe_load((ml_root / "configs" / "cnn.yaml").read_text(encoding="utf-8"))
    ens_cfg = yaml.safe_load((ml_root / "configs" / "ensemble.yaml").read_text(encoding="utf-8"))

    df = load_dataset(ml_root / ds_cfg["output_path"])
    dev_df, _test_df, _split_meta = split_dev_test_grouped(
        df,
        n_splits=int(ens_cfg["n_splits"]),
        test_fold_index=int(ens_cfg["test_fold_index"]),
        random_state=int(ens_cfg["seed"]),
    )

    tokenizer = CharTokenizer(
        sequence_length=int(cnn_cfg["sequence_length"]),
        truncation_policy=str(cnn_cfg.get("truncation_policy", "right")),
    )
    X_dev_ids = tokenizer.encode_batch(dev_df["url"].astype(str).tolist())
    y_dev = dev_df["label"].to_numpy(dtype=np.int64)

    oof_probs, fold_reports, _folds = train_char_cnn_grouped_cv(
        X_dev_ids,
        y_dev,
        dev_df,
        cnn_cfg,
        vocab_size=tokenizer.vocab_size,
        n_splits=int(ens_cfg["n_splits"]),
        random_state=int(ens_cfg["seed"]),
    )
    oof_metrics = compute_classification_metrics(y_dev, oof_probs)

    # Fit final CNN on the full development partition
    final_model = train_char_cnn(
        X_dev_ids,
        y_dev,
        cnn_cfg,
        vocab_size=tokenizer.vocab_size,
        seed_offset=100,
    )

    cnn_dir = ml_root / "artifacts" / "cnn"
    cnn_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(cnn_dir / "vocabulary.json")
    torch.save(
        {
            "architecture": final_model.architecture,
            "state_dict": final_model.state_dict(),
        },
        cnn_dir / "model.pt",
    )
    (cnn_dir / "metadata.json").write_text(
        json.dumps(
            {
                "architecture": final_model.architecture,
                "sequence_length": tokenizer.sequence_length,
                "truncation_policy": tokenizer.truncation_policy,
                "fold_reports": fold_reports,
                "oof_metrics": oof_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    interim_dir = ml_root / "data" / "interim"
    interim_dir.mkdir(parents=True, exist_ok=True)
    np.save(interim_dir / "cnn_oof.npy", oof_probs)

    print(
        f"CharCNN grouped OOF: PR-AUC={oof_metrics['pr_auc']:.4f}, "
        f"ROC-AUC={oof_metrics['roc_auc']:.4f}, Brier={oof_metrics['brier_score']:.4f}"
    )


if __name__ == "__main__":
    main()
