"""Character-level 1D-CNN model and deterministic tokenizer shared by PyTorch and ONNX."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from linkshield_ml.evaluation.grouped_cv import GroupedFoldInfo, get_grouped_cv_splits
from linkshield_ml.evaluation.metrics import compute_classification_metrics

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_ID = 0
UNK_ID = 1


def build_default_vocabulary() -> dict[str, int]:
    """Build deterministic fixed vocabulary over printable ASCII characters."""
    vocab: dict[str, int] = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    for code in range(32, 127):
        ch = chr(code)
        vocab[ch] = len(vocab)
    return vocab


class CharTokenizer:
    """Deterministic character tokenizer whose preprocessing matches PyTorch and ONNX."""

    def __init__(
        self,
        vocab: dict[str, int] | None = None,
        sequence_length: int = 256,
        truncation_policy: str = "right",
    ) -> None:
        self.vocab = dict(vocab) if vocab is not None else build_default_vocabulary()
        self.sequence_length = int(sequence_length)
        self.truncation_policy = truncation_policy
        self.pad_id = int(self.vocab[PAD_TOKEN])
        self.unk_id = int(self.vocab[UNK_TOKEN])

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode_url(self, url: str) -> np.ndarray:
        """Encode a single URL into a fixed-length int64 token ID sequence."""
        text = url.strip()
        if self.truncation_policy == "left" and len(text) > self.sequence_length:
            text = text[-self.sequence_length :]
        else:
            text = text[: self.sequence_length]

        ids = np.full(self.sequence_length, self.pad_id, dtype=np.int64)
        for idx, ch in enumerate(text):
            ids[idx] = self.vocab.get(ch, self.unk_id)
        return ids

    def encode_batch(self, urls: Iterable[str]) -> np.ndarray:
        """Encode a batch of URLs into a 2D int64 array of shape ``(N, sequence_length)``."""
        url_list = list(urls)
        if not url_list:
            return np.zeros((0, self.sequence_length), dtype=np.int64)
        return np.stack([self.encode_url(u) for u in url_list], axis=0)

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pad_token": PAD_TOKEN,
            "unk_token": UNK_TOKEN,
            "pad_id": self.pad_id,
            "unk_id": self.unk_id,
            "sequence_length": self.sequence_length,
            "truncation_policy": self.truncation_policy,
            "vocab_size": self.vocab_size,
            "vocab": self.vocab,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> CharTokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            vocab={str(k): int(v) for k, v in payload["vocab"].items()},
            sequence_length=int(payload["sequence_length"]),
            truncation_policy=str(payload.get("truncation_policy", "right")),
        )


class CharCNN(nn.Module):
    """Character-level 1D-CNN returning sigmoid phishing probabilities in ``[0, 1]``."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 32,
        conv1_channels: int = 64,
        conv1_kernel: int = 3,
        conv2_channels: int = 128,
        conv2_kernel: int = 5,
        dense_units: int = 64,
        dropout: float = 0.3,
        pad_id: int = PAD_ID,
    ) -> None:
        super().__init__()
        self.architecture = {
            "vocab_size": int(vocab_size),
            "embedding_dim": int(embedding_dim),
            "conv1_channels": int(conv1_channels),
            "conv1_kernel": int(conv1_kernel),
            "conv2_channels": int(conv2_channels),
            "conv2_kernel": int(conv2_kernel),
            "dense_units": int(dense_units),
            "dropout": float(dropout),
            "pad_id": int(pad_id),
        }
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.conv1 = nn.Conv1d(
            embedding_dim,
            conv1_channels,
            kernel_size=conv1_kernel,
            padding=conv1_kernel // 2,
        )
        self.conv2 = nn.Conv1d(
            conv1_channels,
            conv2_channels,
            kernel_size=conv2_kernel,
            padding=conv2_kernel // 2,
        )
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(conv2_channels, dense_units)
        self.fc2 = nn.Linear(dense_units, 1)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: (batch, seq_len) -> embed: (batch, seq_len, emb) -> (batch, emb, seq_len)
        x = self.embedding(input_ids).transpose(1, 2)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        # Global max pooling over sequence length (ONNX-friendly ReduceMax)
        x = torch.amax(x, dim=2)
        x = self.dropout(self.relu(self.fc1(x)))
        probs = torch.sigmoid(self.fc2(x))
        return probs


def _set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_char_cnn(
    X_train_ids: np.ndarray,
    y_train: np.ndarray,
    config: dict[str, Any],
    vocab_size: int,
    *,
    X_val_ids: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    seed_offset: int = 0,
) -> CharCNN:
    """Train a CharCNN on CPU with deterministic seeds."""
    seed = int(config.get("seed", 42)) + seed_offset
    _set_deterministic_seed(seed)

    model = CharCNN(
        vocab_size=vocab_size,
        embedding_dim=int(config.get("embedding_dim", 32)),
        conv1_channels=int(config.get("conv1_channels", 64)),
        conv1_kernel=int(config.get("conv1_kernel", 3)),
        conv2_channels=int(config.get("conv2_channels", 128)),
        conv2_kernel=int(config.get("conv2_kernel", 5)),
        dense_units=int(config.get("dense_units", 64)),
        dropout=float(config.get("dropout", 0.3)),
    )

    batch_size = int(config.get("batch_size", 128))
    epochs = int(config.get("epochs", 8))
    lr = float(config.get("learning_rate", 1e-3))
    weight_decay = float(config.get("weight_decay", 1e-4))

    train_ds = TensorDataset(
        torch.from_numpy(X_train_ids).long(),
        torch.from_numpy(y_train.astype(np.float32)).unsqueeze(1),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for _epoch in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()

        if X_val_ids is not None and y_val is not None:
            model.eval()
            with torch.no_grad():
                val_x = torch.from_numpy(X_val_ids).long()
                val_y = torch.from_numpy(y_val.astype(np.float32)).unsqueeze(1)
                val_loss = float(criterion(model(val_x), val_y).item())
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict_char_cnn(model: CharCNN, X_ids: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Run deterministic CPU inference with a PyTorch CharCNN."""
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X_ids), batch_size):
            batch = torch.from_numpy(X_ids[start : start + batch_size]).long()
            probs = model(batch).squeeze(1).cpu().numpy()
            outputs.append(probs)
    if not outputs:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(outputs, axis=0).astype(np.float64)


def train_char_cnn_grouped_cv(
    X_ids: np.ndarray,
    y: np.ndarray,
    df_meta: pd.DataFrame,
    config: dict[str, Any],
    vocab_size: int,
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, list[dict[str, Any]], list[GroupedFoldInfo]]:
    """Train CharCNN across StratifiedGroupKFold and return group-disjoint OOF probabilities."""
    folds = get_grouped_cv_splits(df_meta, n_splits=n_splits, random_state=random_state)
    oof_probs = np.zeros(len(X_ids), dtype=np.float64)
    fold_reports: list[dict[str, Any]] = []

    for fold in folds:
        model = train_char_cnn(
            X_ids[fold.train_idx],
            y[fold.train_idx],
            config,
            vocab_size=vocab_size,
            X_val_ids=X_ids[fold.val_idx],
            y_val=y[fold.val_idx],
            seed_offset=fold.fold,
        )
        val_probs = predict_char_cnn(model, X_ids[fold.val_idx])
        oof_probs[fold.val_idx] = val_probs

        fold_reports.append(
            {
                "fold": fold.fold,
                "train_size": fold.train_size,
                "val_size": fold.val_size,
                "train_unique_entities": fold.train_unique_entities,
                "val_unique_entities": fold.val_unique_entities,
                "metrics": compute_classification_metrics(y[fold.val_idx], val_probs),
            }
        )

    return oof_probs, fold_reports, folds
