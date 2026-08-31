"""BirdCLEF classification heads trained on frozen Perch v2 embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

from .data import parse_label_list
from .uss_data import make_soft_pseudo_targets


class PerchEmbeddingClassifier(nn.Module):
    """A lightweight BirdCLEF head on top of fixed 1536-D Perch embeddings."""

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        head_type: str = "mlp",
        hidden_dim: int = 512,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.head_type = head_type
        self.input_norm = nn.LayerNorm(embedding_dim)
        if head_type == "linear":
            self.head = nn.Linear(embedding_dim, num_classes)
        elif head_type == "mlp":
            self.head = nn.Sequential(
                nn.Linear(embedding_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )
        else:
            raise ValueError(f"Unsupported head_type: {head_type}")

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.head(self.input_norm(embeddings))


def make_target(labels: list[str], label_to_index: dict[str, int]) -> torch.Tensor:
    target = torch.zeros(len(label_to_index), dtype=torch.float32)
    for label in labels:
        index = label_to_index.get(str(label))
        if index is not None:
            target[index] = 1.0
    return target


class FocalEmbeddingDataset(Dataset):
    """Focal BirdCLEF labels paired with cached Perch embeddings."""

    def __init__(
        self,
        metadata: pd.DataFrame,
        embedding_cache: Path,
        label_to_index: dict[str, int],
    ) -> None:
        self.metadata = metadata.reset_index(drop=True)
        cache = np.load(embedding_cache, allow_pickle=False)
        filenames = [str(item) for item in cache["filenames"].tolist()]
        self.embeddings = np.asarray(cache["embeddings"], dtype=np.float32)
        cache_index = {filename: index for index, filename in enumerate(filenames)}
        self.embedding_indices: list[int] = []
        self.targets: list[torch.Tensor] = []
        for _, row in self.metadata.iterrows():
            filename = str(row["filename"])
            if filename not in cache_index:
                raise KeyError(f"Missing Perch embedding for focal file: {filename}")
            labels = [str(row["primary_label"])] + parse_label_list(row.get("secondary_labels", "[]"))
            self.embedding_indices.append(cache_index[filename])
            self.targets.append(make_target(labels, label_to_index))

    def __len__(self) -> int:
        return len(self.embedding_indices)

    def __getitem__(self, index: int):
        embedding = torch.from_numpy(self.embeddings[self.embedding_indices[index]].copy())
        return embedding, self.targets[index], "focal"


class LSSEmbeddingDataset(Dataset):
    """Exact labeled soundscape windows paired with cached Perch embeddings."""

    def __init__(
        self,
        metadata: pd.DataFrame,
        embedding_cache: Path,
        label_to_index: dict[str, int],
    ) -> None:
        self.metadata = metadata.reset_index(drop=True)
        cache = np.load(embedding_cache, allow_pickle=False)
        if "window_ids" not in cache:
            raise ValueError(f"Expected window_ids in LSS embedding cache: {embedding_cache}")
        window_ids = [str(item) for item in cache["window_ids"].tolist()]
        self.embeddings = np.asarray(cache["embeddings"], dtype=np.float32)
        cache_index = {window_id: index for index, window_id in enumerate(window_ids)}
        self.embedding_indices: list[int] = []
        self.targets: list[torch.Tensor] = []
        for _, row in self.metadata.iterrows():
            window_id = f"{row['filename']}:{row['start']}-{row['end']}"
            if window_id not in cache_index:
                raise KeyError(f"Missing Perch embedding for LSS window: {window_id}")
            labels = [str(label) for label in row["labels"]]
            self.embedding_indices.append(cache_index[window_id])
            self.targets.append(make_target(labels, label_to_index))

    def __len__(self) -> int:
        return len(self.embedding_indices)

    def __getitem__(self, index: int):
        embedding = torch.from_numpy(self.embeddings[self.embedding_indices[index]].copy())
        return embedding, self.targets[index], "lss"


def _window_key(filename: str, start_seconds: float) -> tuple[str, int]:
    """Stable window key that avoids CSV floating-point representation drift."""
    return str(filename), int(round(float(start_seconds) * 1000))


class USSPseudoEmbeddingDataset(Dataset):
    """Accepted USS pseudo-label windows paired with cached Perch embeddings."""

    def __init__(
        self,
        pseudo_label_dir: Path,
        embedding_cache: Path,
        pseudo_top_k: int,
        pseudo_power: float,
        label_sum: float,
    ) -> None:
        pseudo_label_dir = Path(pseudo_label_dir)
        metadata_path = pseudo_label_dir / "pseudo_labels.csv"
        probability_path = pseudo_label_dir / "uss_teacher_predictions.npz"
        self.metadata = pd.read_csv(metadata_path, dtype={"filename": str})
        required = {"filename", "start_seconds", "cache_index", "confidence"}
        if not required.issubset(self.metadata.columns):
            raise ValueError(f"Pseudo-label metadata must contain {required}")
        if self.metadata.empty:
            raise ValueError(f"Pseudo-label metadata is empty: {metadata_path}")
        probability_cache = np.load(probability_path, allow_pickle=False)
        self.probabilities = np.asarray(probability_cache["probabilities"], dtype=np.float32)
        embedding_data = np.load(embedding_cache, allow_pickle=False)
        required_embedding_keys = {"filenames", "start_seconds", "embeddings"}
        if not required_embedding_keys.issubset(embedding_data.files):
            raise ValueError(f"USS embedding cache must contain {required_embedding_keys}")
        self.embeddings = np.asarray(embedding_data["embeddings"], dtype=np.float32)
        embedding_keys = [
            _window_key(filename, start)
            for filename, start in zip(embedding_data["filenames"].tolist(), embedding_data["start_seconds"].tolist())
        ]
        embedding_index = {key: index for index, key in enumerate(embedding_keys)}
        self.embedding_indices: list[int] = []
        for _, row in self.metadata.iterrows():
            key = _window_key(str(row["filename"]), float(row["start_seconds"]))
            if key not in embedding_index:
                raise KeyError(f"Missing USS Perch embedding for {key}")
            self.embedding_indices.append(embedding_index[key])
        cache_indices = self.metadata["cache_index"].astype(int).to_numpy()
        if cache_indices.max(initial=-1) >= len(self.probabilities):
            raise IndexError("Pseudo-label cache_index exceeds probability cache length")
        self.targets = make_soft_pseudo_targets(
            self.probabilities[cache_indices],
            top_k=pseudo_top_k,
            power=pseudo_power,
            label_sum=label_sum,
        )

    def __len__(self) -> int:
        return len(self.embedding_indices)

    def __getitem__(self, index: int):
        embedding = torch.from_numpy(self.embeddings[self.embedding_indices[index]].copy())
        target = torch.from_numpy(self.targets[index].copy())
        return embedding, target, "pseudo"
