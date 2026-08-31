"""BirdCLEF classification heads trained on frozen Perch v2 embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

from .data import parse_label_list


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
