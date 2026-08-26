from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import AudioConfig
from .data import FocalAudioDataset


class CachedTeacherFocalDataset(Dataset):
    """Focal audio dataset paired with precomputed Perch embeddings."""

    def __init__(
        self,
        metadata,
        audio_root: Path,
        label_to_index: dict[str, int],
        audio_config: AudioConfig,
        embedding_cache: Path,
        training: bool,
    ) -> None:
        self.base = FocalAudioDataset(
            metadata=metadata,
            audio_root=audio_root,
            label_to_index=label_to_index,
            audio_config=audio_config,
            training=training,
        )
        cache = np.load(embedding_cache, allow_pickle=False)
        filenames = [str(value) for value in cache["filenames"].tolist()]
        self.embeddings = np.asarray(cache["embeddings"], dtype=np.float32)
        self.embedding_by_filename = {
            filename: index for index, filename in enumerate(filenames)
        }

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        waveform, target, filename = self.base[index]
        cache_index = self.embedding_by_filename.get(filename)
        if cache_index is None:
            raise KeyError(f"Missing Teacher embedding for {filename}")
        teacher_embedding = torch.from_numpy(self.embeddings[cache_index])
        return waveform, target, teacher_embedding, filename
