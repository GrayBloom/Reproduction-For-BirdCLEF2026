from __future__ import annotations

import ast
import random
from pathlib import Path
from typing import Iterable

import pandas as pd
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset

try:
    import soundfile as sf
except ImportError:  # pragma: no cover - requirements.txt installs it
    sf = None

from .config import AudioConfig


def parse_label_list(value: object) -> list[str]:
    """Parse [], Python-list strings, or semicolon-separated labels."""
    if value is None:
        return []
    if isinstance(value, float) and pd.isna(value):
        return []

    text = str(value).strip()
    if not text or text == "[]":
        return []

    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        parsed = None

    if isinstance(parsed, (list, tuple, set)):
        return [str(item) for item in parsed if str(item)]

    return [item.strip() for item in text.split(";") if item.strip()]


def build_label_mapping(
    taxonomy_csv: Path,
    train_csv: Path,
) -> tuple[dict[str, int], list[str]]:
    """Use taxonomy order and include any labels found only in train metadata."""
    taxonomy = pd.read_csv(taxonomy_csv, dtype=str)
    metadata = pd.read_csv(train_csv, dtype=str)

    labels: list[str] = []
    for label in taxonomy["primary_label"].dropna().astype(str):
        if label not in labels:
            labels.append(label)

    for column in ("primary_label", "secondary_labels"):
        for raw in metadata[column].tolist():
            values = [str(raw)] if column == "primary_label" else parse_label_list(raw)
            for label in values:
                if label and label not in labels:
                    labels.append(label)

    label_to_index = {label: index for index, label in enumerate(labels)}
    return label_to_index, labels


def make_focal_split(
    metadata: pd.DataFrame,
    val_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a robust stratified split while keeping singleton classes in train."""
    from sklearn.model_selection import train_test_split

    metadata = metadata.copy().reset_index(drop=True)
    counts = metadata["primary_label"].value_counts()
    splittable_labels = set(counts[counts >= 2].index.astype(str))

    splittable = metadata[
        metadata["primary_label"].astype(str).isin(splittable_labels)
    ].copy()
    singleton = metadata[
        ~metadata["primary_label"].astype(str).isin(splittable_labels)
    ].copy()

    if splittable.empty:
        return metadata, metadata.iloc[0:0].copy()

    train_part, val_part = train_test_split(
        splittable,
        test_size=val_fraction,
        random_state=seed,
        stratify=splittable["primary_label"].astype(str),
    )
    train_df = pd.concat([train_part, singleton], ignore_index=True)
    return train_df.reset_index(drop=True), val_part.reset_index(drop=True)


class FocalAudioDataset(Dataset):
    """Load focal clips and return waveform + multi-label target.

    The waveform stays as waveform until the model frontend so waveform MixUp
    can happen before the Mel spectrogram is computed.
    """

    def __init__(
        self,
        metadata: pd.DataFrame,
        audio_root: Path,
        label_to_index: dict[str, int],
        audio_config: AudioConfig,
        training: bool,
    ) -> None:
        self.metadata = metadata.reset_index(drop=True)
        self.audio_root = Path(audio_root)
        self.label_to_index = label_to_index
        self.audio_config = audio_config
        self.training = training

    def __len__(self) -> int:
        return len(self.metadata)

    def _target(self, row: pd.Series) -> torch.Tensor:
        target = torch.zeros(len(self.label_to_index), dtype=torch.float32)
        labels = [str(row["primary_label"])]
        labels.extend(parse_label_list(row.get("secondary_labels", "[]")))
        for label in labels:
            index = self.label_to_index.get(label)
            if index is not None:
                target[index] = 1.0
        return target

    def _fix_length(self, waveform: torch.Tensor) -> torch.Tensor:
        target_length = self.audio_config.num_samples
        current_length = waveform.shape[-1]

        if current_length > target_length:
            max_start = current_length - target_length
            start = random.randint(0, max_start) if self.training else max_start // 2
            return waveform[..., start : start + target_length]

        if current_length < target_length:
            missing = target_length - current_length
            left = random.randint(0, missing) if self.training else missing // 2
            right = missing - left
            return F.pad(waveform, (left, right))

        return waveform

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        row = self.metadata.iloc[index]
        relative_path = Path(str(row["filename"]))
        audio_path = self.audio_root / relative_path

        try:
            waveform, sample_rate = torchaudio.load(str(audio_path))
        except RuntimeError as error:
            if sf is None:
                raise RuntimeError(
                    "TorchAudio could not decode this file and soundfile is not installed. "
                    "Install requirements.txt or install soundfile manually."
                ) from error
            audio_array, sample_rate = sf.read(str(audio_path), always_2d=True)
            waveform = torch.from_numpy(audio_array.T.copy())
        waveform = waveform.float()

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sample_rate != self.audio_config.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=sample_rate,
                new_freq=self.audio_config.sample_rate,
            )

        waveform = self._fix_length(waveform)
        waveform = waveform / waveform.abs().amax().clamp_min(1e-8)
        return waveform, self._target(row), str(row["filename"])
