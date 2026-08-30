"""Utilities for unlabeled soundscapes (USS) and cached pseudo-labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset

try:
    import soundfile as sf
except ImportError:  # pragma: no cover
    sf = None

from .config import AudioConfig


AUDIO_SUFFIXES = {".ogg", ".wav", ".flac", ".mp3"}


def discover_uss_files(soundscape_root: Path, labels_csv: Path) -> list[Path]:
    """Return train soundscapes that have no manually supplied LSS label rows."""
    soundscape_root = Path(soundscape_root)
    labels = pd.read_csv(labels_csv, dtype=str)
    if "filename" not in labels.columns:
        raise ValueError(f"Expected a filename column in {labels_csv}")

    labeled = {str(Path(name)).replace("\\", "/") for name in labels["filename"].dropna()}
    labeled_basenames = {Path(name).name for name in labeled}
    files = sorted(
        path
        for path in soundscape_root.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
    )
    return [
        path
        for path in files
        if path.relative_to(soundscape_root).as_posix() not in labeled
        and path.name not in labeled_basenames
    ]


def load_audio_file(path: Path, sample_rate: int) -> torch.Tensor:
    """Load, mono-convert, resample, and peak-normalize a complete soundscape."""
    try:
        waveform, source_rate = torchaudio.load(str(path))
    except RuntimeError as error:
        if sf is None:
            raise RuntimeError(f"Could not decode {path}; soundfile is unavailable") from error
        audio, source_rate = sf.read(str(path), always_2d=True)
        waveform = torch.from_numpy(audio.T.copy())

    waveform = waveform.float()
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if source_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_rate, sample_rate)
    return waveform / waveform.abs().amax().clamp_min(1e-8)


def load_audio_segment(path: Path, start_seconds: float, audio_config: AudioConfig) -> torch.Tensor:
    """Decode only one 5-second window when possible, avoiding full-file IO in training."""
    target_frames = audio_config.num_samples
    if sf is not None:
        with sf.SoundFile(str(path)) as handle:
            source_rate = handle.samplerate
            handle.seek(int(round(start_seconds * source_rate)))
            audio = handle.read(
                int(round(audio_config.clip_seconds * source_rate)),
                always_2d=True,
            )
        waveform = torch.from_numpy(audio.T.copy()).float()
    else:
        waveform, source_rate = torchaudio.load(str(path))
        start_frame = int(round(start_seconds * source_rate))
        source_frames = int(round(audio_config.clip_seconds * source_rate))
        waveform = waveform[..., start_frame : start_frame + source_frames].float()
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if source_rate != audio_config.sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_rate, audio_config.sample_rate)
    if waveform.shape[-1] < target_frames:
        waveform = F.pad(waveform, (0, target_frames - waveform.shape[-1]))
    else:
        waveform = waveform[..., :target_frames]
    return waveform / waveform.abs().amax().clamp_min(1e-8)


def make_non_overlapping_windows(
    waveform: torch.Tensor,
    audio_config: AudioConfig,
) -> tuple[torch.Tensor, list[float]]:
    """Split an arbitrary-length waveform into padded, non-overlapping 5 s clips."""
    clip_samples = audio_config.num_samples
    num_windows = max(1, int(np.ceil(waveform.shape[-1] / clip_samples)))
    windows: list[torch.Tensor] = []
    starts: list[float] = []
    for window_index in range(num_windows):
        start_sample = window_index * clip_samples
        clip = waveform[..., start_sample : start_sample + clip_samples]
        if clip.shape[-1] < clip_samples:
            clip = F.pad(clip, (0, clip_samples - clip.shape[-1]))
        windows.append(clip)
        starts.append(window_index * audio_config.clip_seconds)
    return torch.stack(windows, dim=0), starts


class PseudoLabelDataset(Dataset):
    """Read accepted USS windows and their cached teacher probability vectors."""

    def __init__(
        self,
        metadata_csv: Path,
        prediction_cache: Path,
        soundscape_root: Path,
        audio_config: AudioConfig,
        pseudo_top_k: int,
        pseudo_power: float,
        label_sum: float,
    ) -> None:
        self.metadata = pd.read_csv(metadata_csv, dtype={"filename": str})
        required = {"filename", "start_seconds", "cache_index", "confidence"}
        if not required.issubset(self.metadata.columns):
            raise ValueError(f"Pseudo-label metadata must contain {required}")
        if self.metadata.empty:
            raise ValueError("Pseudo-label metadata is empty; lower the filter threshold first")
        if pseudo_top_k < 1:
            raise ValueError("pseudo_top_k must be positive")
        if pseudo_power <= 0:
            raise ValueError("pseudo_power must be positive")

        cache = np.load(prediction_cache, allow_pickle=False)
        self.probabilities = cache["probabilities"]
        self.soundscape_root = Path(soundscape_root)
        self.audio_config = audio_config
        self.pseudo_top_k = pseudo_top_k
        self.pseudo_power = pseudo_power
        self.label_sum = label_sum

    def __len__(self) -> int:
        return len(self.metadata)

    def _target(self, cache_index: int) -> torch.Tensor:
        probabilities = torch.from_numpy(self.probabilities[cache_index].astype(np.float32, copy=True))
        top_k = min(self.pseudo_top_k, len(probabilities))
        top_indices = torch.topk(probabilities, k=top_k).indices
        target = torch.zeros_like(probabilities)
        target[top_indices] = probabilities[top_indices].pow(self.pseudo_power)
        return target / target.sum().clamp_min(1e-8) * self.label_sum

    def __getitem__(self, index: int):
        row = self.metadata.iloc[index]
        waveform = load_audio_segment(
            self.soundscape_root / str(row["filename"]),
            float(row["start_seconds"]),
            self.audio_config,
        )
        return (
            waveform,
            self._target(int(row["cache_index"])),
            float(row["confidence"]),
            f"{row['filename']}:{row['start_seconds']}",
        )


def pseudo_sampling_weights(metadata: pd.DataFrame) -> torch.DoubleTensor:
    """Prefer soundscapes with more confident total teacher evidence."""
    file_confidence = metadata.groupby("filename")["confidence"].sum()
    weights = metadata["filename"].map(file_confidence).astype(float).to_numpy()
    return torch.as_tensor(weights / max(weights.mean(), 1e-8), dtype=torch.double)
