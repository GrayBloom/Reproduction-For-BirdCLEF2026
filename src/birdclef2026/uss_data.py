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
        target = make_soft_pseudo_targets(
            self.probabilities[[cache_index]],
            top_k=self.pseudo_top_k,
            power=self.pseudo_power,
            label_sum=self.label_sum,
        )[0]
        return torch.from_numpy(target)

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


def make_soft_pseudo_targets(
    probabilities: np.ndarray,
    top_k: int,
    power: float,
    label_sum: float,
) -> np.ndarray:
    """Apply the same sparse soft-target transform used during USS training."""
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if probabilities.ndim != 2:
        raise ValueError(f"Expected [windows, classes] probabilities, got {probabilities.shape}")
    if top_k < 1 or power <= 0 or label_sum <= 0:
        raise ValueError("top_k, power, and label_sum must be positive")
    top_k = min(top_k, probabilities.shape[1])
    top_indices = np.argpartition(-probabilities, kth=top_k - 1, axis=1)[:, :top_k]
    targets = np.zeros_like(probabilities, dtype=np.float32)
    selected = np.take_along_axis(probabilities, top_indices, axis=1) ** power
    np.put_along_axis(targets, top_indices, selected, axis=1)
    return targets / np.maximum(targets.sum(axis=1, keepdims=True), 1e-8) * label_sum


def pseudo_max_label_sum_weights(
    dataset: PseudoLabelDataset,
) -> tuple[torch.DoubleTensor, dict[str, float | int | str]]:
    """Sample USS windows by per-file sum of per-class soft-target maxima.

    For every source soundscape, take the maximum transformed soft target for
    each class across its accepted windows, then sum those class maxima. Every
    window from the same file receives that file score divided by its accepted
    window count. Thus a file's *total* sampling mass is its label-max sum,
    rather than being inflated by repeated calls of one species.
    """
    metadata = dataset.metadata.reset_index(drop=True)
    cache_indices = metadata["cache_index"].astype(int).to_numpy()
    targets = make_soft_pseudo_targets(
        dataset.probabilities[cache_indices],
        top_k=dataset.pseudo_top_k,
        power=dataset.pseudo_power,
        label_sum=dataset.label_sum,
    )
    filenames = metadata["filename"].astype(str).to_numpy()
    unique_files, inverse = np.unique(filenames, return_inverse=True)
    file_scores = np.zeros(len(unique_files), dtype=np.float64)
    file_counts = np.bincount(inverse, minlength=len(unique_files)).astype(np.float64)
    for file_index in range(len(unique_files)):
        file_targets = targets[inverse == file_index]
        file_scores[file_index] = float(file_targets.max(axis=0).sum())

    weights = file_scores[inverse] / np.maximum(file_counts[inverse], 1.0)
    weights = weights / max(float(weights.mean()), 1e-8)
    diagnostics: dict[str, float | int | str] = {
        "method": "per_file_class_max_sum",
        "accepted_windows": int(len(metadata)),
        "source_soundscapes": int(len(unique_files)),
        "mean_accepted_windows_per_file": float(file_counts.mean()),
        "file_label_max_sum_min": float(file_scores.min()),
        "file_label_max_sum_median": float(np.median(file_scores)),
        "file_label_max_sum_max": float(file_scores.max()),
        "row_weight_min": float(weights.min()),
        "row_weight_median": float(np.median(weights)),
        "row_weight_max": float(weights.max()),
    }
    return torch.as_tensor(weights, dtype=torch.double), diagnostics


def pseudo_legacy_confidence_weights(metadata: pd.DataFrame) -> torch.DoubleTensor:
    """Previous proxy sampler, retained only for ablation compatibility."""
    file_confidence = metadata.groupby("filename")["confidence"].sum()
    weights = metadata["filename"].map(file_confidence).astype(float).to_numpy()
    return torch.as_tensor(weights / max(weights.mean(), 1e-8), dtype=torch.double)
