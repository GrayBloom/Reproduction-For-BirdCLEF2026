from __future__ import annotations

from pathlib import Path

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


def labels_from_semicolon(value: object) -> list[str]:
    if value is None or pd.isna(value):
        return []
    return [label.strip() for label in str(value).split(";") if label.strip()]


def timestamp_to_seconds(value: object) -> float:
    parts = [float(part) for part in str(value).split(":")]
    if len(parts) != 3:
        raise ValueError(f"Expected HH:MM:SS timestamp, got {value!r}")
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def build_lss_metadata(labels_csv: Path) -> pd.DataFrame:
    """Group multiple label rows belonging to the same 5-second LSS window."""
    labels = pd.read_csv(labels_csv, dtype=str)
    required = {"filename", "start", "end", "primary_label"}
    if not required.issubset(labels.columns):
        raise ValueError(f"LSS labels must contain {required}, got {set(labels.columns)}")

    rows: list[dict[str, object]] = []
    for (filename, start, end), group in labels.groupby(["filename", "start", "end"], sort=False):
        target_labels: list[str] = []
        for raw in group["primary_label"].tolist():
            for label in labels_from_semicolon(raw):
                if label not in target_labels:
                    target_labels.append(label)
        rows.append(
            {
                "filename": filename,
                "start": start,
                "end": end,
                "labels": target_labels,
            }
        )
    return pd.DataFrame(rows)


class LabeledSoundscapeDataset(Dataset):
    """Exact 5-second windows from labeled train soundscapes."""

    def __init__(
        self,
        metadata: pd.DataFrame,
        soundscape_root: Path,
        label_to_index: dict[str, int],
        audio_config: AudioConfig,
    ) -> None:
        self.metadata = metadata.reset_index(drop=True)
        self.soundscape_root = Path(soundscape_root)
        self.label_to_index = label_to_index
        self.audio_config = audio_config

    def __len__(self) -> int:
        return len(self.metadata)

    def _target(self, labels: list[str]) -> torch.Tensor:
        target = torch.zeros(len(self.label_to_index), dtype=torch.float32)
        for label in labels:
            index = self.label_to_index.get(str(label))
            if index is not None:
                target[index] = 1.0
        return target

    def _load_segment(self, path: Path, start_seconds: float) -> torch.Tensor:
        target_frames = self.audio_config.num_samples
        if sf is not None:
            with sf.SoundFile(str(path)) as handle:
                start_frame = int(round(start_seconds * handle.samplerate))
                source_frames = int(round(self.audio_config.clip_seconds * handle.samplerate))
                handle.seek(start_frame)
                audio = handle.read(source_frames, always_2d=True)
                sample_rate = handle.samplerate
            waveform = torch.from_numpy(audio.T.copy()).float()
        else:
            waveform, sample_rate = torchaudio.load(str(path))
            start_frame = int(round(start_seconds * sample_rate))
            source_frames = int(round(self.audio_config.clip_seconds * sample_rate))
            waveform = waveform[..., start_frame : start_frame + source_frames].float()

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sample_rate != self.audio_config.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=sample_rate,
                new_freq=self.audio_config.sample_rate,
            )
        if waveform.shape[-1] < target_frames:
            waveform = F.pad(waveform, (0, target_frames - waveform.shape[-1]))
        else:
            waveform = waveform[..., :target_frames]
        return waveform / waveform.abs().amax().clamp_min(1e-8)

    def __getitem__(self, index: int):
        row = self.metadata.iloc[index]
        path = self.soundscape_root / str(row["filename"])
        waveform = self._load_segment(path, timestamp_to_seconds(row["start"]))
        target = self._target(row["labels"])
        window_id = f"{row['filename']}:{row['start']}-{row['end']}"
        return waveform, target, window_id
