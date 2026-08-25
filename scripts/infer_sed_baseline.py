"""Single-model inference for the EfficientNet-B0 SED baseline.

This script intentionally does not use the 2026 winner's ensemble, Perch,
specialists, taxonomy smoothing, or rank blending. It produces the simplest
submission-compatible prediction from one sed_baseline_b0 checkpoint.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchaudio
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import soundfile as sf
except ImportError:  # pragma: no cover
    sf = None

from src.birdclef2026.config import AudioConfig
from src.birdclef2026.model import SEDModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer one EfficientNet-B0 SED checkpoint")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--test-dir", default="test_soundscapes")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sample-submission", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("submission_sed_baseline_b0.csv"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
    if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def load_audio(path: Path, sample_rate: int) -> torch.Tensor:
    try:
        waveform, source_rate = torchaudio.load(str(path))
    except RuntimeError as error:
        if sf is None:
            raise RuntimeError(
                "TorchAudio could not decode the audio and soundfile is unavailable."
            ) from error
        array, source_rate = sf.read(str(path), always_2d=True)
        waveform = torch.from_numpy(array.T.copy())

    waveform = waveform.float()
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if source_rate != sample_rate:
        waveform = torchaudio.functional.resample(
            waveform,
            orig_freq=source_rate,
            new_freq=sample_rate,
        )
    return waveform


def make_5s_windows(waveform: torch.Tensor, audio_config: AudioConfig) -> torch.Tensor:
    """Return 12 non-overlapping 5-second windows for a 60-second soundscape."""
    clip_length = audio_config.num_samples
    windows: list[torch.Tensor] = []
    for index in range(12):
        start = index * clip_length
        clip = waveform[..., start : start + clip_length]
        if clip.shape[-1] < clip_length:
            clip = F.pad(clip, (0, clip_length - clip.shape[-1]))
        clip = clip / clip.abs().amax().clamp_min(1e-8)
        windows.append(clip)
    return torch.stack(windows, dim=0)


@torch.inference_mode()
def predict_windows(
    model: SEDModel,
    windows: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    predictions: list[np.ndarray] = []
    use_amp = device.type == "cuda"
    for start in range(0, len(windows), batch_size):
        batch = windows[start : start + batch_size].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(batch)["clip_logits"]
        probabilities = torch.softmax(logits.float(), dim=-1)
        predictions.append(probabilities.cpu().numpy())
    return np.concatenate(predictions, axis=0)


def find_soundscape(test_dir: Path, stem: str) -> Path:
    candidates = sorted(test_dir.glob(f"{stem}.*"))
    if not candidates:
        raise FileNotFoundError(f"No test soundscape found for row_id stem: {stem}")
    return candidates[0]


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    audio_config = AudioConfig()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    checkpoint_args = checkpoint.get("args", {})
    label_to_index = {str(k): int(v) for k, v in checkpoint["label_to_index"].items()}
    num_classes = len(label_to_index)
    backbone = checkpoint_args.get(
        "backbone",
        "tf_efficientnet_b0.ns_jft_in1k",
    )

    model = SEDModel(
        num_classes=num_classes,
        backbone_name=backbone,
        audio_config=audio_config,
        pretrained=False,
        drop_path_rate=float(checkpoint_args.get("drop_path_rate", 0.0)),
        train_pooling="mean",
        eval_pooling="attention",
    )
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()

    sample = pd.read_csv(args.sample_submission, dtype=str)
    class_columns = list(sample.columns[1:])
    missing = [label for label in class_columns if label not in label_to_index]
    if missing:
        raise ValueError(f"Checkpoint is missing {len(missing)} submission classes: {missing[:5]}")

    test_dir = args.data_root / args.test_dir
    output = sample.copy()
    output.loc[:, class_columns] = 0.0

    row_stems: dict[str, list[tuple[int, int]]] = {}
    for row_index, row_id in enumerate(sample["row_id"].tolist()):
        stem, end_seconds = row_id.rsplit("_", 1)
        row_stems.setdefault(stem, []).append((int(end_seconds), row_index))

    for stem, row_items in tqdm(row_stems.items(), desc="soundscapes"):
        audio_path = find_soundscape(test_dir, stem)
        waveform = load_audio(audio_path, audio_config.sample_rate)
        windows = make_5s_windows(waveform, audio_config)
        predictions = predict_windows(model, windows, device, args.batch_size)

        for end_seconds, row_index in sorted(row_items):
            window_index = end_seconds // 5 - 1
            if window_index < 0 or window_index >= len(predictions):
                raise ValueError(f"Invalid row_id window: {sample.iloc[row_index]['row_id']}")
            output.loc[row_index, class_columns] = predictions[window_index][
                [label_to_index[label] for label in class_columns]
            ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"Wrote {len(output)} rows to {args.output}")
    print(f"Device: {device}; backbone: {backbone}; classes: {num_classes}")


if __name__ == "__main__":
    main()
