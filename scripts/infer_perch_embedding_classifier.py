"""Kaggle-compatible inference for a frozen Perch ONNX + BirdCLEF head model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.birdclef2026.config import AudioConfig
from src.birdclef2026.perch_classifier import PerchEmbeddingClassifier
from src.birdclef2026.perch_teacher import PerchONNXTeacher
from src.birdclef2026.uss_data import AUDIO_SUFFIXES, load_audio_file, make_non_overlapping_windows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer a frozen Perch embedding BirdCLEF classifier")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--test-dir", default="test_soundscapes")
    parser.add_argument("--train-dir", default="train_soundscapes")
    parser.add_argument("--smoke-n", type=int, default=3)
    parser.add_argument("--perch-onnx", type=Path, required=True)
    parser.add_argument("--perch-provider", default="CPUExecutionProvider")
    parser.add_argument("--head-checkpoint", type=Path, required=True)
    parser.add_argument("--sample-submission", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def load_trusted_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def resolve_dir(data_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else data_root / path


def find_soundscape(directory: Path, stem: str) -> Path:
    candidates = sorted(
        path
        for path in directory.rglob(f"{stem}.*")
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
    )
    if not candidates:
        candidates = sorted(
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES and path.stem.lower() == stem.lower()
        )
    if not candidates:
        raise FileNotFoundError(f"No soundscape found for {stem} in {directory}")
    return candidates[0]


@torch.inference_mode()
def predict_windows(
    perch: PerchONNXTeacher,
    head: PerchEmbeddingClassifier,
    windows: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    predictions: list[np.ndarray] = []
    for start in range(0, len(windows), batch_size):
        embeddings = perch.encode(windows[start : start + batch_size])
        tensor = torch.from_numpy(embeddings).to(device, non_blocking=True)
        logits = head(tensor)
        predictions.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(predictions, axis=0)


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    checkpoint = load_trusted_checkpoint(args.head_checkpoint)
    head = PerchEmbeddingClassifier(**checkpoint["head_config"])
    head.load_state_dict(checkpoint["model_state"], strict=True)
    head.to(device).eval()
    label_to_index = {str(key): int(value) for key, value in checkpoint["label_to_index"].items()}
    perch = PerchONNXTeacher(args.perch_onnx, provider=args.perch_provider)
    print(f"Perch providers: {perch.active_providers}; head device: {device}")

    sample = pd.read_csv(args.sample_submission, dtype={"row_id": str})
    class_columns = list(sample.columns[1:])
    missing = [label for label in class_columns if label not in label_to_index]
    if missing:
        raise ValueError(f"Head checkpoint is missing submission labels: {missing[:5]}")
    test_dir = resolve_dir(args.data_root, args.test_dir)
    test_has_audio = test_dir.exists() and any(path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES for path in test_dir.rglob("*"))
    smoke_mode = not test_has_audio
    if smoke_mode:
        train_dir = resolve_dir(args.data_root, args.train_dir)
        smoke_files = sorted(path for path in train_dir.rglob("*") if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES)[: args.smoke_n]
        if not smoke_files:
            raise FileNotFoundError(f"No smoke-test soundscapes found in {train_dir}")
        rows = [(f"{path.stem}_{(index + 1) * 5}", path, index) for path in smoke_files for index in range(12)]
        output = pd.DataFrame({"row_id": [row[0] for row in rows]})
        output[class_columns] = 0.0
        file_jobs = [(path.stem, path, [row_index for row_index, row in enumerate(rows) if row[1] == path]) for path in smoke_files]
        print(f"Test directory has no audio; smoke mode uses {len(smoke_files)} train soundscapes")
    else:
        output = sample.copy()
        output.loc[:, class_columns] = 0.0
        jobs: dict[str, list[tuple[int, int]]] = {}
        for row_index, row_id in enumerate(sample["row_id"].tolist()):
            stem, end_second = row_id.rsplit("_", 1)
            jobs.setdefault(stem, []).append((int(end_second), row_index))
        file_jobs = [(stem, find_soundscape(test_dir, stem), row_items) for stem, row_items in jobs.items()]

    audio_config = AudioConfig()
    class_indices = [label_to_index[label] for label in class_columns]
    for _, audio_path, row_items in tqdm(file_jobs, desc="soundscapes"):
        waveform = load_audio_file(audio_path, audio_config.sample_rate)
        windows, _ = make_non_overlapping_windows(waveform, audio_config)
        # Match focal/LSS cache construction: peak-normalize each 5-second input.
        windows = windows / windows.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        predictions = predict_windows(perch, head, windows, device, args.batch_size)
        if smoke_mode:
            for window_index, row_index in enumerate(row_items):
                output.loc[row_index, class_columns] = predictions[window_index, class_indices]
        else:
            for end_second, row_index in row_items:
                window_index = end_second // 5 - 1
                if window_index < 0 or window_index >= len(predictions):
                    raise ValueError(f"Invalid window in row_id: {sample.iloc[row_index]['row_id']}")
                output.loc[row_index, class_columns] = predictions[window_index, class_indices]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    meta = {"smoke_mode": smoke_mode, "num_soundscapes": len(file_jobs), "num_rows": len(output), "perch_onnx": str(args.perch_onnx), "head_checkpoint": str(args.head_checkpoint), "perch_provider": args.perch_provider, "head_device": str(device)}
    Path(str(args.output) + ".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {len(output)} rows to {args.output}; smoke_mode={smoke_mode}")


if __name__ == "__main__":
    main()
