"""Extract frozen Perch v2 embeddings for every unlabeled soundscape window."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.birdclef2026.config import AudioConfig
from src.birdclef2026.perch_teacher import PerchONNXTeacher
from src.birdclef2026.uss_data import discover_uss_files, load_audio_file, make_non_overlapping_windows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract Perch embeddings for every USS 5-second window")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--perch-onnx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--uss-dir", type=Path, default=None)
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit-files", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    uss_dir = args.uss_dir or args.data_root / "train_soundscapes"
    labels_csv = args.labels_csv or args.data_root / "train_soundscapes_labels.csv"
    files = discover_uss_files(uss_dir, labels_csv)
    if args.limit_files > 0:
        files = files[: args.limit_files]
    if not files:
        raise FileNotFoundError("No USS files found")
    teacher = PerchONNXTeacher(args.perch_onnx, provider=args.provider)
    print(f"Perch ONNX providers: {teacher.active_providers}")
    audio_config = AudioConfig()
    embeddings_all: list[np.ndarray] = []
    filenames: list[str] = []
    starts: list[float] = []
    ends: list[float] = []
    for audio_path in tqdm(files, desc="Perch USS embeddings"):
        waveform = load_audio_file(audio_path, audio_config.sample_rate)
        windows, window_starts = make_non_overlapping_windows(waveform, audio_config)
        windows = windows / windows.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        relative_name = audio_path.relative_to(uss_dir).as_posix()
        for batch_start in range(0, len(windows), args.batch_size):
            batch = windows[batch_start : batch_start + args.batch_size]
            embeddings_all.append(teacher.encode(batch).astype(np.float16))
        filenames.extend([relative_name] * len(window_starts))
        starts.extend(window_starts)
        ends.extend([start + audio_config.clip_seconds for start in window_starts])
    embeddings = np.concatenate(embeddings_all, axis=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        filenames=np.asarray(filenames),
        start_seconds=np.asarray(starts, dtype=np.float32),
        end_seconds=np.asarray(ends, dtype=np.float32),
        embeddings=embeddings,
        teacher="Perch v2 ONNX",
    )
    print(f"Wrote {len(filenames)} USS embeddings with shape {embeddings.shape} to {args.output}")


if __name__ == "__main__":
    main()
