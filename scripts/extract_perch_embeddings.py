from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.birdclef2026.config import AudioConfig
from src.birdclef2026.data import FocalAudioDataset, build_label_mapping
from src.birdclef2026.perch_teacher import PerchONNXTeacher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract Perch v2 embeddings for focal audio")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--perch-onnx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--limit-samples", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    missing = [
        name for name in ("torch", "torchaudio", "pandas", "soundfile")
        if importlib.util.find_spec(name) is None
    ]
    if missing:
        raise ModuleNotFoundError(
            f"Missing packages: {missing}. Install requirements-perch-distill.txt first."
        )
    data_root = args.data_root
    metadata = pd.read_csv(data_root / "train.csv", dtype=str)
    if args.limit_samples > 0:
        metadata = metadata.head(args.limit_samples).copy()

    label_to_index, _ = build_label_mapping(
        data_root / "taxonomy.csv",
        data_root / "train.csv",
    )
    dataset = FocalAudioDataset(
        metadata=metadata,
        audio_root=data_root / "train_audio",
        label_to_index=label_to_index,
        audio_config=AudioConfig(),
        training=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
    )
    teacher = PerchONNXTeacher(args.perch_onnx, provider=args.provider)
    print(f"ONNX Runtime active providers: {teacher.active_providers}")
    print(f"Perch embedding output: {teacher.embedding_output_name}")

    embeddings: list[np.ndarray] = []
    filenames: list[str] = []
    for waveforms, _, batch_filenames in tqdm(loader, desc="Perch embeddings"):
        embeddings.append(teacher.encode(waveforms))
        filenames.extend(batch_filenames)

    embedding_array = np.concatenate(embeddings, axis=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        filenames=np.asarray(filenames),
        embeddings=embedding_array.astype(np.float32),
        teacher="Perch v2 ONNX",
    )
    print(f"Wrote {len(filenames)} embeddings with shape {embedding_array.shape} to {args.output}")


if __name__ == "__main__":
    main()
