"""Extract frozen Perch v2 embeddings for the exact labeled soundscape windows."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.birdclef2026.config import AudioConfig
from src.birdclef2026.data import build_label_mapping
from src.birdclef2026.lss_data import LabeledSoundscapeDataset, build_lss_metadata
from src.birdclef2026.perch_teacher import PerchONNXTeacher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract Perch v2 embeddings for BirdCLEF LSS windows")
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
    label_to_index, _ = build_label_mapping(args.data_root / "taxonomy.csv", args.data_root / "train.csv")
    metadata = build_lss_metadata(args.data_root / "train_soundscapes_labels.csv")
    if args.limit_samples > 0:
        metadata = metadata.head(args.limit_samples).copy()
    dataset = LabeledSoundscapeDataset(
        metadata,
        args.data_root / "train_soundscapes",
        label_to_index,
        AudioConfig(),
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
    embeddings: list[np.ndarray] = []
    window_ids: list[str] = []
    for waveforms, _, batch_window_ids in tqdm(loader, desc="Perch LSS embeddings"):
        embeddings.append(teacher.encode(waveforms))
        window_ids.extend(batch_window_ids)

    embedding_array = np.concatenate(embeddings, axis=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        window_ids=np.asarray(window_ids),
        embeddings=embedding_array.astype(np.float32),
        teacher="Perch v2 ONNX",
    )
    print(f"Wrote {len(window_ids)} LSS embeddings with shape {embedding_array.shape} to {args.output}")


if __name__ == "__main__":
    main()
