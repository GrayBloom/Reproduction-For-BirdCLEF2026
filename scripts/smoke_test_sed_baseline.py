from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.birdclef2026.config import AudioConfig
from src.birdclef2026.data import FocalAudioDataset, build_label_mapping
from src.birdclef2026.model import SEDModel


def main() -> None:
    data_root = Path(r"D:\RaceNew2026\BridCLEF\data")
    metadata = pd.read_csv(data_root / "train.csv", dtype=str).head(2)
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
    waveforms, targets, filenames = next(iter(DataLoader(dataset, batch_size=2)))
    # Use CPU for this smoke test. The current Windows environment reports
    # CUDA as available but is missing nvrtc-builtins64_118.dll; the rented
    # Linux CUDA environment will use GPU training through the train script.
    device = torch.device("cpu")
    model = SEDModel(
        num_classes=len(label_to_index),
        pretrained=False,
        audio_config=AudioConfig(),
    ).to(device).eval()

    with torch.no_grad():
        outputs = model(waveforms.to(device))

    print("device:", device)
    print("waveforms:", tuple(waveforms.shape))
    print("targets:", tuple(targets.shape))
    print("filenames:", filenames)
    print("clip_logits:", tuple(outputs["clip_logits"].shape))
    print("frame_logits:", tuple(outputs["frame_logits"].shape))
    print("smoke test: OK")


if __name__ == "__main__":
    main()
