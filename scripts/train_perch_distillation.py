from __future__ import annotations

import argparse
import json
import sys
import time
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
from src.birdclef2026.data import build_label_mapping, make_focal_split
from src.birdclef2026.distill_data import CachedTeacherFocalDataset
from src.birdclef2026.distill_model import DistillableSEDModel
from src.birdclef2026.losses import cosine_distillation_loss
from src.birdclef2026.utils import seed_everything, stage_runtime_files, to_json_safe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Perch v2 embedding distillation")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--teacher-embeddings", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backbone", default="tf_efficientnetv2_s.in21k_ft_in1k")
    parser.add_argument("--teacher-dim", type=int, default=1536)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=11)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--limit-samples", type=int, default=0)
    return parser.parse_args()


def train_epoch(model, loader, optimizer, scaler, device, use_amp):
    model.train()
    losses = []
    for waveforms, _, teacher_embeddings, _ in tqdm(loader, desc="distill train", leave=False):
        waveforms = waveforms.to(device, non_blocking=True)
        teacher_embeddings = teacher_embeddings.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(waveforms)
            loss = cosine_distillation_loss(outputs["student_embedding"], teacher_embeddings)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


@torch.no_grad()
def valid_epoch(model, loader, device, use_amp):
    model.eval()
    losses = []
    cosines = []
    for waveforms, _, teacher_embeddings, _ in tqdm(loader, desc="distill valid", leave=False):
        waveforms = waveforms.to(device, non_blocking=True)
        teacher_embeddings = teacher_embeddings.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(waveforms)
            student = torch.nn.functional.normalize(outputs["student_embedding"], dim=-1)
            teacher = torch.nn.functional.normalize(teacher_embeddings, dim=-1)
            cosine = torch.nn.functional.cosine_similarity(student, teacher, dim=-1)
            loss = 1.0 - cosine.mean()
        losses.append(float(loss.item()))
        cosines.append(float(cosine.mean().item()))
    return float(np.mean(losses)), float(np.mean(cosines))


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_runtime_files(output_dir)
    (output_dir / "distill_config.json").write_text(
        json.dumps(to_json_safe(vars(args)), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    use_amp = device.type == "cuda"

    data_root = args.data_root
    metadata = pd.read_csv(data_root / "train.csv", dtype=str)
    if args.limit_samples > 0:
        metadata = metadata.head(args.limit_samples).copy()
    label_to_index, index_to_label = build_label_mapping(
        data_root / "taxonomy.csv",
        data_root / "train.csv",
    )
    train_meta, valid_meta = make_focal_split(metadata, args.val_fraction, args.seed)
    train_set = CachedTeacherFocalDataset(
        train_meta, data_root / "train_audio", label_to_index, AudioConfig(), args.teacher_embeddings, True
    )
    valid_set = CachedTeacherFocalDataset(
        valid_meta, data_root / "train_audio", label_to_index, AudioConfig(), args.teacher_embeddings, False
    )
    loader_args = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    valid_loader = DataLoader(valid_set, shuffle=False, **loader_args)

    model = DistillableSEDModel(
        num_classes=len(index_to_label),
        teacher_dim=args.teacher_dim,
        backbone_name=args.backbone,
        audio_config=AudioConfig(),
        pretrained=args.pretrained,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_valid_loss = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, scaler, device, use_amp)
        valid_loss, valid_cosine = valid_epoch(model, valid_loader, device, use_amp)
        scheduler.step()
        row = {
            "epoch": epoch,
            "train_distill_loss": train_loss,
            "valid_distill_loss": valid_loss,
            "valid_cosine_similarity": valid_cosine,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - started,
        }
        history.append(row)
        print(json.dumps(row))
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "label_to_index": label_to_index,
                    "index_to_label": index_to_label,
                    "args": to_json_safe(vars(args)),
                    "best_valid_distill_loss": best_valid_loss,
                },
                output_dir / "best_distill.pt",
            )

    (output_dir / "distill_history.json").write_text(
        json.dumps({"history": history, "best_valid_distill_loss": best_valid_loss}, indent=2),
        encoding="utf-8",
    )
    print(f"finished: best_valid_distill_loss={best_valid_loss:.6f}; output={output_dir}")


if __name__ == "__main__":
    main()
