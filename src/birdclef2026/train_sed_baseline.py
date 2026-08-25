from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import AudioConfig, BaselineConfig
from .data import FocalAudioDataset, build_label_mapping, make_focal_split
from .losses import SoftTargetCrossEntropy, waveform_mixup
from .metrics import macro_roc_auc
from .model import SEDModel
from .utils import AverageMeter, save_json, seed_everything, stage_runtime_files


def parse_args() -> argparse.Namespace:
    defaults = BaselineConfig()
    parser = argparse.ArgumentParser(description="BirdCLEF2026 5-second SED baseline")
    parser.add_argument("--data-root", type=Path, default=defaults.data_root)
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    parser.add_argument("--backbone", default=defaults.backbone)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--val-fraction", type=float, default=defaults.val_fraction)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--mixup-probability", type=float, default=defaults.mixup_probability)
    parser.add_argument("--mixup-lambda", type=float, default=defaults.mixup_lambda)
    parser.add_argument("--drop-path-rate", type=float, default=defaults.drop_path_rate)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-normalize-targets", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--limit-samples", type=int, default=0)
    return parser.parse_args()


def train_one_epoch(
    model: SEDModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: SoftTargetCrossEntropy,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    args: argparse.Namespace,
) -> float:
    model.train()
    meter = AverageMeter()
    use_amp = device.type == "cuda" and not args.no_amp

    for waveforms, targets, _ in tqdm(loader, desc="train", leave=False):
        waveforms = waveforms.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            waveforms, targets = waveform_mixup(
                waveforms,
                targets,
                probability=args.mixup_probability,
                lam=args.mixup_lambda,
            )
            outputs = model(waveforms)
            loss = criterion(outputs["clip_logits"], targets)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        meter.update(loss.item(), waveforms.shape[0])

    return meter.average


@torch.no_grad()
def evaluate(
    model: SEDModel,
    loader: DataLoader,
    criterion: SoftTargetCrossEntropy,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, np.ndarray, np.ndarray, list[str]]:
    model.eval()
    meter = AverageMeter()
    all_targets: list[np.ndarray] = []
    all_predictions: list[np.ndarray] = []
    all_filenames: list[str] = []

    for waveforms, targets, filenames in tqdm(loader, desc="valid", leave=False):
        waveforms = waveforms.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(waveforms)
            loss = criterion(outputs["clip_logits"], targets)

        probabilities = torch.softmax(outputs["clip_logits"].float(), dim=-1)
        meter.update(loss.item(), waveforms.shape[0])
        all_targets.append(targets.cpu().numpy())
        all_predictions.append(probabilities.cpu().numpy())
        all_filenames.extend(filenames)

    targets_np = np.concatenate(all_targets, axis=0)
    predictions_np = np.concatenate(all_predictions, axis=0)
    return meter.average, targets_np, predictions_np, all_filenames


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    data_root = args.data_root
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime_manifest = stage_runtime_files(output_dir)
    print(f"staged runtime files: {len(runtime_manifest['files'])}")
    save_json(output_dir / "run_config.json", vars(args))

    train_csv = data_root / "train.csv"
    taxonomy_csv = data_root / "taxonomy.csv"
    audio_root = data_root / "train_audio"

    metadata = pd.read_csv(train_csv, dtype=str)
    if args.limit_samples > 0:
        metadata = metadata.head(args.limit_samples).copy()

    label_to_index, index_to_label = build_label_mapping(taxonomy_csv, train_csv)
    train_metadata, valid_metadata = make_focal_split(
        metadata,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    save_json(output_dir / "label_map.json", {str(i): label for i, label in enumerate(index_to_label)})
    save_json(
        output_dir / "split_summary.json",
        {
            "train_rows": len(train_metadata),
            "valid_rows": len(valid_metadata),
            "num_classes": len(index_to_label),
            "train_csv": str(train_csv),
        },
    )

    audio_config = AudioConfig()
    train_dataset = FocalAudioDataset(
        train_metadata,
        audio_root,
        label_to_index,
        audio_config,
        training=True,
    )
    valid_dataset = FocalAudioDataset(
        valid_metadata,
        audio_root,
        label_to_index,
        audio_config,
        training=False,
    )

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=False, **loader_kwargs)
    valid_loader = DataLoader(valid_dataset, shuffle=False, drop_last=False, **loader_kwargs)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but torch.cuda.is_available() is False")
    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    model = SEDModel(
        num_classes=len(index_to_label),
        backbone_name=args.backbone,
        audio_config=audio_config,
        pretrained=args.pretrained,
        drop_path_rate=args.drop_path_rate,
        train_pooling="mean",
        eval_pooling="attention",
    ).to(device)
    criterion = SoftTargetCrossEntropy(
        normalize_targets=not args.no_normalize_targets,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs, 1),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_auc = -float("inf")
    history: list[dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler,
            device,
            args,
        )
        valid_loss, targets, predictions, filenames = evaluate(
            model,
            valid_loader,
            criterion,
            device,
            use_amp,
        )
        valid_auc = macro_roc_auc(targets, predictions)
        scheduler.step()
        elapsed = time.time() - started
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            "valid_macro_auc": valid_auc,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": elapsed,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))

        if valid_auc > best_auc:
            best_auc = valid_auc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "label_to_index": label_to_index,
                    "index_to_label": index_to_label,
                    "args": vars(args),
                    "best_valid_macro_auc": best_auc,
                },
                output_dir / "best.pt",
            )
            np.savez_compressed(
                output_dir / "best_valid_predictions.npz",
                targets=targets,
                predictions=predictions,
                filenames=np.asarray(filenames),
            )

    save_json(output_dir / "history.json", {"history": history, "best_valid_macro_auc": best_auc})
    print(f"finished: best_valid_macro_auc={best_auc:.6f}, output_dir={output_dir}")


if __name__ == "__main__":
    main()
