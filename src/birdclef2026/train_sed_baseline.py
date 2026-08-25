from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import AudioConfig, BaselineConfig
from .data import FocalAudioDataset, build_label_mapping, make_focal_split
from .losses import SoftTargetCrossEntropy, waveform_mixup
from .logging_utils import RunLogger, environment_info, parameter_counts, write_run_reports
from .metrics import macro_roc_auc
from .model import SEDModel
from .utils import AverageMeter, save_json, seed_everything, stage_runtime_files, to_json_safe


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
    run_started_at = datetime.now(timezone.utc).isoformat()
    run_logger = RunLogger(output_dir)
    runtime_manifest = stage_runtime_files(output_dir)
    print(f"staged runtime files: {len(runtime_manifest['files'])}")
    save_json(output_dir / "run_config.json", vars(args))

    train_csv = data_root / "train.csv"
    taxonomy_csv = data_root / "taxonomy.csv"
    audio_root = data_root / "train_audio"

    metadata = pd.read_csv(train_csv, dtype=str)
    if args.limit_samples > 0:
        metadata = metadata.head(args.limit_samples).copy()

    primary_counts = metadata["primary_label"].astype(str).value_counts()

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
    parameter_summary = parameter_counts(model)
    run_logger.log(
        "run_started",
        output_dir=str(output_dir),
        args=vars(args),
        environment=environment_info(device),
        parameter_counts=parameter_summary,
    )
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
    checkpoint_args = to_json_safe(vars(args))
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

        run_logger.log(
            "epoch_end",
            **row,
            is_best=bool(valid_auc > best_auc),
        )
        if valid_auc > best_auc:
            best_auc = valid_auc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "label_to_index": label_to_index,
                    "index_to_label": index_to_label,
                    "args": checkpoint_args,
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
    best_epoch = None
    if history:
        best_epoch = int(max(history, key=lambda item: item["valid_macro_auc"])["epoch"])
    report = {
        "setup": {
            "run_started_utc": run_started_at,
            "run_finished_utc": datetime.now(timezone.utc).isoformat(),
            "command_args": vars(args),
            "environment": environment_info(device),
            "seed": args.seed,
            "device": str(device),
        },
        "data_split": {
            "data_root": str(data_root),
            "train_csv": str(train_csv),
            "taxonomy_csv": str(taxonomy_csv),
            "audio_root": str(audio_root),
            "total_rows": int(len(metadata)),
            "train_rows": int(len(train_metadata)),
            "valid_rows": int(len(valid_metadata)),
            "num_classes": int(len(index_to_label)),
            "method": "primary_label_stratified_holdout",
            "val_fraction": args.val_fraction,
            "seed": args.seed,
            "singleton_primary_classes_kept_in_train": int((primary_counts == 1).sum()),
            "class_count_min": int(primary_counts.min()),
            "class_count_median": float(primary_counts.median()),
            "class_count_max": int(primary_counts.max()),
        },
        "model": {
            "class": "SEDModel",
            "backbone": args.backbone,
            "pretrained": args.pretrained,
            "drop_path_rate": args.drop_path_rate,
            "train_pooling": "mean",
            "eval_pooling": "attention",
            "parameters": parameter_summary,
            "audio_frontend": {
                "sample_rate": audio_config.sample_rate,
                "clip_seconds": audio_config.clip_seconds,
                "n_fft": audio_config.n_fft,
                "hop_length": audio_config.hop_length,
                "n_mels": audio_config.n_mels,
                "f_min": audio_config.f_min,
                "f_max": audio_config.f_max,
            },
        },
        "loss": {
            "name": "SoftTargetCrossEntropy",
            "normalize_targets": not args.no_normalize_targets,
            "target_type": "multi-label soft target",
        },
        "augmentation": {
            "waveform_mixup_probability": args.mixup_probability,
            "waveform_mixup_lambda": args.mixup_lambda,
            "audio_normalization": "absmax",
            "train_crop": "random crop or random padding to 5 seconds",
            "valid_crop": "center crop or center padding to 5 seconds",
            "amp": use_amp,
        },
        "prior_features": {
            "status": "not_used",
            "perch_v2": False,
            "lss_injection": False,
            "uss_pseudo_labels": False,
            "specialist_models": False,
        },
        "per_fold_training": [
            {
                "fold": "single_stratified_holdout",
                "status": "completed",
                "best_epoch": best_epoch,
                "best_valid_macro_auc": best_auc,
                "history": history,
            }
        ],
        "per_fold_validation": [
            {
                "fold": "single_stratified_holdout",
                "status": "completed",
                "metric": "macro_roc_auc",
                "best_valid_macro_auc": best_auc,
                "prediction_artifact": "best_valid_predictions.npz",
            }
        ],
        "oof_summary": {
            "status": "not_generated",
            "reason": "This baseline uses one holdout split, not K-fold OOF prediction.",
        },
        "test_inference_submission": {
            "status": "not_run",
            "submission_path": None,
            "note": "Use scripts/infer_sed_baseline.py after mounting test_soundscapes in Kaggle.",
        },
    }
    run_logger.log("run_finished", status="completed", best_valid_macro_auc=best_auc)
    write_run_reports(output_dir, report)
    print(f"finished: best_valid_macro_auc={best_auc:.6f}, output_dir={output_dir}")


if __name__ == "__main__":
    main()
