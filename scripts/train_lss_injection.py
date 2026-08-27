"""E2a: LSS waveform injection on top of Perch-fine-tuned SED weights."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import sys
import time
from datetime import datetime, timezone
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
from src.birdclef2026.data import FocalAudioDataset, build_label_mapping, make_focal_split
from src.birdclef2026.logging_utils import RunLogger, environment_info, parameter_counts, write_run_reports
from src.birdclef2026.losses import SoftTargetCrossEntropy, waveform_mixup
from src.birdclef2026.lss_data import LabeledSoundscapeDataset, build_lss_metadata
from src.birdclef2026.lss_injection import CyclingLoader, inject_lss_waveforms, normalize_label_sum
from src.birdclef2026.metrics import macro_roc_auc
from src.birdclef2026.model import SEDModel
from src.birdclef2026.utils import save_json, seed_everything, stage_runtime_files, to_json_safe


def autocast_context(device: torch.device, use_amp: bool):
    if use_amp and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="E2a LSS injection after Perch fine-tuning")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--finetune-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--lss-ratio", type=float, default=0.25)
    parser.add_argument("--lss-mix-lambda", type=float, default=0.5)
    parser.add_argument("--lss-label-sum", type=float, default=0.5)
    parser.add_argument("--clean-lss-per-batch", type=int, default=0)
    parser.add_argument("--focal-mixup-probability", type=float, default=0.5)
    parser.add_argument("--focal-mixup-lambda", type=float, default=0.5)
    parser.add_argument("--drop-path-rate", type=float, default=0.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--limit-samples", type=int, default=0)
    parser.add_argument("--lss-limit", type=int, default=0)
    return parser.parse_args()


def load_trusted_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def train_epoch(model, focal_loader, lss_cycle, optimizer, criterion, scaler, device, args, use_amp):
    model.train()
    losses: list[float] = []
    injected_total = 0
    seen_total = 0
    clean_total = 0
    batches = 0
    for focal_x, focal_y, _ in tqdm(focal_loader, desc="LSS train", leave=False):
        focal_x = focal_x.to(device, non_blocking=True)
        focal_y = focal_y.to(device, non_blocking=True)
        lss_x, lss_y, _ = lss_cycle.next()
        lss_x = lss_x.to(device, non_blocking=True)
        lss_y = lss_y.to(device, non_blocking=True)

        mixed_x, mixed_y, injected = inject_lss_waveforms(
            focal_x,
            focal_y,
            lss_x,
            lss_y,
            ratio=args.lss_ratio,
            mix_lambda=args.lss_mix_lambda,
            lss_label_sum=args.lss_label_sum,
        )
        if args.focal_mixup_probability > 0:
            mixed_x, mixed_y = waveform_mixup(
                mixed_x,
                mixed_y,
                probability=args.focal_mixup_probability,
                lam=args.focal_mixup_lambda,
            )

        clean_count = min(args.clean_lss_per_batch, len(lss_x) - injected)
        if clean_count > 0:
            clean_x = lss_x[injected : injected + clean_count]
            clean_y = normalize_label_sum(
                lss_y[injected : injected + clean_count],
                target_sum=args.lss_label_sum,
            )
            mixed_x = torch.cat([mixed_x, clean_x], dim=0)
            mixed_y = torch.cat([mixed_y, clean_y], dim=0)

        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, use_amp):
            logits = model(mixed_x)["clip_logits"]
            loss = criterion(logits, mixed_y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()

        losses.append(float(loss.item()))
        injected_total += injected
        seen_total += focal_x.shape[0]
        clean_total += clean_count
        batches += 1
    return (
        float(np.mean(losses)),
        injected_total / max(seen_total, 1),
        clean_total / max(batches, 1),
    )


@torch.no_grad()
def evaluate_focal(model, loader, criterion, device, use_amp):
    model.eval()
    losses: list[float] = []
    all_targets: list[np.ndarray] = []
    all_predictions: list[np.ndarray] = []
    filenames: list[str] = []
    for waveforms, targets, batch_filenames in tqdm(loader, desc="focal valid", leave=False):
        waveforms = waveforms.to(device, non_blocking=True)
        raw_targets = targets.to(device, non_blocking=True)
        targets_for_loss = normalize_label_sum(raw_targets, target_sum=1.0)
        with autocast_context(device, use_amp):
            logits = model(waveforms)["clip_logits"]
            loss = criterion(logits, targets_for_loss)
        losses.append(float(loss.item()))
        all_targets.append(raw_targets.cpu().numpy())
        all_predictions.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        filenames.extend(batch_filenames)
    return (
        float(np.mean(losses)),
        np.concatenate(all_targets, axis=0),
        np.concatenate(all_predictions, axis=0),
        filenames,
    )


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.lss_ratio <= 1.0:
        raise ValueError("--lss-ratio must be in [0, 1]")
    if args.clean_lss_per_batch < 0:
        raise ValueError("--clean-lss-per-batch must be non-negative")
    seed_everything(args.seed)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    run_logger = RunLogger(output_dir)
    stage_runtime_files(output_dir)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    use_amp = device.type == "cuda" and not args.no_amp

    data_root = args.data_root
    train_csv = data_root / "train.csv"
    taxonomy_csv = data_root / "taxonomy.csv"
    soundscape_labels_csv = data_root / "train_soundscapes_labels.csv"
    focal_metadata = pd.read_csv(train_csv, dtype=str)
    if args.limit_samples > 0:
        focal_metadata = focal_metadata.head(args.limit_samples).copy()
    primary_counts = focal_metadata["primary_label"].astype(str).value_counts()
    label_to_index, index_to_label = build_label_mapping(taxonomy_csv, train_csv)
    focal_train, focal_valid = make_focal_split(focal_metadata, args.val_fraction, args.seed)
    lss_metadata = build_lss_metadata(soundscape_labels_csv)
    if args.lss_limit > 0:
        lss_metadata = lss_metadata.head(args.lss_limit).copy()

    audio_config = AudioConfig()
    focal_train_dataset = FocalAudioDataset(focal_train, data_root / "train_audio", label_to_index, audio_config, training=True)
    focal_valid_dataset = FocalAudioDataset(focal_valid, data_root / "train_audio", label_to_index, audio_config, training=False)
    lss_dataset = LabeledSoundscapeDataset(lss_metadata, data_root / "train_soundscapes", label_to_index, audio_config)
    lss_batch_size = max(
        1,
        math.ceil(args.batch_size * args.lss_ratio) + args.clean_lss_per_batch,
    )
    loader_args = {
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    focal_train_loader = DataLoader(focal_train_dataset, batch_size=args.batch_size, shuffle=True, **loader_args)
    focal_valid_loader = DataLoader(focal_valid_dataset, batch_size=args.batch_size, shuffle=False, **loader_args)
    lss_loader = DataLoader(lss_dataset, batch_size=lss_batch_size, shuffle=True, drop_last=True, **loader_args)
    lss_cycle = CyclingLoader(lss_loader)

    init_checkpoint = load_trusted_checkpoint(args.finetune_checkpoint)
    checkpoint_args = init_checkpoint.get("args", {})
    backbone = args.backbone or checkpoint_args.get("resolved_backbone") or checkpoint_args.get("backbone")
    if not backbone:
        raise ValueError("Could not infer backbone from checkpoint; pass --backbone explicitly")
    model = SEDModel(
        num_classes=len(index_to_label),
        backbone_name=backbone,
        audio_config=audio_config,
        pretrained=False,
        drop_path_rate=args.drop_path_rate,
        train_pooling="mean",
        eval_pooling="attention",
    )
    model.load_state_dict(init_checkpoint["model_state"], strict=True)
    model = model.to(device)
    params = parameter_counts(model)

    # Targets are normalized explicitly in the injector, so the 0.5 LSS cap
    # remains meaningful instead of being normalized away inside the loss.
    criterion = SoftTargetCrossEntropy(normalize_targets=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    config = to_json_safe(vars(args))
    config.update({"resolved_backbone": backbone, "lss_segments": len(lss_metadata)})
    save_json(output_dir / "lss_injection_config.json", config)
    save_json(output_dir / "label_map.json", {str(i): label for i, label in enumerate(index_to_label)})
    run_logger.log(
        "run_started",
        args=config,
        environment=environment_info(device),
        parameters=params,
    )

    best_auc = -float("inf")
    best_valid_loss = float("inf")
    checkpoint_saved = False
    checkpoint_selection_metric = "valid_macro_auc"
    history: list[dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.time()
        train_loss, observed_lss_ratio, observed_clean_lss = train_epoch(
            model, focal_train_loader, lss_cycle, optimizer, criterion, scaler, device, args, use_amp
        )
        valid_loss, targets, predictions, filenames = evaluate_focal(
            model, focal_valid_loader, criterion, device, use_amp
        )
        valid_auc = macro_roc_auc(targets, predictions)
        scheduler.step()
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            "valid_macro_auc": valid_auc,
            "observed_lss_ratio": observed_lss_ratio,
            "observed_clean_lss_per_batch": observed_clean_lss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - epoch_started,
        }
        finite_auc = bool(np.isfinite(valid_auc))
        is_best = (
            finite_auc and valid_auc > best_auc
        ) or (
            not finite_auc and not checkpoint_saved and valid_loss < best_valid_loss
        )
        if finite_auc and is_best:
            best_auc = valid_auc
            checkpoint_selection_metric = "valid_macro_auc"
        if is_best:
            best_valid_loss = valid_loss
            checkpoint_saved = True
            if not finite_auc:
                checkpoint_selection_metric = "valid_loss_fallback"

        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        run_logger.log("epoch_end", **row, is_best=is_best)
        if is_best:
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "label_to_index": label_to_index,
                    "index_to_label": index_to_label,
                    "args": config,
                    "init_finetune_checkpoint": str(args.finetune_checkpoint),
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

    finite_history = [row for row in history if np.isfinite(row["valid_macro_auc"])]
    if finite_history:
        best_epoch = int(max(finite_history, key=lambda item: item["valid_macro_auc"])["epoch"])
    elif history:
        best_epoch = int(min(history, key=lambda item: item["valid_loss"])["epoch"])
    else:
        best_epoch = None
    reported_auc = best_auc if np.isfinite(best_auc) else None
    save_json(output_dir / "history.json", {"history": history, "best_valid_macro_auc": reported_auc})
    report = {
        "setup": {
            "run_started_utc": started_at,
            "run_finished_utc": datetime.now(timezone.utc).isoformat(),
            "command_args": config,
            "environment": environment_info(device),
        },
        "data_split": {
            "focal_method": "primary_label_stratified_holdout",
            "focal_total_rows": int(len(focal_metadata)),
            "focal_train_rows": int(len(focal_train)),
            "focal_valid_rows": int(len(focal_valid)),
            "lss_train_segments": int(len(lss_metadata)),
            "lss_validation": "not_implemented_in_E2a",
            "num_classes": int(len(index_to_label)),
            "singleton_primary_classes_kept_in_train": int((primary_counts == 1).sum()),
        },
        "model": {
            "class": "SEDModel",
            "backbone": backbone,
            "initialization": "Perch-distilled then focal-fine-tuned checkpoint",
            "parameters": params,
        },
        "loss": {
            "name": "SoftTargetCrossEntropy",
            "normalize_targets_inside_loss": False,
            "focal_label_sum": 1.0,
            "lss_label_sum_cap": args.lss_label_sum,
        },
        "augmentation": {
            "lss_waveform_injection_ratio": args.lss_ratio,
            "lss_mix_lambda": args.lss_mix_lambda,
            "focal_mixup_probability": args.focal_mixup_probability,
            "focal_mixup_lambda": args.focal_mixup_lambda,
            "clean_lss_per_batch": args.clean_lss_per_batch,
        },
        "prior_features": {
            "status": "E2a",
            "perch_distillation": True,
            "lss_injection": True,
            "uss_pseudo_labels": False,
            "specialist_models": False,
        },
        "per_fold_training": [{
            "fold": "single_stratified_holdout",
            "best_epoch": best_epoch,
            "best_valid_macro_auc": reported_auc,
            "checkpoint_selection_metric": checkpoint_selection_metric,
            "history": history,
        }],
        "per_fold_validation": [{
            "fold": "single_stratified_holdout",
            "metric": "macro_roc_auc",
            "best_valid_macro_auc": reported_auc,
            "prediction_artifact": "best_valid_predictions.npz",
        }],
        "oof_summary": {"status": "not_generated"},
        "test_inference_submission": {
            "status": "not_run",
            "note": "Generate a single-model submission after E2a training completes.",
        },
    }
    run_logger.log("run_finished", status="completed", best_valid_macro_auc=reported_auc)
    write_run_reports(output_dir, report)
    print(f"finished: best_valid_macro_auc={reported_auc}; output={output_dir}")


if __name__ == "__main__":
    main()
