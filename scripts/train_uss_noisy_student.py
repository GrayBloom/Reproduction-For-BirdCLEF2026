"""First USS Noisy Student iteration: E2b teacher pseudo-labels plus LSS."""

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
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.birdclef2026.config import AudioConfig
from src.birdclef2026.data import FocalAudioDataset, build_label_mapping, make_focal_split
from src.birdclef2026.logging_utils import RunLogger, environment_info, parameter_counts, write_run_reports
from src.birdclef2026.losses import waveform_mixup
from src.birdclef2026.lss_data import LabeledSoundscapeDataset, build_lss_metadata
from src.birdclef2026.lss_injection import CyclingLoader, inject_lss_waveforms, inject_pseudo_waveforms, normalize_label_sum
from src.birdclef2026.metrics import macro_roc_auc
from src.birdclef2026.model import SEDModel
from src.birdclef2026.uss_data import (
    PseudoLabelDataset,
    pseudo_legacy_confidence_weights,
    pseudo_max_label_sum_weights,
)
from src.birdclef2026.utils import save_json, seed_everything, stage_runtime_files, to_json_safe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a first-round USS Noisy Student from E2b")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--pseudo-label-dir", type=Path, required=True)
    parser.add_argument(
        "--pseudo-prediction-cache",
        type=Path,
        default=None,
        help="Optional shared uss_teacher_predictions.npz path for a re-filtered pseudo-label directory.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--lss-ratio", type=float, default=0.25)
    parser.add_argument("--lss-mix-lambda", type=float, default=0.5)
    parser.add_argument("--lss-label-sum", type=float, default=0.5)
    parser.add_argument("--clean-lss-per-batch", type=int, default=2)
    parser.add_argument("--pseudo-ratio", type=float, default=0.75)
    parser.add_argument("--pseudo-mix-lambda", type=float, default=0.5)
    parser.add_argument("--pseudo-label-sum", type=float, default=0.75)
    parser.add_argument("--pseudo-top-k", type=int, default=3)
    parser.add_argument("--pseudo-power", type=float, default=2.0)
    parser.add_argument(
        "--pseudo-sampler",
        choices=["max-label-sum", "legacy-confidence", "uniform"],
        default="max-label-sum",
        help="USS sampling strategy. max-label-sum matches the competition write-up's per-file label-max weighting.",
    )
    parser.add_argument("--focal-mixup-probability", type=float, default=0.5)
    parser.add_argument("--focal-mixup-lambda", type=float, default=0.5)
    parser.add_argument("--drop-path-rate", type=float, default=0.15)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--limit-samples", type=int, default=0)
    parser.add_argument("--lss-limit", type=int, default=0)
    parser.add_argument("--pseudo-limit", type=int, default=0)
    return parser.parse_args()


def autocast_context(device: torch.device, use_amp: bool):
    return torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp and device.type == "cuda" else nullcontext()


def load_trusted_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def soft_target_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-example CE. Target mass is deliberately set by each data source."""
    return -(targets * torch.log_softmax(logits, dim=-1)).sum(dim=-1)


def train_epoch(model, focal_loader, lss_cycle, pseudo_cycle, optimizer, scaler, device, args, use_amp):
    model.train()
    losses: list[float] = []
    lss_total = pseudo_total = seen_total = clean_total = 0
    for focal_x, focal_y, _ in tqdm(focal_loader, desc="USS student train", leave=False):
        focal_x, focal_y = focal_x.to(device, non_blocking=True), focal_y.to(device, non_blocking=True)
        lss_x, lss_y, _ = lss_cycle.next()
        pseudo_x, pseudo_y, _, _ = pseudo_cycle.next()
        lss_x, lss_y = lss_x.to(device, non_blocking=True), lss_y.to(device, non_blocking=True)
        pseudo_x, pseudo_y = pseudo_x.to(device, non_blocking=True), pseudo_y.to(device, non_blocking=True)

        # First reserve focal rows for pseudo-label injection; LSS then uses only
        # the remaining rows, matching the intended "not the same focal sample" rule.
        focal_y = normalize_label_sum(focal_y, target_sum=1.0)
        mixed_x, mixed_y, pseudo_count, pseudo_indices = inject_pseudo_waveforms(
            focal_x, focal_y, pseudo_x, pseudo_y,
            ratio=args.pseudo_ratio, mix_lambda=args.pseudo_mix_lambda,
        )
        mixed_x, mixed_y, lss_count = inject_lss_waveforms(
            mixed_x, mixed_y, lss_x, lss_y,
            ratio=args.lss_ratio, mix_lambda=args.lss_mix_lambda,
            lss_label_sum=args.lss_label_sum, blocked_indices=pseudo_indices,
        )
        if args.focal_mixup_probability > 0:
            mixed_x, mixed_y = waveform_mixup(
                mixed_x, mixed_y,
                probability=args.focal_mixup_probability,
                lam=args.focal_mixup_lambda,
            )

        clean_count = min(args.clean_lss_per_batch, len(lss_x) - lss_count)
        if clean_count > 0:
            clean_x = lss_x[lss_count : lss_count + clean_count]
            clean_y = normalize_label_sum(lss_y[lss_count : lss_count + clean_count], args.lss_label_sum)
            mixed_x, mixed_y = torch.cat([mixed_x, clean_x]), torch.cat([mixed_y, clean_y])

        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, use_amp):
            logits = model(mixed_x)["clip_logits"]
            loss = soft_target_loss(logits, mixed_y).mean()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.item()))
        lss_total += lss_count
        pseudo_total += pseudo_count
        seen_total += len(focal_x)
        clean_total += clean_count
    return {
        "train_loss": float(np.mean(losses)),
        "observed_lss_ratio": lss_total / max(seen_total, 1),
        "observed_pseudo_ratio": pseudo_total / max(seen_total, 1),
        "observed_clean_lss_per_batch": clean_total / max(len(losses), 1),
    }


@torch.no_grad()
def evaluate_focal(model, loader, device, use_amp):
    model.eval()
    losses, all_targets, all_predictions, filenames = [], [], [], []
    for waveforms, targets, batch_filenames in tqdm(loader, desc="focal valid", leave=False):
        waveforms = waveforms.to(device, non_blocking=True)
        target_for_loss = normalize_label_sum(targets.to(device, non_blocking=True), 1.0)
        with autocast_context(device, use_amp):
            logits = model(waveforms)["clip_logits"]
            loss = soft_target_loss(logits, target_for_loss).mean()
        losses.append(float(loss.item()))
        all_targets.append(targets.numpy())
        all_predictions.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        filenames.extend(batch_filenames)
    return float(np.mean(losses)), np.concatenate(all_targets), np.concatenate(all_predictions), filenames


def main() -> None:
    args = parse_args()
    if args.pseudo_ratio + args.lss_ratio > 1.0:
        raise ValueError("--pseudo-ratio + --lss-ratio must not exceed 1.0 because injections are disjoint")
    if args.pseudo_top_k < 1 or args.pseudo_power <= 0:
        raise ValueError("--pseudo-top-k and --pseudo-power must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
    seed_everything(args.seed)
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_runtime_files(output_dir)
    logger = RunLogger(output_dir)
    started_at = datetime.now(timezone.utc).isoformat()

    focal_metadata = pd.read_csv(args.data_root / "train.csv", dtype=str)
    if args.limit_samples > 0:
        focal_metadata = focal_metadata.head(args.limit_samples).copy()
    label_to_index, index_to_label = build_label_mapping(args.data_root / "taxonomy.csv", args.data_root / "train.csv")
    focal_train, focal_valid = make_focal_split(focal_metadata, args.val_fraction, args.seed)
    lss_metadata = build_lss_metadata(args.data_root / "train_soundscapes_labels.csv")
    if args.lss_limit > 0:
        lss_metadata = lss_metadata.head(args.lss_limit).copy()
    pseudo_csv = args.pseudo_label_dir / "pseudo_labels.csv"
    pseudo_cache = args.pseudo_prediction_cache or args.pseudo_label_dir / "uss_teacher_predictions.npz"
    if not pseudo_csv.is_file():
        raise FileNotFoundError(f"Missing accepted pseudo-label table: {pseudo_csv}")
    if not pseudo_cache.is_file():
        raise FileNotFoundError(
            f"Missing probability cache: {pseudo_cache}. Pass --pseudo-prediction-cache when using a re-filtered directory."
        )
    pseudo_metadata = pd.read_csv(pseudo_csv, dtype={"filename": str})
    if args.pseudo_limit > 0:
        pseudo_metadata = pseudo_metadata.head(args.pseudo_limit).copy()
        pseudo_csv = output_dir / "pseudo_labels_subset.csv"
        pseudo_metadata.to_csv(pseudo_csv, index=False)

    audio_config = AudioConfig()
    focal_train_dataset = FocalAudioDataset(focal_train, args.data_root / "train_audio", label_to_index, audio_config, training=True)
    focal_valid_dataset = FocalAudioDataset(focal_valid, args.data_root / "train_audio", label_to_index, audio_config, training=False)
    lss_dataset = LabeledSoundscapeDataset(lss_metadata, args.data_root / "train_soundscapes", label_to_index, audio_config)
    pseudo_dataset = PseudoLabelDataset(
        pseudo_csv, pseudo_cache, args.data_root / "train_soundscapes", audio_config,
        pseudo_top_k=args.pseudo_top_k, pseudo_power=args.pseudo_power, label_sum=args.pseudo_label_sum,
    )
    loader_args = {"num_workers": args.num_workers, "pin_memory": device.type == "cuda", "persistent_workers": args.num_workers > 0}
    focal_loader = DataLoader(focal_train_dataset, batch_size=args.batch_size, shuffle=True, **loader_args)
    valid_loader = DataLoader(focal_valid_dataset, batch_size=args.batch_size, shuffle=False, **loader_args)
    lss_batch = max(1, math.ceil(args.batch_size * args.lss_ratio) + args.clean_lss_per_batch)
    lss_loader = DataLoader(lss_dataset, batch_size=lss_batch, shuffle=True, drop_last=True, **loader_args)
    pseudo_batch = max(1, math.ceil(args.batch_size * args.pseudo_ratio))
    pseudo_sampler = None
    pseudo_sampling_summary: dict[str, object] = {"method": "uniform"}
    if args.pseudo_sampler == "max-label-sum":
        pseudo_weights, pseudo_sampling_summary = pseudo_max_label_sum_weights(pseudo_dataset)
        pseudo_sampler = WeightedRandomSampler(pseudo_weights, len(pseudo_dataset), replacement=True)
    elif args.pseudo_sampler == "legacy-confidence":
        pseudo_weights = pseudo_legacy_confidence_weights(pseudo_dataset.metadata)
        pseudo_sampler = WeightedRandomSampler(pseudo_weights, len(pseudo_dataset), replacement=True)
        pseudo_sampling_summary = {
            "method": "legacy_file_confidence_sum",
            "accepted_windows": int(len(pseudo_dataset)),
            "source_soundscapes": int(pseudo_dataset.metadata["filename"].nunique()),
            "row_weight_min": float(pseudo_weights.min().item()),
            "row_weight_median": float(pseudo_weights.median().item()),
            "row_weight_max": float(pseudo_weights.max().item()),
        }
    pseudo_loader = DataLoader(pseudo_dataset, batch_size=pseudo_batch, shuffle=pseudo_sampler is None, sampler=pseudo_sampler, drop_last=True, **loader_args)

    checkpoint = load_trusted_checkpoint(args.teacher_checkpoint)
    checkpoint_args = checkpoint.get("args", {})
    backbone = args.backbone or checkpoint_args.get("resolved_backbone") or checkpoint_args.get("backbone")
    if not backbone:
        raise ValueError("Could not infer backbone; pass --backbone")
    model = SEDModel(len(index_to_label), backbone, audio_config, pretrained=False, drop_path_rate=args.drop_path_rate, train_pooling="mean", eval_pooling="attention")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    config = to_json_safe(vars(args))
    config.update({"resolved_backbone": backbone, "pseudo_samples": len(pseudo_dataset), "lss_segments": len(lss_dataset)})
    save_json(output_dir / "uss_noisy_student_config.json", config)
    save_json(output_dir / "pseudo_sampling_summary.json", pseudo_sampling_summary)
    save_json(output_dir / "label_map.json", {str(i): label for i, label in enumerate(index_to_label)})
    logger.log("run_started", args=config, environment=environment_info(device), parameters=parameter_counts(model))
    best_auc, history = -float("inf"), []
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        row = train_epoch(model, focal_loader, CyclingLoader(lss_loader), CyclingLoader(pseudo_loader), optimizer, scaler, device, args, use_amp)
        valid_loss, targets, predictions, filenames = evaluate_focal(model, valid_loader, device, use_amp)
        valid_auc = macro_roc_auc(targets, predictions)
        scheduler.step()
        row.update({"epoch": float(epoch), "valid_loss": valid_loss, "valid_macro_auc": valid_auc, "learning_rate": optimizer.param_groups[0]["lr"], "seconds": time.time() - started})
        is_best = bool(np.isfinite(valid_auc) and valid_auc > best_auc)
        if is_best:
            best_auc = valid_auc
            torch.save({"model_state": model.state_dict(), "label_to_index": label_to_index, "index_to_label": index_to_label, "args": config, "teacher_checkpoint": str(args.teacher_checkpoint), "best_valid_macro_auc": best_auc}, output_dir / "best.pt")
            np.savez_compressed(output_dir / "best_valid_predictions.npz", targets=targets, predictions=predictions, filenames=np.asarray(filenames))
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        logger.log("epoch_end", **row, is_best=is_best)

    best_epoch = int(max(history, key=lambda item: item["valid_macro_auc"])["epoch"]) if history else None
    save_json(output_dir / "history.json", {"history": history, "best_valid_macro_auc": best_auc})
    report = {
        "setup": {"run_started_utc": started_at, "run_finished_utc": datetime.now(timezone.utc).isoformat(), "command_args": config, "environment": environment_info(device)},
        "data_split": {"focal_method": "primary_label_stratified_holdout", "focal_train_rows": len(focal_train), "focal_valid_rows": len(focal_valid), "lss_segments": len(lss_dataset), "accepted_uss_pseudo_windows": len(pseudo_dataset), "pseudo_sampling": pseudo_sampling_summary, "num_classes": len(index_to_label)},
        "model": {"class": "SEDModel", "backbone": backbone, "initialization": "E2b teacher checkpoint", "parameters": parameter_counts(model)},
        "loss": {"name": "weighted soft target cross entropy", "lss_label_sum_cap": args.lss_label_sum, "pseudo_label_sum_cap": args.pseudo_label_sum, "pseudo_power": args.pseudo_power},
        "augmentation": {"lss_ratio": args.lss_ratio, "clean_lss_per_batch": args.clean_lss_per_batch, "pseudo_ratio": args.pseudo_ratio, "pseudo_mix_lambda": args.pseudo_mix_lambda, "focal_mixup_probability": args.focal_mixup_probability, "drop_path_rate": args.drop_path_rate},
        "prior_features": {"perch_distillation": True, "lss_injection": True, "uss_pseudo_labels": True, "teacher": str(args.teacher_checkpoint)},
        "per_fold_training": [{"fold": "single_stratified_holdout", "best_epoch": best_epoch, "best_valid_macro_auc": best_auc, "history": history}],
        "per_fold_validation": [{"fold": "single_stratified_holdout", "metric": "macro_roc_auc", "best_valid_macro_auc": best_auc, "prediction_artifact": "best_valid_predictions.npz"}],
        "oof_summary": {"status": "not_generated"},
        "test_inference_submission": {"status": "not_run", "note": "Generate a single-model submission after USS training."},
    }
    logger.log("run_finished", status="completed", best_valid_macro_auc=best_auc)
    write_run_reports(output_dir, report)
    print(f"finished: best_valid_macro_auc={best_auc}; output={output_dir}")


if __name__ == "__main__":
    main()
