"""Train a BirdCLEF classifier head on frozen Perch v2 embeddings."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.birdclef2026.data import build_label_mapping, make_focal_split
from src.birdclef2026.logging_utils import RunLogger, environment_info, parameter_counts, write_run_reports
from src.birdclef2026.losses import SoftTargetCrossEntropy
from src.birdclef2026.lss_data import build_lss_metadata
from src.birdclef2026.metrics import macro_roc_auc
from src.birdclef2026.perch_classifier import (
    FocalEmbeddingDataset,
    LSSEmbeddingDataset,
    PerchEmbeddingClassifier,
    USSPseudoEmbeddingDataset,
)
from src.birdclef2026.utils import save_json, seed_everything, stage_runtime_files, to_json_safe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a BirdCLEF head on frozen Perch v2 embeddings")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--focal-embedding-cache", type=Path, required=True)
    parser.add_argument("--lss-embedding-cache", type=Path, required=True)
    parser.add_argument("--pseudo-label-dir", type=Path, default=None)
    parser.add_argument("--pseudo-embedding-cache", type=Path, default=None)
    parser.add_argument("--pseudo-sampling-fraction", type=float, default=0.0)
    parser.add_argument("--pseudo-top-k", type=int, default=3)
    parser.add_argument("--pseudo-power", type=float, default=2.0)
    parser.add_argument("--pseudo-label-sum", type=float, default=0.75)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--head-type", choices=["linear", "mlp"], default="mlp")
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lss-sampling-weight", type=float, default=8.0)
    parser.add_argument("--embedding-mixup-probability", type=float, default=0.2)
    parser.add_argument("--embedding-mixup-lambda", type=float, default=0.5)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--limit-samples", type=int, default=0)
    return parser.parse_args()


def mix_embeddings(
    embeddings: torch.Tensor,
    targets: torch.Tensor,
    probability: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if probability <= 0 or torch.rand((), device=embeddings.device).item() >= probability:
        return embeddings, targets
    permutation = torch.randperm(len(embeddings), device=embeddings.device)
    return (
        lam * embeddings + (1.0 - lam) * embeddings[permutation],
        lam * targets + (1.0 - lam) * targets[permutation],
    )


def train_epoch(model, loader, optimizer, criterion, scaler, device, args, use_amp):
    model.train()
    losses: list[float] = []
    source_counts = {"focal": 0, "lss": 0}
    for embeddings, targets, sources in tqdm(loader, desc="Perch head train", leave=False):
        embeddings, targets = embeddings.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        embeddings, targets = mix_embeddings(
            embeddings, targets, args.embedding_mixup_probability, args.embedding_mixup_lambda
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(embeddings)
            loss = criterion(logits, targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.item()))
        for source in sources:
            source_counts[str(source)] = source_counts.get(str(source), 0) + 1
    return float(np.mean(losses)), source_counts


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp):
    model.eval()
    losses, targets_all, predictions_all = [], [], []
    for embeddings, targets, _ in tqdm(loader, desc="Perch head valid", leave=False):
        embeddings, targets_device = embeddings.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(embeddings)
            loss = criterion(logits, targets_device)
        losses.append(float(loss.item()))
        targets_all.append(targets.numpy())
        predictions_all.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return float(np.mean(losses)), np.concatenate(targets_all), np.concatenate(predictions_all)


def main() -> None:
    args = parse_args()
    if args.lss_sampling_weight <= 0:
        raise ValueError("--lss-sampling-weight must be positive")
    if not 0.0 <= args.pseudo_sampling_fraction < 1.0:
        raise ValueError("--pseudo-sampling-fraction must be in [0, 1)")
    if (args.pseudo_label_dir is None) != (args.pseudo_embedding_cache is None):
        raise ValueError("Pass both --pseudo-label-dir and --pseudo-embedding-cache, or neither")
    if args.pseudo_sampling_fraction > 0 and args.pseudo_label_dir is None:
        raise ValueError("Pseudo sampling requires --pseudo-label-dir and --pseudo-embedding-cache")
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
    focal_train_dataset = FocalEmbeddingDataset(focal_train, args.focal_embedding_cache, label_to_index)
    focal_valid_dataset = FocalEmbeddingDataset(focal_valid, args.focal_embedding_cache, label_to_index)
    lss_dataset = LSSEmbeddingDataset(lss_metadata, args.lss_embedding_cache, label_to_index)
    train_datasets = [focal_train_dataset, lss_dataset]
    source_weights = [
        torch.ones(len(focal_train_dataset), dtype=torch.double),
        torch.full((len(lss_dataset),), args.lss_sampling_weight, dtype=torch.double),
    ]
    pseudo_dataset = None
    pseudo_per_item_weight = 0.0
    if args.pseudo_label_dir is not None:
        pseudo_dataset = USSPseudoEmbeddingDataset(
            args.pseudo_label_dir,
            args.pseudo_embedding_cache,
            pseudo_top_k=args.pseudo_top_k,
            pseudo_power=args.pseudo_power,
            label_sum=args.pseudo_label_sum,
        )
        if args.pseudo_sampling_fraction > 0:
            base_mass = len(focal_train_dataset) + len(lss_dataset) * args.lss_sampling_weight
            pseudo_per_item_weight = (
                args.pseudo_sampling_fraction * base_mass
                / ((1.0 - args.pseudo_sampling_fraction) * len(pseudo_dataset))
            )
            train_datasets.append(pseudo_dataset)
            source_weights.append(
                torch.full((len(pseudo_dataset),), pseudo_per_item_weight, dtype=torch.double)
            )
    train_dataset = ConcatDataset(train_datasets)
    sample_weights = torch.cat(source_weights)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_dataset), replacement=True)
    loader_args = {"num_workers": args.num_workers, "pin_memory": device.type == "cuda", "persistent_workers": args.num_workers > 0}
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, **loader_args)
    valid_loader = DataLoader(focal_valid_dataset, batch_size=args.batch_size, shuffle=False, **loader_args)

    embedding_dim = int(focal_train_dataset.embeddings.shape[1])
    model = PerchEmbeddingClassifier(
        embedding_dim=embedding_dim,
        num_classes=len(index_to_label),
        head_type=args.head_type,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    if args.init_checkpoint is not None:
        try:
            init_checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        except TypeError:
            init_checkpoint = torch.load(args.init_checkpoint, map_location="cpu")
        init_config = init_checkpoint.get("head_config", {})
        if init_config and int(init_config.get("embedding_dim", embedding_dim)) != embedding_dim:
            raise ValueError("Init checkpoint embedding dimension does not match current cache")
        model.load_state_dict(init_checkpoint["model_state"], strict=True)
    criterion = SoftTargetCrossEntropy(normalize_targets=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    config = to_json_safe(vars(args))
    config.update({"embedding_dim": embedding_dim, "num_classes": len(index_to_label), "focal_train_rows": len(focal_train_dataset), "lss_rows": len(lss_dataset), "pseudo_rows": len(pseudo_dataset) if pseudo_dataset is not None else 0, "pseudo_per_item_sampling_weight": pseudo_per_item_weight})
    save_json(output_dir / "perch_classifier_config.json", config)
    save_json(output_dir / "label_map.json", {str(i): label for i, label in enumerate(index_to_label)})
    logger.log("run_started", args=config, environment=environment_info(device), parameters=parameter_counts(model))

    best_auc = -float("inf")
    history: list[dict[str, object]] = []
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.time()
        train_loss, source_counts = train_epoch(model, train_loader, optimizer, criterion, scaler, device, args, use_amp)
        valid_loss, targets, predictions = evaluate(model, valid_loader, criterion, device, use_amp)
        valid_auc = macro_roc_auc(targets, predictions)
        scheduler.step()
        row = {"epoch": float(epoch), "train_loss": train_loss, "valid_loss": valid_loss, "valid_macro_auc": valid_auc, "learning_rate": optimizer.param_groups[0]["lr"], "seconds": time.time() - epoch_started, "sampled_focal": source_counts.get("focal", 0), "sampled_lss": source_counts.get("lss", 0), "sampled_pseudo": source_counts.get("pseudo", 0)}
        is_best = bool(np.isfinite(valid_auc) and valid_auc > best_auc)
        if is_best:
            best_auc = valid_auc
            torch.save({"model_state": model.state_dict(), "label_to_index": label_to_index, "index_to_label": index_to_label, "args": config, "head_config": {"embedding_dim": embedding_dim, "num_classes": len(index_to_label), "head_type": args.head_type, "hidden_dim": args.hidden_dim, "dropout": args.dropout}, "best_valid_macro_auc": best_auc}, output_dir / "best.pt")
            np.savez_compressed(output_dir / "best_valid_predictions.npz", targets=targets, predictions=predictions)
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        logger.log("epoch_end", **row, is_best=is_best)

    best_epoch = int(max(history, key=lambda item: item["valid_macro_auc"])["epoch"]) if history else None
    save_json(output_dir / "history.json", {"history": history, "best_valid_macro_auc": best_auc})
    report = {
        "setup": {"run_started_utc": started_at, "run_finished_utc": datetime.now(timezone.utc).isoformat(), "command_args": config, "environment": environment_info(device)},
        "data_split": {"focal_method": "primary_label_stratified_holdout", "focal_train_rows": len(focal_train_dataset), "focal_valid_rows": len(focal_valid_dataset), "lss_train_segments": len(lss_dataset), "lss_sampling_weight": args.lss_sampling_weight, "uss_pseudo_rows": len(pseudo_dataset) if pseudo_dataset is not None else 0, "pseudo_sampling_fraction": args.pseudo_sampling_fraction, "pseudo_per_item_sampling_weight": pseudo_per_item_weight, "num_classes": len(index_to_label)},
        "model": {"class": "PerchEmbeddingClassifier", "perch_backbone": "frozen ONNX embedding cache", "head_type": args.head_type, "initialization": str(args.init_checkpoint) if args.init_checkpoint else "random head", "parameters": parameter_counts(model)},
        "loss": {"name": "SoftTargetCrossEntropy", "normalize_targets_inside_loss": True, "pseudo_top_k": args.pseudo_top_k, "pseudo_power": args.pseudo_power, "pseudo_label_sum": args.pseudo_label_sum},
        "augmentation": {"embedding_mixup_probability": args.embedding_mixup_probability, "embedding_mixup_lambda": args.embedding_mixup_lambda},
        "prior_features": {"perch_embedding_teacher": True, "perch_backbone_trainable": False, "lss": True, "uss_pseudo_labels": pseudo_dataset is not None},
        "per_fold_training": [{"fold": "single_stratified_holdout", "best_epoch": best_epoch, "best_valid_macro_auc": best_auc, "history": history}],
        "per_fold_validation": [{"fold": "single_stratified_holdout", "metric": "macro_roc_auc", "best_valid_macro_auc": best_auc, "prediction_artifact": "best_valid_predictions.npz"}],
        "oof_summary": {"status": "not_generated"},
        "test_inference_submission": {"status": "not_run", "note": "Use as an independent USS pseudo-label teacher before final Perch inference work."},
    }
    logger.log("run_finished", status="completed", best_valid_macro_auc=best_auc)
    write_run_reports(output_dir, report)
    print(f"finished: best_valid_macro_auc={best_auc}; output={output_dir}")


if __name__ == "__main__":
    main()
