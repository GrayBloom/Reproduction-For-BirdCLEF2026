"""Supervised BirdCLEF fine-tuning after Perch embedding distillation.

The Perch projection head and untrained SED heads are not reused. This script
loads only the distilled Student frontend/backbone/feature norm, creates fresh
234-class SED heads, then fine-tunes on focal BirdCLEF audio.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.birdclef2026.config import AudioConfig
from src.birdclef2026.data import FocalAudioDataset, build_label_mapping, make_focal_split
from src.birdclef2026.distill_model import load_distilled_student_into_sed
from src.birdclef2026.logging_utils import RunLogger, environment_info, parameter_counts, write_run_reports
from src.birdclef2026.losses import SoftTargetCrossEntropy
from src.birdclef2026.metrics import macro_roc_auc
from src.birdclef2026.model import SEDModel
from src.birdclef2026.train_sed_baseline import evaluate, train_one_epoch
from src.birdclef2026.utils import save_json, seed_everything, stage_runtime_files, to_json_safe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a Perch-distilled SED Student")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--distill-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--mixup-probability", type=float, default=0.5)
    parser.add_argument("--mixup-lambda", type=float, default=0.5)
    parser.add_argument("--drop-path-rate", type=float, default=0.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-normalize-targets", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--limit-samples", type=int, default=0)
    return parser.parse_args()


def checkpoint_backbone(checkpoint_path: Path) -> str:
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    return checkpoint.get("args", {}).get(
        "backbone",
        "tf_efficientnetv2_s.in21k_ft_in1k",
    )


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    run_started_at = datetime.now(timezone.utc).isoformat()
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
    audio_root = data_root / "train_audio"
    metadata = pd.read_csv(train_csv, dtype=str)
    if args.limit_samples > 0:
        metadata = metadata.head(args.limit_samples).copy()
    primary_counts = metadata["primary_label"].astype(str).value_counts()

    label_to_index, index_to_label = build_label_mapping(taxonomy_csv, train_csv)
    train_meta, valid_meta = make_focal_split(metadata, args.val_fraction, args.seed)
    audio_config = AudioConfig()
    train_dataset = FocalAudioDataset(train_meta, audio_root, label_to_index, audio_config, training=True)
    valid_dataset = FocalAudioDataset(valid_meta, audio_root, label_to_index, audio_config, training=False)
    loader_args = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_args)
    valid_loader = DataLoader(valid_dataset, shuffle=False, **loader_args)

    backbone = args.backbone or checkpoint_backbone(args.distill_checkpoint)
    model = SEDModel(
        num_classes=len(index_to_label),
        backbone_name=backbone,
        audio_config=audio_config,
        pretrained=False,
        drop_path_rate=args.drop_path_rate,
        train_pooling="mean",
        eval_pooling="attention",
    )
    transfer_info = load_distilled_student_into_sed(model, str(args.distill_checkpoint))
    model = model.to(device)
    params = parameter_counts(model)

    criterion = SoftTargetCrossEntropy(normalize_targets=not args.no_normalize_targets)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    config_payload = to_json_safe(vars(args))
    config_payload["resolved_backbone"] = backbone
    save_json(output_dir / "finetune_config.json", config_payload)
    save_json(output_dir / "distill_transfer.json", transfer_info)
    save_json(output_dir / "label_map.json", {str(index): label for index, label in enumerate(index_to_label)})

    run_logger.log(
        "run_started",
        args=config_payload,
        environment=environment_info(device),
        parameters=params,
        transfer=transfer_info,
    )

    best_auc = -float("inf")
    history: list[dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device, args)
        valid_loss, targets, predictions, filenames = evaluate(model, valid_loader, criterion, device, use_amp)
        valid_auc = macro_roc_auc(targets, predictions)
        scheduler.step()
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            "valid_macro_auc": valid_auc,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - started,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        run_logger.log("epoch_end", **row, is_best=bool(valid_auc > best_auc))

        if valid_auc > best_auc:
            best_auc = valid_auc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "label_to_index": label_to_index,
                    "index_to_label": index_to_label,
                    "args": config_payload,
                    "init_distill_checkpoint": str(args.distill_checkpoint),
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

    best_epoch = int(max(history, key=lambda item: item["valid_macro_auc"])["epoch"]) if history else None
    save_json(output_dir / "history.json", {"history": history, "best_valid_macro_auc": best_auc})
    report = {
        "setup": {
            "run_started_utc": run_started_at,
            "run_finished_utc": datetime.now(timezone.utc).isoformat(),
            "command_args": config_payload,
            "environment": environment_info(device),
        },
        "data_split": {
            "method": "primary_label_stratified_holdout",
            "total_rows": int(len(metadata)),
            "train_rows": int(len(train_meta)),
            "valid_rows": int(len(valid_meta)),
            "num_classes": int(len(index_to_label)),
            "singleton_primary_classes_kept_in_train": int((primary_counts == 1).sum()),
            "val_fraction": args.val_fraction,
            "seed": args.seed,
        },
        "model": {
            "class": "SEDModel",
            "backbone": backbone,
            "initialization": "Perch-distilled Student backbone + fresh 234-class SED heads",
            "parameters": params,
            "distill_transfer": transfer_info,
        },
        "loss": {
            "name": "SoftTargetCrossEntropy",
            "normalize_targets": not args.no_normalize_targets,
        },
        "augmentation": {
            "waveform_mixup_probability": args.mixup_probability,
            "waveform_mixup_lambda": args.mixup_lambda,
            "audio_normalization": "absmax",
        },
        "prior_features": {
            "status": "not_used_in_this_stage",
            "perch_distillation": True,
            "lss_injection": False,
            "uss_pseudo_labels": False,
        },
        "per_fold_training": [{
            "fold": "single_stratified_holdout",
            "best_epoch": best_epoch,
            "best_valid_macro_auc": best_auc,
            "history": history,
        }],
        "per_fold_validation": [{
            "fold": "single_stratified_holdout",
            "metric": "macro_roc_auc",
            "best_valid_macro_auc": best_auc,
            "prediction_artifact": "best_valid_predictions.npz",
        }],
        "oof_summary": {
            "status": "not_generated",
            "reason": "This stage uses one focal holdout split.",
        },
        "test_inference_submission": {
            "status": "not_run",
            "note": "Use scripts/infer_sed_baseline.py with the resulting best.pt.",
        },
    }
    run_logger.log("run_finished", status="completed", best_valid_macro_auc=best_auc)
    write_run_reports(output_dir, report)
    print(f"finished: best_valid_macro_auc={best_auc:.6f}; output={output_dir}")


if __name__ == "__main__":
    main()
