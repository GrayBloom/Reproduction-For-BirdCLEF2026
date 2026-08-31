"""Use a Perch-adapted BirdCLEF head to generate an independent USS PL cache."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.birdclef2026.config import AudioConfig
from src.birdclef2026.perch_classifier import PerchEmbeddingClassifier
from src.birdclef2026.perch_teacher import PerchONNXTeacher
from src.birdclef2026.uss_data import discover_uss_files, load_audio_file, make_non_overlapping_windows
from src.birdclef2026.utils import save_json, to_json_safe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate USS pseudo-labels from a Perch-adapted BirdCLEF head")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--perch-onnx", type=Path, required=True)
    parser.add_argument("--head-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--uss-dir", type=Path, default=None)
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument("--perch-provider", default="CPUExecutionProvider")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--min-confidence", type=float, default=0.60)
    parser.add_argument("--min-margin", type=float, default=0.08)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--max-per-class", type=int, default=1500)
    parser.add_argument("--limit-files", type=int, default=0)
    return parser.parse_args()


def load_trusted_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


@torch.inference_mode()
def classify_embeddings(model: PerchEmbeddingClassifier, embeddings: np.ndarray, device: torch.device) -> np.ndarray:
    tensor = torch.from_numpy(embeddings).to(device, non_blocking=True)
    logits = model(tensor)
    return torch.softmax(logits.float(), dim=-1).cpu().numpy()


def main() -> None:
    args = parse_args()
    if not 0 <= args.min_confidence <= 1 or args.min_margin < 0 or args.top_k < 1 or args.max_per_class < 1:
        raise ValueError("Invalid pseudo-label filtering arguments")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    uss_dir = args.uss_dir or args.data_root / "train_soundscapes"
    labels_csv = args.labels_csv or args.data_root / "train_soundscapes_labels.csv"
    files = discover_uss_files(uss_dir, labels_csv)
    if args.limit_files > 0:
        files = files[: args.limit_files]
    if not files:
        raise FileNotFoundError("No unlabeled soundscape files found")

    checkpoint = load_trusted_checkpoint(args.head_checkpoint)
    head_config = checkpoint["head_config"]
    label_to_index = {str(key): int(value) for key, value in checkpoint["label_to_index"].items()}
    index_to_label = checkpoint.get("index_to_label") or [
        label for label, _ in sorted(label_to_index.items(), key=lambda item: item[1])
    ]
    head = PerchEmbeddingClassifier(**head_config).to(device).eval()
    head.load_state_dict(checkpoint["model_state"], strict=True)
    perch = PerchONNXTeacher(args.perch_onnx, provider=args.perch_provider)
    print(f"Perch ONNX providers: {perch.active_providers}; head device: {device}")

    audio_config = AudioConfig()
    probabilities_all: list[np.ndarray] = []
    rows: list[dict[str, object]] = []
    cache_index = 0
    for audio_path in tqdm(files, desc="Perch-adapted USS inference"):
        waveform = load_audio_file(audio_path, audio_config.sample_rate)
        windows, starts = make_non_overlapping_windows(waveform, audio_config)
        per_window_predictions: list[np.ndarray] = []
        for start in range(0, len(windows), args.batch_size):
            embeddings = perch.encode(windows[start : start + args.batch_size])
            per_window_predictions.append(classify_embeddings(head, embeddings, device))
        predictions = np.concatenate(per_window_predictions, axis=0)
        relative_name = audio_path.relative_to(uss_dir).as_posix()
        top_count = min(max(args.top_k, 2), predictions.shape[1])
        top_indices = np.argpartition(-predictions, kth=top_count - 1, axis=1)[:, :top_count]
        for window_index, start_seconds in enumerate(starts):
            probs = predictions[window_index]
            ordered = top_indices[window_index][np.argsort(-probs[top_indices[window_index]])]
            top1, top2 = int(ordered[0]), int(ordered[1])
            top1_probability, top2_probability = float(probs[top1]), float(probs[top2])
            probabilities_all.append(probs.astype(np.float16))
            for rank, label_index in enumerate(ordered[: args.top_k], start=1):
                rows.append({"cache_index": cache_index, "filename": relative_name, "start_seconds": float(start_seconds), "end_seconds": float(start_seconds + audio_config.clip_seconds), "label": str(index_to_label[int(label_index)]), "label_index": int(label_index), "confidence": float(probs[int(label_index)]), "top1_confidence": top1_probability, "top2_confidence": top2_probability, "margin": top1_probability - top2_probability, "rank": rank})
            cache_index += 1

    import pandas as pd

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = pd.DataFrame(rows)
    cache_path = output_dir / "uss_teacher_predictions.npz"
    np.savez_compressed(cache_path, probabilities=np.stack(probabilities_all).astype(np.float16))
    candidates.to_csv(output_dir / "pseudo_label_candidates.csv", index=False)
    eligible = candidates[(candidates["rank"] == 1) & (candidates["top1_confidence"] >= args.min_confidence) & (candidates["margin"] >= args.min_margin)].sort_values("top1_confidence", ascending=False)
    kept_rows, class_counts = [], {}
    for _, row in eligible.iterrows():
        label = str(row["label"])
        if class_counts.get(label, 0) >= args.max_per_class:
            continue
        class_counts[label] = class_counts.get(label, 0) + 1
        kept_rows.append(row)
    accepted = pd.DataFrame(kept_rows, columns=candidates.columns)
    accepted.to_csv(output_dir / "pseudo_labels.csv", index=False)
    accepted.groupby("label").size().sort_values(ascending=False).rename("count").to_csv(output_dir / "pseudo_label_class_counts.csv", header=True)
    summary = {"head_checkpoint": str(args.head_checkpoint), "perch_onnx": str(args.perch_onnx), "perch_provider": args.perch_provider, "head_device": str(device), "uss_files": len(files), "windows": cache_index, "accepted_windows": len(accepted), "accepted_classes": int(accepted["label"].nunique()) if not accepted.empty else 0, "acceptance_rate": len(accepted) / max(cache_index, 1), "filters": to_json_safe(vars(args)), "artifacts": {"prediction_cache": str(cache_path), "all_candidates": str(output_dir / "pseudo_label_candidates.csv"), "accepted_pseudo_labels": str(output_dir / "pseudo_labels.csv"), "class_counts": str(output_dir / "pseudo_label_class_counts.csv")}}
    save_json(output_dir / "pseudo_label_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
