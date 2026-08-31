"""Build high-precision USS pseudo-labels where CNN and Perch agree."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.birdclef2026.data import build_label_mapping
from src.birdclef2026.utils import save_json, to_json_safe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build CNN-Perch top-1 agreement pseudo-label cache")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cnn-cache-dir", type=Path, required=True)
    parser.add_argument("--perch-cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cnn-min-confidence", type=float, default=0.60)
    parser.add_argument("--cnn-min-margin", type=float, default=0.08)
    parser.add_argument("--perch-min-confidence", type=float, default=0.60)
    parser.add_argument("--perch-min-margin", type=float, default=0.08)
    parser.add_argument("--cnn-blend-weight", type=float, default=0.5)
    parser.add_argument("--max-per-class", type=int, default=1500)
    return parser.parse_args()


def top1_and_margin(probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    top_two = np.argpartition(-probabilities, kth=1, axis=1)[:, :2]
    ordered = np.take_along_axis(
        top_two,
        np.argsort(-np.take_along_axis(probabilities, top_two, axis=1), axis=1),
        axis=1,
    )
    top1, top2 = ordered[:, 0], ordered[:, 1]
    top1_probability = probabilities[np.arange(len(probabilities)), top1]
    margin = top1_probability - probabilities[np.arange(len(probabilities)), top2]
    return top1, top1_probability, margin


def load_window_index(cache_dir: Path, name: str) -> pd.DataFrame:
    path = cache_dir / "pseudo_label_candidates.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name} candidates: {path}")
    frame = pd.read_csv(path, dtype={"filename": str, "label": str})
    required = {"cache_index", "filename", "start_seconds", "end_seconds", "label", "label_index", "rank"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{name} candidate table missing: {required - set(frame.columns)}")
    frame = frame[frame["rank"] == 1].copy()
    if frame["cache_index"].duplicated().any():
        raise ValueError(f"{name} has duplicate rank-1 rows per cache_index")
    return frame


def validate_label_order(frame: pd.DataFrame, index_to_label: list[str], name: str) -> None:
    expected = frame["label_index"].astype(int).map(lambda index: index_to_label[index] if 0 <= index < len(index_to_label) else None)
    mismatch = frame[expected.astype(str) != frame["label"].astype(str)]
    if not mismatch.empty:
        raise ValueError(f"{name} probability class order does not match BirdCLEF taxonomy")


def main() -> None:
    args = parse_args()
    for name, value in {
        "cnn_min_confidence": args.cnn_min_confidence,
        "perch_min_confidence": args.perch_min_confidence,
        "cnn_blend_weight": args.cnn_blend_weight,
    }.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    if args.cnn_min_margin < 0 or args.perch_min_margin < 0 or args.max_per_class < 1:
        raise ValueError("Margins must be non-negative and max-per-class positive")

    cnn_cache_dir, perch_cache_dir = args.cnn_cache_dir.resolve(), args.perch_cache_dir.resolve()
    cnn_probs_path = cnn_cache_dir / "uss_teacher_predictions.npz"
    perch_probs_path = perch_cache_dir / "uss_teacher_predictions.npz"
    if not cnn_probs_path.is_file() or not perch_probs_path.is_file():
        raise FileNotFoundError("Both cache directories must contain uss_teacher_predictions.npz")
    cnn_index = load_window_index(cnn_cache_dir, "CNN")
    perch_index = load_window_index(perch_cache_dir, "Perch")
    _, index_to_label = build_label_mapping(args.data_root / "taxonomy.csv", args.data_root / "train.csv")
    validate_label_order(cnn_index, index_to_label, "CNN")
    validate_label_order(perch_index, index_to_label, "Perch")

    key_columns = ["filename", "start_seconds"]
    merged = cnn_index.merge(
        perch_index,
        on=key_columns,
        how="inner",
        suffixes=("_cnn", "_perch"),
        validate="one_to_one",
    ).sort_values(key_columns).reset_index(drop=True)
    if merged.empty:
        raise ValueError("CNN and Perch caches have no common USS windows")
    cnn_probabilities = np.load(cnn_probs_path, allow_pickle=False)["probabilities"].astype(np.float32)
    perch_probabilities = np.load(perch_probs_path, allow_pickle=False)["probabilities"].astype(np.float32)
    cnn_indices = merged["cache_index_cnn"].astype(int).to_numpy()
    perch_indices = merged["cache_index_perch"].astype(int).to_numpy()
    cnn_probs = cnn_probabilities[cnn_indices]
    perch_probs = perch_probabilities[perch_indices]
    if cnn_probs.shape != perch_probs.shape or cnn_probs.shape[1] != len(index_to_label):
        raise ValueError(f"Incompatible cache probability shapes: CNN={cnn_probs.shape}, Perch={perch_probs.shape}")

    cnn_top1, cnn_confidence, cnn_margin = top1_and_margin(cnn_probs)
    perch_top1, perch_confidence, perch_margin = top1_and_margin(perch_probs)
    agreed = cnn_top1 == perch_top1
    accepted_mask = (
        agreed
        & (cnn_confidence >= args.cnn_min_confidence)
        & (cnn_margin >= args.cnn_min_margin)
        & (perch_confidence >= args.perch_min_confidence)
        & (perch_margin >= args.perch_min_margin)
    )
    blended_probs = args.cnn_blend_weight * cnn_probs + (1.0 - args.cnn_blend_weight) * perch_probs
    candidates = pd.DataFrame(
        {
            "cache_index": np.arange(len(merged), dtype=np.int64),
            "filename": merged["filename"].astype(str),
            "start_seconds": merged["start_seconds"].astype(float),
            "end_seconds": merged["end_seconds_cnn"].astype(float),
            "label": [index_to_label[index] for index in cnn_top1],
            "label_index": cnn_top1.astype(int),
            "confidence": np.minimum(cnn_confidence, perch_confidence),
            "cnn_confidence": cnn_confidence,
            "perch_confidence": perch_confidence,
            "cnn_margin": cnn_margin,
            "perch_margin": perch_margin,
            "agreed_top1": agreed,
            "rank": 1,
        }
    )
    eligible = candidates[accepted_mask].sort_values("confidence", ascending=False)
    kept_rows: list[pd.Series] = []
    class_counts: dict[str, int] = {}
    for _, row in eligible.iterrows():
        label = str(row["label"])
        if class_counts.get(label, 0) >= args.max_per_class:
            continue
        class_counts[label] = class_counts.get(label, 0) + 1
        kept_rows.append(row)
    accepted = pd.DataFrame(kept_rows, columns=candidates.columns)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "uss_teacher_predictions.npz", probabilities=blended_probs.astype(np.float16))
    candidates.to_csv(output_dir / "pseudo_label_candidates.csv", index=False)
    accepted.to_csv(output_dir / "pseudo_labels.csv", index=False)
    accepted.groupby("label").size().sort_values(ascending=False).rename("count").to_csv(
        output_dir / "pseudo_label_class_counts.csv", header=True
    )
    summary = {
        "cnn_cache_dir": str(cnn_cache_dir),
        "perch_cache_dir": str(perch_cache_dir),
        "common_windows": int(len(merged)),
        "top1_agreement_windows": int(agreed.sum()),
        "top1_agreement_rate": float(agreed.mean()),
        "eligible_before_class_cap": int(accepted_mask.sum()),
        "accepted_windows": int(len(accepted)),
        "accepted_classes": int(accepted["label"].nunique()) if not accepted.empty else 0,
        "acceptance_rate": float(len(accepted) / len(merged)),
        "filters": to_json_safe(vars(args)),
        "artifacts": {
            "blended_prediction_cache": str(output_dir / "uss_teacher_predictions.npz"),
            "all_candidates": str(output_dir / "pseudo_label_candidates.csv"),
            "accepted_pseudo_labels": str(output_dir / "pseudo_labels.csv"),
            "class_counts": str(output_dir / "pseudo_label_class_counts.csv"),
        },
    }
    save_json(output_dir / "pseudo_label_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if accepted.empty:
        print("WARNING: no CNN-Perch pseudo-labels passed agreement filtering.")


if __name__ == "__main__":
    main()
