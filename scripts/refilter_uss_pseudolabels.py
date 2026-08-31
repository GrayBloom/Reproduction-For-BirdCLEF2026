"""Create a new pseudo-label subset from an existing teacher inference cache."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.birdclef2026.utils import save_json, to_json_safe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-filter USS pseudo-label candidates without rerunning teacher inference"
    )
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-confidence", type=float, required=True)
    parser.add_argument("--min-margin", type=float, required=True)
    parser.add_argument("--max-per-class", type=int, default=1500)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.min_confidence <= 1.0:
        raise ValueError("--min-confidence must be in [0, 1]")
    if args.min_margin < 0.0:
        raise ValueError("--min-margin must be non-negative")
    if args.max_per_class < 1:
        raise ValueError("--max-per-class must be positive")

    source_dir = args.source_dir.resolve()
    candidates_path = source_dir / "pseudo_label_candidates.csv"
    prediction_cache = source_dir / "uss_teacher_predictions.npz"
    source_summary_path = source_dir / "pseudo_label_summary.json"
    if not candidates_path.is_file() or not prediction_cache.is_file():
        raise FileNotFoundError(
            "source-dir must contain pseudo_label_candidates.csv and "
            f"uss_teacher_predictions.npz; got {source_dir}"
        )

    candidates = pd.read_csv(candidates_path, dtype={"filename": str, "label": str})
    required = {"cache_index", "label", "rank", "top1_confidence", "margin"}
    if not required.issubset(candidates.columns):
        raise ValueError(f"Candidate table is missing {required - set(candidates.columns)}")
    source_windows = int(candidates["cache_index"].nunique())
    eligible = candidates[
        (candidates["rank"] == 1)
        & (candidates["top1_confidence"] >= args.min_confidence)
        & (candidates["margin"] >= args.min_margin)
    ].sort_values("top1_confidence", ascending=False)

    kept_indices: list[int] = []
    class_counts: dict[str, int] = {}
    for row_index, row in eligible.iterrows():
        label = str(row["label"])
        if class_counts.get(label, 0) >= args.max_per_class:
            continue
        class_counts[label] = class_counts.get(label, 0) + 1
        kept_indices.append(row_index)
    accepted = candidates.loc[kept_indices].reset_index(drop=True)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    accepted_path = output_dir / "pseudo_labels.csv"
    class_counts_path = output_dir / "pseudo_label_class_counts.csv"
    accepted.to_csv(accepted_path, index=False)
    accepted.groupby("label").size().sort_values(ascending=False).rename("count").to_csv(
        class_counts_path, header=True
    )

    source_summary = {}
    if source_summary_path.is_file():
        source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
    source_record = {
        "source_dir": str(source_dir),
        "prediction_cache": str(prediction_cache),
        "candidate_table": str(candidates_path),
        "source_teacher_checkpoint": source_summary.get("teacher_checkpoint"),
        "source_windows": source_windows,
    }
    save_json(output_dir / "pseudo_label_source.json", source_record)
    summary = {
        "source": source_record,
        "filters": to_json_safe(vars(args)),
        "candidate_windows": source_windows,
        "eligible_before_class_cap": int(len(eligible)),
        "accepted_windows": int(len(accepted)),
        "accepted_classes": int(accepted["label"].nunique()) if not accepted.empty else 0,
        "acceptance_rate": float(len(accepted) / max(source_windows, 1)),
        "artifacts": {
            "accepted_pseudo_labels": str(accepted_path),
            "class_counts": str(class_counts_path),
            "source_record": str(output_dir / "pseudo_label_source.json"),
        },
    }
    save_json(output_dir / "pseudo_label_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if accepted.empty:
        print("WARNING: no pseudo-labels passed filtering; lower thresholds deliberately.")


if __name__ == "__main__":
    main()
