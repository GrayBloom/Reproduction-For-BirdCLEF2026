from __future__ import annotations

import csv
import datetime as dt
import json
import platform
import sys
from pathlib import Path
from typing import Any

import torch

from .utils import save_json, to_json_safe


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


class RunLogger:
    """Append-only event logger that survives interruptions between epochs."""

    def __init__(self, output_dir: Path) -> None:
        self.path = Path(output_dir) / "training_events.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def log(self, event: str, **payload: Any) -> None:
        record = {
            "timestamp": utc_now(),
            "event": event,
            **to_json_safe(payload),
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def environment_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": _package_version("torchvision"),
        "torchaudio": _package_version("torchaudio"),
        "timm": _package_version("timm"),
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "device": str(device),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        info.update(
            {
                "gpu_name": torch.cuda.get_device_name(device),
                "gpu_count": torch.cuda.device_count(),
                "gpu_memory_total_gb": round(
                    torch.cuda.get_device_properties(device).total_memory / 1024**3,
                    3,
                ),
            }
        )
    return info


def _package_version(name: str) -> str | None:
    try:
        module = __import__(name)
        return getattr(module, "__version__", None)
    except Exception:
        return None


def parameter_counts(model: torch.nn.Module) -> dict[str, int]:
    return {
        "total": int(sum(parameter.numel() for parameter in model.parameters())),
        "trainable": int(
            sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        ),
    }


def artifact_listing(output_dir: Path) -> list[dict[str, Any]]:
    output_dir = Path(output_dir)
    artifacts: list[dict[str, Any]] = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            artifacts.append(
                {
                    "path": str(path.relative_to(output_dir)).replace("\\", "/"),
                    "bytes": path.stat().st_size,
                }
            )
    return artifacts


def write_history_csv(output_dir: Path, history: list[dict[str, Any]]) -> Path:
    path = Path(output_dir) / "epoch_history.csv"
    if not history:
        path.write_text("", encoding="utf-8")
        return path
    keys = list(history[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)
    return path


def write_run_reports(output_dir: Path, report: dict[str, Any]) -> None:
    output_dir = Path(output_dir)
    write_history_csv(output_dir, report.get("per_fold_training", [{}])[0].get("history", []))
    report["artifact_paths"] = {
        "output_dir": str(output_dir),
        "files": artifact_listing(output_dir),
        "best_checkpoint": str(output_dir / "best.pt") if (output_dir / "best.pt").exists() else None,
        "validation_predictions": (
            str(output_dir / "best_valid_predictions.npz")
            if (output_dir / "best_valid_predictions.npz").exists()
            else None
        ),
    }
    save_json(output_dir / "run_report.json", report)
    (output_dir / "run_report.md").write_text(
        render_report_markdown(report),
        encoding="utf-8",
    )


def render_report_markdown(report: dict[str, Any]) -> str:
    titles = {
        "setup": "Setup",
        "data_split": "Data / Split",
        "model": "Model",
        "loss": "Loss",
        "augmentation": "Augmentation",
        "prior_features": "Prior Features",
        "per_fold_training": "Per-fold Training",
        "per_fold_validation": "Per-fold Validation",
        "oof_summary": "OOF Summary",
        "artifact_paths": "Artifact Paths",
        "test_inference_submission": "Test Inference / Submission",
    }
    lines = ["# BirdCLEF2026 Training Run Report", ""]
    for key, title in titles.items():
        lines.extend([f"## {title}", "", "```json"])
        lines.append(json.dumps(report.get(key, {}), ensure_ascii=False, indent=2, default=str))
        lines.extend(["```", ""])
    return "\n".join(lines)
