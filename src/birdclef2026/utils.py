from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch


def to_json_safe(value: Any) -> Any:
    """Convert common argparse/config values into portable checkpoint metadata."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): to_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(item) for item in value]
    return value


def seed_everything(seed: int) -> None:
    """Make data splits and training as reproducible as practical."""
    os.environ["PYTHONHASH_SEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_json_safe(payload), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def stage_runtime_files(output_dir: Path) -> dict[str, Any]:
    """Copy code and dependency manifests into a training output package.

    The resulting output directory can be uploaded as one Kaggle Dataset:

    output_dir/
      best.pt
      src/
      scripts/infer_sed_baseline.py
      requirements*.txt
    """
    project_root = Path(__file__).resolve().parents[2]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    copied_files: list[str] = []
    for directory_name in ("src", "scripts"):
        source_dir = project_root / directory_name
        destination_dir = output_dir / directory_name
        if not source_dir.exists():
            continue
        shutil.copytree(
            source_dir,
            destination_dir,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        copied_files.extend(
            str(path.relative_to(output_dir)).replace("\\", "/")
            for path in destination_dir.rglob("*")
            if path.is_file() and path.suffix == ".py"
        )

    for filename in (
        "requirements.txt",
        "requirements-perch.txt",
        "requirements-audioprotopnet.txt",
        "requirements-inference.txt",
        "requirements-perch-distill.txt",
        "birdclef2026-sed-baseline-b0-inference.ipynb",
    ):
        source_file = project_root / filename
        if source_file.exists():
            destination_file = output_dir / filename
            shutil.copy2(source_file, destination_file)
            copied_files.append(filename)

    manifest = {
        "project_root": str(project_root),
        "output_dir": str(output_dir),
        "files": sorted(set(copied_files)),
    }
    save_json(output_dir / "runtime_manifest.json", manifest)
    return manifest


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0

    @property
    def average(self) -> float:
        return self.total / max(self.count, 1)

    def update(self, value: float, n: int = 1) -> None:
        self.total += float(value) * n
        self.count += n
