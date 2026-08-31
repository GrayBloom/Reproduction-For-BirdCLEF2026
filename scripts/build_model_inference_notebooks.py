from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

MODEL_SPECS = [
    {
        "key": "sed_baseline_b3",
        "display": "EfficientNet-B3",
        "backbone": "tf_efficientnet_b3.ns_jft_in1k",
        "batch_size": 8,
    },
    {
        "key": "sed_baseline_effv2s",
        "display": "EfficientNetV2-S",
        "backbone": "tf_efficientnetv2_s.in21k_ft_in1k",
        "batch_size": 8,
    },
    {
        "key": "sed_baseline_convnext_tiny",
        "display": "ConvNeXt-Tiny",
        "backbone": "convnext_tiny.in12k_ft_in1k",
        "batch_size": 8,
    },
    {
        "key": "effv2s_perch_finetune",
        "display": "EfficientNetV2-S Perch-Distilled Fine-tune",
        "backbone": "tf_efficientnetv2_s.in21k_ft_in1k",
        "batch_size": 8,
    },
    {
        "key": "effv2s_lss_e2a",
        "display": "EfficientNetV2-S Perch Fine-tune + LSS Injection E2a",
        "backbone": "tf_efficientnetv2_s.in21k_ft_in1k",
        "batch_size": 8,
    },
    {
        "key": "effv2s_lss_e2b",
        "display": "EfficientNetV2-S Perch Fine-tune + LSS Injection E2b",
        "backbone": "tf_efficientnetv2_s.in21k_ft_in1k",
        "batch_size": 8,
    },
    {
        "key": "effv2s_uss_ns1",
        "display": "EfficientNetV2-S USS-1 Noisy Student",
        "backbone": "tf_efficientnetv2_s.in21k_ft_in1k",
        "batch_size": 8,
    },
    {
        "key": "effv2s_uss_ns1_pl025",
        "display": "EfficientNetV2-S USS-1 Noisy Student (PL Ratio 0.25)",
        "backbone": "tf_efficientnetv2_s.in21k_ft_in1k",
        "batch_size": 8,
    },
    {
        "key": "effv2s_uss_ns1_pl040",
        "display": "EfficientNetV2-S USS-1 Noisy Student (PL Ratio 0.40)",
        "backbone": "tf_efficientnetv2_s.in21k_ft_in1k",
        "batch_size": 8,
    },
    {
        "key": "effv2s_uss_ns1_pl025_conf060_margin008_maxlabels",
        "display": "EfficientNetV2-S USS-1 (PL 0.25, Strict PL, Max-Label-Sum Sampling)",
        "backbone": "tf_efficientnetv2_s.in21k_ft_in1k",
        "batch_size": 8,
    },
    {
        "key": "effv2s_uss_ns1_pl025_conf075_margin012_maxlabels",
        "display": "EfficientNetV2-S USS-1 (PL 0.25, PL Confidence 0.75, Max-Label-Sum Sampling)",
        "backbone": "tf_efficientnetv2_s.in21k_ft_in1k",
        "batch_size": 8,
    },
    {
        "key": "effv2s_uss_ns1_pl025_conf085_margin015_maxlabels",
        "display": "EfficientNetV2-S USS-1 (PL 0.25, PL Confidence 0.85, Max-Label-Sum Sampling)",
        "backbone": "tf_efficientnetv2_s.in21k_ft_in1k",
        "batch_size": 8,
    },
    {
        "key": "effv2s_uss_ns2_pl025_conf060_margin008_maxlabels",
        "display": "EfficientNetV2-S USS-2 (PL 0.25, PL Confidence 0.60, Max-Label-Sum Sampling)",
        "backbone": "tf_efficientnetv2_s.in21k_ft_in1k",
        "batch_size": 8,
    },
    {
        "key": "effv2s_lssclean_cnnperch_agree_v1_pl0125",
        "display": "EfficientNetV2-S E2b + CNN-Perch Agreement PL (0.125)",
        "backbone": "tf_efficientnetv2_s.in21k_ft_in1k",
        "batch_size": 8,
    },
    {
        "key": "effv2s_lssclean_perchhead_pl025_maxlabels_v1",
        "display": "EfficientNetV2-S E2b + Perch-Head PL (0.25)",
        "backbone": "tf_efficientnetv2_s.in21k_ft_in1k",
        "batch_size": 8,
    },
]


def markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def build_notebook(spec: dict) -> Path:
    key = spec["key"]
    display_name = spec["display"]
    backbone = spec["backbone"]
    batch_size = spec["batch_size"]
    model_dir = ROOT / "outputs" / key
    output_path = model_dir / f"birdclef2026-{key}-inference.ipynb"

    cells = [
        markdown(
            f"""# BirdCLEF 2026：{display_name} 单模型 SED 推理

这个 notebook 只使用 `{key}/best.pt`，对应 Backbone：

```text
{backbone}
```

不使用 Perch、模型 ensemble、专家模型或 Rank Blending。

如果官方 `test_soundscapes` 目录只有提示 txt 或为空，脚本会自动从
`train_soundscapes` 选取 3 个音频做 smoke test。
"""
        ),
        code(
            f"""from pathlib import Path
import subprocess
import sys
import pandas as pd

DATA_ROOT = Path('/kaggle/input/competitions/birdclef-2026')
INPUT_ROOT = Path('/kaggle/input')
PACKAGE_KEY = '{key}'

PACKAGE_HINTS = [
    INPUT_ROOT / f'{{PACKAGE_KEY}}',
    INPUT_ROOT / f'birdclef-{{PACKAGE_KEY.replace("_", "-")}}',
    INPUT_ROOT / f'birdclef2026-{{PACKAGE_KEY}}',
    INPUT_ROOT / 'datasets' / 'grayness' / f'birdclef-{{PACKAGE_KEY.replace("_", "-")}}',
    INPUT_ROOT / 'datasets' / 'grayness' / 'birdclef-sed-baseline-b0' / PACKAGE_KEY,
]

checkpoint_candidates = []
for root in PACKAGE_HINTS + [INPUT_ROOT]:
    if root.exists():
        checkpoint_candidates.extend(
            path for path in root.rglob('best.pt')
            if PACKAGE_KEY in str(path).lower()
        )
if not checkpoint_candidates:
    raise FileNotFoundError(
        f'Cannot find best.pt for {{PACKAGE_KEY}}. Upload the complete output directory.'
    )

CHECKPOINT = sorted(set(checkpoint_candidates), key=lambda path: str(path))[0]
PACKAGE_ROOT = CHECKPOINT.parent
script_candidates = list(PACKAGE_ROOT.rglob('infer_sed_baseline.py'))
if not script_candidates:
    script_candidates = list(INPUT_ROOT.rglob('infer_sed_baseline.py'))
if not script_candidates:
    raise FileNotFoundError('Cannot find infer_sed_baseline.py in the model package.')
INFER_SCRIPT = script_candidates[0]

SAMPLE_SUBMISSION = DATA_ROOT / 'sample_submission.csv'
OUTPUT = Path('/kaggle/working/submission.csv')
TRAIN_DIR = DATA_ROOT / 'train_soundscapes'
SMOKE_N = 3

sample_first_row = pd.read_csv(SAMPLE_SUBMISSION, dtype=str, nrows=1).iloc[0]
first_test_stem = str(sample_first_row['row_id']).rsplit('_', 1)[0]
audio_suffixes = {{'.ogg', '.wav', '.flac', '.mp3'}}
test_dir_candidates = [
    path for path in INPUT_ROOT.rglob('test_soundscapes')
    if path.is_dir()
]
matched_test_dirs = [
    path for path in test_dir_candidates
    if any(
        candidate.is_file() and candidate.suffix.lower() in audio_suffixes
        for candidate in path.rglob(f'{{first_test_stem}}.*')
    )
]
TEST_DIR = matched_test_dirs[0] if matched_test_dirs else DATA_ROOT / 'test_soundscapes'

print('MODEL:', PACKAGE_KEY)
print('BACKBONE:', '{backbone}')
print('PACKAGE_ROOT:', PACKAGE_ROOT)
print('CHECKPOINT:', CHECKPOINT)
print('INFER_SCRIPT:', INFER_SCRIPT)
print('TEST_DIR:', TEST_DIR)
assert DATA_ROOT.exists()
assert CHECKPOINT.exists()
assert INFER_SCRIPT.exists()
assert SAMPLE_SUBMISSION.exists()
"""
        ),
        code(
            """import importlib.util

missing_packages = [
    name for name in ('timm', 'soundfile')
    if importlib.util.find_spec(name) is None
]
if missing_packages:
    subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '-q', 'timm==1.0.19', 'soundfile==0.12.1'],
        check=True,
    )
    print('Installed:', missing_packages)
else:
    print('Runtime packages already available')
"""
        ),
        markdown(
            """## 运行推理

Kaggle 当前非正式提交阶段通常没有真正的测试音频，因此推理脚本会自动进入 smoke mode，使用 3 个训练 soundscape。

正式隐藏重跑时，如果 `test_soundscapes` 中出现音频文件，则自动使用官方测试集。
"""
        ),
        code(
            f"""cmd = [
    sys.executable,
    str(INFER_SCRIPT),
    '--data-root', str(DATA_ROOT),
    '--test-dir', str(TEST_DIR),
    '--train-dir', str(TRAIN_DIR),
    '--smoke-n', str(SMOKE_N),
    '--checkpoint', str(CHECKPOINT),
    '--backbone', '{backbone}',
    '--sample-submission', str(SAMPLE_SUBMISSION),
    '--output', str(OUTPUT),
    '--device', 'cpu',
    '--batch-size', '{batch_size}',
]

print('Running:', ' '.join(cmd))
subprocess.run(cmd, check=True)
"""
        ),
        code(
            """import json

submission = pd.read_csv(OUTPUT)
sample = pd.read_csv(SAMPLE_SUBMISSION)
meta = json.loads(Path(str(OUTPUT) + '.meta.json').read_text())

print('submission shape:', submission.shape)
print('sample shape:', sample.shape)
display(submission.head())

assert list(submission.columns) == list(sample.columns)
assert submission.iloc[:, 1:].notna().all().all()
if meta['smoke_mode']:
    assert len(submission) == meta['num_soundscapes'] * 12
    print('smoke submission format: OK; not for leaderboard scoring')
else:
    assert submission['row_id'].equals(sample['row_id'])
    print('official submission format: OK')
"""
        ),
        markdown(
            """## 输出

最终文件统一保存为：

```text
/kaggle/working/submission.csv
```

只有在官方测试音频被填充的 hidden rerun 中，这个文件才可以用于 leaderboard 评测。
"""
        ),
    ]

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    output_path.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return output_path


for model_spec in MODEL_SPECS:
    model_dir = ROOT / "outputs" / model_spec["key"]
    if not model_dir.exists():
        print(f"skip missing output directory: {model_dir}")
        continue
    print(build_notebook(model_spec))
