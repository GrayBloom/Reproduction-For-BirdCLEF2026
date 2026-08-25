from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "birdclef2026-sed-baseline-b0-inference.ipynb"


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


cells = [
    markdown(
        """# BirdCLEF 2026：EfficientNet-B0 单模型 SED 推理

这个 notebook 是方案提出者集成推理 notebook 的单模型简化版。

它只使用一个 `sed_baseline_b0/best.pt`，不使用：

- Perch v2；
- SED ensemble；
- Amphibia/Insecta specialist；
- Genus specialist；
- Rank Blending；
- 冠军方案的复杂后处理。

使用前需要把训练输出目录 `sed_baseline_b0` 整体上传为一个 Kaggle Dataset，
其中应同时包含 `best.pt`、`src/` 和 `scripts/`。
"""
    ),
    code(
        """from pathlib import Path
import subprocess
import sys
import pandas as pd

# Kaggle competition input
DATA_ROOT = Path('/kaggle/input/competitions/birdclef-2026')

# 自动搜索训练输出包，兼容 Kaggle Dataset 多一层目录的情况。
INPUT_ROOT = Path('/kaggle/input')
PACKAGE_HINTS = [
    INPUT_ROOT / 'birdclef-sed-baseline-b0',
    INPUT_ROOT / 'birdclef2026-sed-baseline-b0',
    INPUT_ROOT / 'datasets' / 'grayness' / 'birdclef-sed-baseline-b0',
]

checkpoint_candidates = []
for root in PACKAGE_HINTS + [INPUT_ROOT]:
    if root.exists():
        checkpoint_candidates.extend(
            path for path in root.rglob('best.pt')
            if 'sed_baseline' in str(path).lower() or 'birdclef-sed-baseline' in str(path).lower()
        )
if not checkpoint_candidates:
    raise FileNotFoundError(
        'Cannot find best.pt. Upload the complete outputs/sed_baseline_b0 directory '
        'as one Kaggle Dataset.'
    )

CHECKPOINT = sorted(set(checkpoint_candidates), key=lambda path: str(path))[0]
PACKAGE_ROOT = CHECKPOINT.parent

script_candidates = list(PACKAGE_ROOT.rglob('infer_sed_baseline.py'))
if not script_candidates:
    script_candidates = list(INPUT_ROOT.rglob('infer_sed_baseline.py'))
if not script_candidates:
    raise FileNotFoundError(
        'Cannot find scripts/infer_sed_baseline.py in the uploaded package.'
    )
INFER_SCRIPT = script_candidates[0]
CODE_ROOT = INFER_SCRIPT.parents[1]

SAMPLE_SUBMISSION = DATA_ROOT / 'sample_submission.csv'
OUTPUT = Path('/kaggle/working/submission.csv')

print('DATA_ROOT:', DATA_ROOT)
print('PACKAGE_ROOT:', PACKAGE_ROOT)
print('CHECKPOINT:', CHECKPOINT)
print('CODE_ROOT:', CODE_ROOT)
print('INFER_SCRIPT:', INFER_SCRIPT)

assert DATA_ROOT.exists(), f'Missing competition data: {DATA_ROOT}'
assert CHECKPOINT.exists(), f'Missing checkpoint: {CHECKPOINT}'
assert INFER_SCRIPT.exists(), f'Missing inference script: {INFER_SCRIPT}'
assert SAMPLE_SUBMISSION.exists(), f'Missing sample submission: {SAMPLE_SUBMISSION}'

# Find the actual mounted test directory instead of assuming it is directly
# below DATA_ROOT. This handles Kaggle datasets with nested mount paths.
sample_first_row = pd.read_csv(SAMPLE_SUBMISSION, dtype=str, nrows=1).iloc[0]
first_test_stem = str(sample_first_row['row_id']).rsplit('_', 1)[0]
test_dir_candidates = [
    path for path in Path('/kaggle/input').rglob('test_soundscapes')
    if path.is_dir()
]
matched_test_dirs = [
    path for path in test_dir_candidates
    if any(
        candidate.is_file()
        and candidate.suffix.lower() in {'.ogg', '.wav', '.flac', '.mp3'}
        for candidate in path.rglob(f'{first_test_stem}.*')
    )
]
TEST_DIR = matched_test_dirs[0] if matched_test_dirs else None
TRAIN_DIR = DATA_ROOT / 'train_soundscapes'
SMOKE_N = 3
print('TEST_DIR:', TEST_DIR)
if TEST_DIR is None:
    print('Official test directory is empty/not populated; inference will use smoke fallback.')
"""
    ),
    code(
        """import importlib.util

missing_packages = [
    name for name in ('timm', 'soundfile')
    if importlib.util.find_spec(name) is None
]
if missing_packages:
    print('Installing missing packages:', missing_packages)
    subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '-q', 'timm==1.0.19', 'soundfile==0.12.1'],
        check=True,
    )
else:
    print('Runtime packages already available')
"""
    ),
    markdown(
        """## 运行单模型推理

推理脚本会：

1. 加载 `best.pt`；
2. 如果官方 `test_soundscapes` 已填充则读取它，否则自动从 `train_soundscapes` 取 3 个文件做 smoke test；
3. 每个文件切成 12 个 5 秒窗口；
4. 用 EfficientNet-B0 SED 模型预测；
5. 按 `sample_submission.csv` 的 `row_id` 和类别列对齐；
6. 生成提交文件。
"""
    ),
    code(
        """cmd = [
    sys.executable,
    str(INFER_SCRIPT),
    '--data-root', str(DATA_ROOT),
    '--test-dir', str(TEST_DIR) if TEST_DIR is not None else str(DATA_ROOT / 'test_soundscapes'),
    '--train-dir', str(TRAIN_DIR),
    '--smoke-n', str(SMOKE_N),
    '--checkpoint', str(CHECKPOINT),
    '--sample-submission', str(SAMPLE_SUBMISSION),
    '--output', str(OUTPUT),
    '--device', 'cpu',
    '--batch-size', '16',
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
    print('smoke submission format: OK; this file is for pipeline testing only')
else:
    assert submission['row_id'].equals(sample['row_id'])
    print('official submission format: OK')
"""
    ),
    markdown(
        """## 提交

在右侧 Output 中下载：

```text
submission.csv
```

如果是官方测试集已填充的模式，上传 Kaggle 进行在线评测；如果是 smoke 模式，生成的文件只用于验证推理和 submission 格式，不能用于 leaderboard 评分。

注意：这个 submission 只用于验证单个 EfficientNet-B0 SED baseline，分数不会等同于 2026 冠军方案的 ensemble 分数。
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

OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(OUTPUT)
