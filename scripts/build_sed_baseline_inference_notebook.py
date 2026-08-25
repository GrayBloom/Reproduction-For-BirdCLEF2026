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

使用前需要把以下两个目录作为 Kaggle Dataset 挂载：

1. BirdCLEF2026 competition data；
2. 本项目代码和 `best.pt` checkpoint。
"""
    ),
    code(
        """from pathlib import Path
import subprocess
import sys
import pandas as pd

# Kaggle competition input
DATA_ROOT = Path('/kaggle/input/competitions/birdclef-2026')

# 修改为你上传的 checkpoint Dataset 路径
CHECKPOINT = Path('/kaggle/input/birdclef2026-sed-baseline-b0/best.pt')

# 修改为你上传的项目代码 Dataset 路径
CODE_ROOT = Path('/kaggle/input/birdclef2026-sed-code')
INFER_SCRIPT = CODE_ROOT / 'scripts' / 'infer_sed_baseline.py'

SAMPLE_SUBMISSION = DATA_ROOT / 'sample_submission.csv'
OUTPUT = Path('/kaggle/working/submission_sed_baseline_b0.csv')

print('DATA_ROOT:', DATA_ROOT)
print('CHECKPOINT:', CHECKPOINT)
print('CODE_ROOT:', CODE_ROOT)
print('INFER_SCRIPT:', INFER_SCRIPT)

assert DATA_ROOT.exists(), f'Missing competition data: {DATA_ROOT}'
assert CHECKPOINT.exists(), f'Missing checkpoint: {CHECKPOINT}'
assert INFER_SCRIPT.exists(), f'Missing inference script: {INFER_SCRIPT}'
assert SAMPLE_SUBMISSION.exists(), f'Missing sample submission: {SAMPLE_SUBMISSION}'
"""
    ),
    markdown(
        """## 运行单模型推理

推理脚本会：

1. 加载 `best.pt`；
2. 读取 `test_soundscapes`；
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
    '--test-dir', 'test_soundscapes',
    '--checkpoint', str(CHECKPOINT),
    '--sample-submission', str(SAMPLE_SUBMISSION),
    '--output', str(OUTPUT),
    '--device', 'cuda',
    '--batch-size', '16',
]

print('Running:', ' '.join(cmd))
subprocess.run(cmd, check=True)
"""
    ),
    code(
        """submission = pd.read_csv(OUTPUT)
sample = pd.read_csv(SAMPLE_SUBMISSION)

print('submission shape:', submission.shape)
print('sample shape:', sample.shape)
display(submission.head())

assert list(submission.columns) == list(sample.columns)
assert submission['row_id'].equals(sample['row_id'])
assert submission.iloc[:, 1:].notna().all().all()
print('submission format: OK')
"""
    ),
    markdown(
        """## 提交

在右侧 Output 中下载：

```text
submission_sed_baseline_b0.csv
```

然后上传 Kaggle 进行在线评测。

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
