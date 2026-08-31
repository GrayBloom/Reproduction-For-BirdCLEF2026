"""Build the Kaggle CPU inference notebook for the Perch-adapted classifier head."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL_SPECS = [
    {
        "key": "perch_birdclef_head_mlp",
        "display": "Perch v2 embedding + BirdCLEF MLP head",
    },
    {
        "key": "perch_head_student_perch_only_pl0125_v1",
        "display": "Perch v2 BirdCLEF MLP student (Perch-only PL 0.125)",
    },
    {
        "key": "perch_head_student_cnnperch_agree_pl0125_v1",
        "display": "Perch v2 BirdCLEF MLP student (CNN-Perch Agreement PL 0.125)",
    },
]


def cell(cell_type: str, source: str) -> dict:
    return {"cell_type": cell_type, "metadata": {}, "source": source.splitlines(keepends=True), **({"execution_count": None, "outputs": []} if cell_type == "code" else {})}


def build_notebook(spec: dict) -> Path:
    model_key = spec["key"]
    display = spec["display"]
    output_path = ROOT / "outputs" / model_key / f"birdclef2026-{model_key}-inference.ipynb"
    if not output_path.parent.exists():
        raise FileNotFoundError(f"Missing model output directory: {output_path.parent}")
    cells = [
        cell("markdown", f"""# BirdCLEF 2026: {display} inference

This notebook runs a frozen Perch v2 ONNX embedding extractor followed by a
competition-trained 234-class BirdCLEF MLP head. It is a standalone Perch-adapted
model, not the CNN SED pipeline.

Attach three Kaggle Datasets:

1. the complete `{model_key}` output folder;
2. `perch_v2_no_dft.onnx`.
3. an offline-wheel folder containing Python 3.12 Linux wheels for
   `onnxruntime` and `soundfile` (including their unresolved dependencies).

Kaggle hidden rerun is CPU-only. If the public test directory is empty, the
notebook performs a three-soundscape format smoke test from `train_soundscapes`.
"""),
        cell("code", """from pathlib import Path
import subprocess
import sys
import pandas as pd

DATA_ROOT = Path('/kaggle/input/competitions/birdclef-2026')
INPUT_ROOT = Path('/kaggle/input')
MODEL_KEY = '__MODEL_KEY__'

checkpoint_candidates = [
    path for path in INPUT_ROOT.rglob('best.pt')
    if MODEL_KEY in str(path).lower()
]
if not checkpoint_candidates:
    raise FileNotFoundError('Cannot find Perch BirdCLEF head best.pt. Attach the full model output folder.')
HEAD_CHECKPOINT = sorted(checkpoint_candidates, key=lambda path: str(path))[0]
PACKAGE_ROOT = HEAD_CHECKPOINT.parent
script_candidates = list(PACKAGE_ROOT.rglob('infer_perch_embedding_classifier.py'))
if not script_candidates:
    script_candidates = list(INPUT_ROOT.rglob('infer_perch_embedding_classifier.py'))
if not script_candidates:
    raise FileNotFoundError('Cannot find infer_perch_embedding_classifier.py in the attached model package.')
INFER_SCRIPT = script_candidates[0]

onnx_candidates = list(INPUT_ROOT.rglob('perch_v2_no_dft.onnx'))
if not onnx_candidates:
    onnx_candidates = [path for path in INPUT_ROOT.rglob('*.onnx') if 'perch' in path.name.lower()]
if not onnx_candidates:
    raise FileNotFoundError('Cannot find Perch ONNX. Attach a Dataset containing perch_v2_no_dft.onnx.')
PERCH_ONNX = sorted(onnx_candidates, key=lambda path: str(path))[0]

SAMPLE_SUBMISSION = DATA_ROOT / 'sample_submission.csv'
OUTPUT = Path('/kaggle/working/submission.csv')
TRAIN_DIR = DATA_ROOT / 'train_soundscapes'
TEST_DIR = DATA_ROOT / 'test_soundscapes'

print('HEAD CHECKPOINT:', HEAD_CHECKPOINT)
print('PERCH ONNX:', PERCH_ONNX)
print('INFERENCE SCRIPT:', INFER_SCRIPT)
assert DATA_ROOT.exists() and HEAD_CHECKPOINT.exists() and PERCH_ONNX.exists()
""".replace("__MODEL_KEY__", model_key)),
        cell("code", """import importlib
import importlib.util

required = ('onnxruntime', 'soundfile')
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    wheel_dirs = sorted({wheel.parent for wheel in INPUT_ROOT.rglob('*.whl')})
    if not wheel_dirs:
        raise RuntimeError(
            'Kaggle Internet is disabled and onnxruntime is not preinstalled. '
            'Attach an offline-wheel Dataset containing CPython 3.12 Linux wheels.'
        )
    install_cmd = [sys.executable, '-m', 'pip', 'install', '--no-index']
    for wheel_dir in wheel_dirs:
        install_cmd.extend(['--find-links', str(wheel_dir)])
    install_cmd.extend(['onnxruntime', 'soundfile'])
    print('Offline install:', ' '.join(install_cmd))
    subprocess.run(install_cmd, check=True)
    importlib.invalidate_caches()
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(f'Offline installation completed but imports are still missing: {missing}')
    print('Installed from attached wheels:', required)
else:
    print('Runtime packages already available')
"""),
        cell("code", """cmd = [
    sys.executable, str(INFER_SCRIPT),
    '--data-root', str(DATA_ROOT),
    '--test-dir', str(TEST_DIR),
    '--train-dir', str(TRAIN_DIR),
    '--smoke-n', '3',
    '--perch-onnx', str(PERCH_ONNX),
    '--perch-provider', 'CPUExecutionProvider',
    '--head-checkpoint', str(HEAD_CHECKPOINT),
    '--sample-submission', str(SAMPLE_SUBMISSION),
    '--output', str(OUTPUT),
    '--device', 'cpu',
    '--batch-size', '16',
]
print('Running:', ' '.join(cmd))
subprocess.run(cmd, check=True)
"""),
        cell("code", """import json

submission = pd.read_csv(OUTPUT)
sample = pd.read_csv(SAMPLE_SUBMISSION)
meta = json.loads(Path(str(OUTPUT) + '.meta.json').read_text())
print('submission shape:', submission.shape)
display(submission.head())
assert list(submission.columns) == list(sample.columns)
assert submission.iloc[:, 1:].notna().all().all()
if meta['smoke_mode']:
    assert len(submission) == meta['num_soundscapes'] * 12
    print('Smoke submission format: OK; not leaderboard-scored.')
else:
    assert submission['row_id'].equals(sample['row_id'])
    print('Official submission format: OK')
"""),
        cell("markdown", """## Output

The submission file is written to:

```text
/kaggle/working/submission.csv
```

Only a hidden rerun with populated official test audio produces a leaderboard-scored submission.
"""),
    ]
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
    output_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    return output_path


if __name__ == "__main__":
    for model_spec in MODEL_SPECS:
        model_dir = ROOT / "outputs" / model_spec["key"]
        if not model_dir.exists():
            print(f"skip missing output directory: {model_dir}")
            continue
        print(build_notebook(model_spec))
