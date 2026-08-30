# BirdCLEF+ 2026 Solution Reproduction

An educational, work-in-progress reproduction of the winning approach for the
[Kaggle BirdCLEF+ 2026 competition](https://www.kaggle.com/competitions/birdclef-2026/overview).

This repository is inspired by the solutions shared by **Nikita Babych**, winner
of BirdCLEF 2025 and BirdCLEF+ 2026:

- [BirdCLEF 2025 — 1st Place Solution: Multi-Iterative Noisy Student](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n)
- [BirdCLEF+ 2026 — 1st Place Solution: Noisy Student Meets Distillation](https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati)

Congratulations to Nikita Babych on defending the title. The clarity and depth
of these solution write-ups have been tremendously helpful to my learning in
data science competitions.

> This is an independent educational reproduction, not an official repository
> or implementation by the competition organizers or Nikita Babych.

## Project status

The repository currently reproduces the early and middle stages of the pipeline:

1. Log-Mel SED baselines with several CNN backbones.
2. Perch v2 embedding distillation into an EfficientNetV2-S student.
3. Supervised focal-audio fine-tuning.
4. Labeled Soundscape Snippet (LSS) injection experiments:
   - **E2a:** mixed LSS injection;
   - **E2b:** mixed LSS injection plus clean LSS samples in each batch.
5. Kaggle-compatible CPU inference notebooks with an empty-test-directory smoke test.
6. A frozen Perch v2 embedding extractor with a competition-trained BirdCLEF
   linear/MLP classification head for an independent pseudo-label teacher.

The first USS pseudo-label / Noisy Student implementation is included. Its
experiments have not yet been trained or leaderboard-evaluated.

## Repository layout

```text
data/                         # Competition data (not tracked by Git)
src/birdclef2026/             # Models, data loading, losses, and utilities
scripts/                      # Training, distillation, inference, and shell wrappers
outputs/                      # Local training artifacts (not tracked by Git)
requirements.txt              # Baseline training environment
requirements-perch.txt        # Perch ONNX extraction and distillation environment
requirements-inference.txt    # Optional inference acceleration dependencies
REPRODUCTION_PATH_2026.md     # Detailed staged reproduction plan
MODEL_VALIDATION_SUMMARY.md   # Local validation and Kaggle score log
```

## Data

Download the competition data from the
[BirdCLEF+ 2026 competition page](https://www.kaggle.com/competitions/birdclef-2026/overview)
and place it under `data/`. A typical local layout is:

```text
data/
├── train_audio/
├── train_soundscapes/
├── train.csv
├── train_soundscapes_labels.csv
├── taxonomy.csv
└── sample_submission.csv
```

Do not commit competition audio, checkpoints, or Kaggle-provided data to Git.
Please follow the competition rules and dataset license.

## Environment

Create a Python environment and install the baseline dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For Perch v2 ONNX embedding extraction and distillation, use:

```bash
pip install -r requirements-perch.txt
```

Training scripts support CUDA. Kaggle submission notebooks intentionally run on
CPU because the competition's hidden rerun environment may not provide a GPU.

## Reproduction workflow

The staged workflow and commands are documented in
[REPRODUCTION_PATH_2026.md](REPRODUCTION_PATH_2026.md). At a high level:

```bash
# 1. Train a baseline
bash scripts/run_sed_baseline_effv2s.sh

# 2. Extract Perch v2 embeddings (provide the local ONNX model path)
bash scripts/run_extract_perch_embeddings.sh \
  --perch-onnx models/perch_v2_no_dft.onnx

# 3. Distill Perch into the student and fine-tune it
bash scripts/run_perch_distillation.sh
bash scripts/run_perch_finetune.sh

# 4. Run LSS experiments
bash scripts/run_lss_injection.sh
bash scripts/run_lss_injection_e2b.sh

# 5. Generate conservative E2b teacher pseudo-labels, inspect them, then train USS-1
bash scripts/run_generate_uss_pseudolabels.sh
bash scripts/run_uss_noisy_student.sh
```

Review the shell scripts before execution and adjust paths, batch size, worker
count, and GPU-related options for your machine.

## Kaggle inference

Each packaged model output includes a dedicated inference notebook, for example:

```text
outputs/effv2s_lss_e2b/birdclef2026-effv2s_lss_e2b-inference.ipynb
```

Attach the entire corresponding output directory as a Kaggle Dataset. The
notebook writes the required file to:

```text
/kaggle/working/submission.csv
```

Before the hidden rerun, `test_soundscapes` may only contain a notice file. In
that case, the notebook intentionally uses three training soundscapes for a
format-only smoke test. It automatically uses official test audio when that
audio is populated in the hidden rerun.

## Results

Experiment settings, local Macro ROC-AUC, and Kaggle public/private leaderboard
results are maintained in [MODEL_VALIDATION_SUMMARY.md](MODEL_VALIDATION_SUMMARY.md).
These metrics use different data distributions and should be compared primarily
as relative experiment trends rather than as directly equivalent scores.

## Acknowledgements

Many thanks again to Nikita Babych for openly sharing detailed winning-solution
write-ups. They are the primary source of inspiration for this educational
reproduction.

## License and attribution

This repository contains independently written reproduction code. Please cite
and credit the original solution author when building on the ideas described in
the linked Kaggle write-ups.
