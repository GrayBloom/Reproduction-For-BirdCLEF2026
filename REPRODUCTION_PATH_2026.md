# BirdCLEF+ 2026 冠军方案复现路线

这份文档用于把 Nikita Babych 的 BirdCLEF+ 2026 冠军方案拆成可以逐步验证的实验。目标不是第一天就复刻最终十个模型，而是让每一个阶段都有独立的结果、日志和 checkpoint，这样出现问题时知道是哪一步造成的。

参考资料：

- [BirdCLEF+ 2026 冠军方案：Noisy Student Meets Distillation](https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati)
- [BirdCLEF+ 2025 冠军方案：Multi-Iterative Noisy Student](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n)
- [Perch 2.0 论文](https://arxiv.org/abs/2508.04665)
- [Perch v2 Kaggle Model](https://www.kaggle.com/models/google/bird-vocalization-classifier/tensorFlow2/perch_v2)
- [AudioProtoPNet 模型](https://huggingface.co/DBD-research-group/AudioProtoPNet-5-BirdSet-XCL)

## 0. 当前数据和硬件情况

数据目录：

```text
D:\RaceNew2026\BridCLEF\data
```

当前已检查到：

| 内容 | 数量/说明 |
|---|---:|
| `train_audio` | 35,549 个音频文件 |
| `train.csv` | 35,549 行 focal 音频元数据 |
| `train_soundscapes` | 10,658 个 soundscape 文件 |
| `train_soundscapes_labels.csv` | 1,478 行 5 秒标签 |
| `taxonomy.csv` | 234 个目标类别 |
| `sample_submission.csv` | 提交格式 |

当前本机是 RTX 3050 Laptop 4GB 显存。正式训练建议租用：

- RTX 4090 或 4090D，24GB 显存；
- Ubuntu 22.04；
- Python 3.10 或 3.11；
- 至少 64GB 内存；
- 至少 200GB 可写 SSD 空间；
- NVIDIA 驱动支持 CUDA 11.8 或更高版本。

24GB 显存可以支持较大的 batch、EfficientNetV2/RegNet/NFNet 和多模型实验，但仍然建议使用 mixed precision，不要同时把多个训练模型放进 GPU。

## 1. 整体复现顺序

```text
数据审计
  ↓
5 秒监督 SED baseline
  ↓
Perch v2 embedding distillation
  ↓
监督微调
  ↓
LSS domain injection
  ↓
第一轮 USS pseudo-label Noisy Student
  ↓
第二轮 USS pseudo-label Noisy Student
  ↓
Amphibia/Insecta specialist + genus specialist
  ↓
各模型独立后处理
  ↓
Fine-tuned ensemble + Perch native rank blending
```

每一步都要单独保存：

- 配置文件；
- 随机种子；
- train/validation split；
- checkpoint；
- validation prediction；
- 训练日志；
- 显存和训练耗时。

## 2. 阶段 A：数据审计和验证划分

### A1. Focal data

当前目录中：

```text
data/train_audio
data/train.csv
```

作为 focal data 使用。每条音频切成 5 秒，采样率统一为 32kHz，并进行 abs-max normalization。

`train.csv` 中主要需要使用：

- `filename`；
- `primary_label`；
- `secondary_labels`；
- `collection`。

### A2. LSS

LSS 是带标签的 soundscape。使用：

```text
data/train_soundscapes
data/train_soundscapes_labels.csv
```

每行表示一个 5 秒窗口。需要把 `primary_label` 中用分号分隔的多个类别转换成 multi-hot 标签。

### A3. USS

USS 是没有标签的 soundscape。第一版可以定义为：

```text
train_soundscapes 文件
减去已经出现在 train_soundscapes_labels.csv 中的文件
```

后续生成 pseudo-label 时，必须记录每个 USS 文件的来源和预测版本，不能覆盖旧版本。

### A4. 验证集

至少建立两种验证：

1. 普通 focal stratified split，用于快速检查代码；
2. Site-22 split，用于检查未见过地点的泛化；
3. Greedy species-coverage split，用于尽可能覆盖类别的验证。

2026 方案使用 Site-22 和 Greedy 两种 soundscape 验证，而不是只依赖 Public LB。我们复现时也应尽量把调参放在本地验证集上。

## 3. 阶段 B：5 秒监督 SED baseline

这是第一条必须跑通的基线，不加入蒸馏、伪标签和专家模型。

建议设置：

| 项目 | 初始值 |
|---|---:|
| 输入长度 | 5 秒 |
| 采样率 | 32kHz |
| Mel 输入 | 128 × 384 |
| `n_fft` | 2048 |
| `n_mels` | 128 |
| `f_min` / `f_max` | 0 / 16000 |
| Backbone | EfficientNet-B0 |
| Head | SED attention-pooling head |
| Loss | Cross Entropy / soft target CE |
| Optimizer | AdamW |
| Batch size | 32 起步，视显存调整 |
| AMP | 开启 |

SED head 的概念结构：

```text
Mel spectrogram
  → CNN feature map [B, C, H, T]
  → frequency pooling [B, C, T]
  → frame logits [B, T, classes]
  → attention pooling
  → clip logits [B, classes]
```

第一阶段只需要确认：

- 音频能正常读取；
- Mel 频谱尺寸正确；
- 模型可以 forward；
- loss 能下降；
- validation prediction 没有 NaN；
- 生成的提交文件列名正确。

## 4. 阶段 C：Perch v2 embedding distillation

2026 的核心新增步骤。

### C1. 生成 Teacher embedding

使用 Perch v2 对 focal 音频和 soundscape 5 秒窗口提取 embedding，保存为：

```text
cache/perch_embeddings/focal_*.npz
cache/perch_embeddings/lss_*.npz
cache/perch_embeddings/uss_*.npz
```

不要每个训练 epoch 都重新运行 Perch。embedding 应该提前缓存。

### C2. 训练学生 Backbone

使用一个线性 projection head，让 CNN 的 embedding 接近 Perch embedding：

```text
student_embedding = CNN(audio)
teacher_embedding = Perch(audio)
loss = 1 - cosine_similarity(student_embedding, teacher_embedding)
```

建议初始参数：

- 11 epochs；
- learning rate `5e-4`；
- AdamW；
- batch size 64；
- cosine/one-cycle scheduler；
- waveform MixUp `p=0.5`。

蒸馏完成后，保存 distilled backbone，再进入分类微调。

## 5. 阶段 D：监督微调和 LSS 注入

蒸馏阶段结束后关闭蒸馏，改用目标类别标签做 CE 微调。

初始参数：

- learning rate `2e-4`；
- 8–15 epochs；
- EfficientNet/RegNet 等不同模型可使用不同 epoch；
- Amphibia/Insecta specialist 使用约 40 epochs。

### LSS injector

每个 batch 中，一部分 focal 样本与随机 LSS 5 秒音频做 MixUp：

```text
focal audio + LSS audio
```

标签使用两者的逐元素最大值，但 LSS 标签总和限制为 `0.5`。

初始参数：

- LSS mixed ratio：`0.25–0.75`；
- 每个 batch 加入 2 个 clean LSS 样本；
- LSS label sum cap：`0.5`；
- LSS 和 pseudo-label 不注入同一个 focal 样本。

## 6. 阶段 E：Multi-Iterative Noisy Student

### 第一轮

使用当前最佳模型给 USS 生成伪标签：

```text
best supervised/KD model
  → USS inference
  → soft pseudo-labels
```

按照 soundscape 内类别最大概率之和进行 WeightedRandomSampler。

训练时，将 PL 注入不同的 focal 样本：

- PL injection ratio：约 `0.75`；
- PL label sum cap：约 `0.75`；
- 使用 power transform；
- `drop_path_rate=0.15`；
- 伪标签与 focal 音频做 waveform MixUp。

### 第二轮

使用第一轮 Student 重新预测 USS，再训练第二轮 Student。

2026 方案报告第二轮最好，第三轮反而下降，因此初期复现只做两轮：

```text
supervised/KD → PL iteration 1 → PL iteration 2
```

### 当前 USS-1 实现

当前代码将 USS 定义为 `train_soundscapes` 中未出现在
`train_soundscapes_labels.csv` 的音频。第一轮以 E2b checkpoint 为 teacher：

```bash
# 先生成完整 soft probability cache，并得到保守筛选后的 pseudo_labels.csv
DEVICE=cuda bash scripts/run_generate_uss_pseudolabels.sh

# 检查 cache/uss_e2b_teacher_v1/pseudo_label_summary.json 和类别计数后再训练
DEVICE=cuda bash scripts/run_uss_noisy_student.sh
```

伪标签生成会保留完整的 234 类 soft probability（`float16` NPZ），并根据
top-1 置信度、top-1/top-2 margin、以及单类别最大样本数得到可训练窗口。不要
跳过检查直接降低阈值：空伪标签说明阈值需校准，类别极度集中则说明需要提高阈值或
降低 `MAX_PER_CLASS`。

USS-1 默认训练参数与方案的第一轮设计对齐：

- PL injection ratio：`0.75`，label sum cap：`0.75`；
- LSS injection ratio：`0.25`，且与 PL 注入的 focal 样本互斥；
- 每 batch 追加 2 条 clean LSS；
- PL 使用 teacher top-3 soft target 的 power transform（默认 power `2.0`）；
- `drop_path_rate=0.15`；
- USS loader 按每个 soundscape 的累计 teacher confidence 做 weighted sampling。

USS-1 的 `pseudo_ratio=0.75` 首次实验未超过 E2b，因此先做两个只改变 PL 注入比例的
保守消融（其余默认参数保持一致）：

```bash
bash scripts/run_uss_noisy_student_pl025.sh  # output: outputs/effv2s_uss_ns1_pl025
bash scripts/run_uss_noisy_student_pl040.sh  # output: outputs/effv2s_uss_ns1_pl040
```

为了尝试更干净的 USS，不需要重复执行 teacher 推理。可以直接从已有全量候选表重筛：

```bash
# 默认生成 cache/uss_e2b_teacher_conf060_margin008
bash scripts/run_refilter_uss_pseudolabels.sh

# 使用该重筛结果训练 PL=0.25 的高精度版本；USS 按每个 soundscape 的
# per-class soft-label maximum 之和采样，避免重复叫声文件主导训练。
bash scripts/run_uss_noisy_student_pl025_conf060_margin008.sh
```

还可测试极高精度 PL 分支（`confidence >= 0.85`、`margin >= 0.15`）：

```bash
bash scripts/run_refilter_uss_pseudolabels_conf085_margin015.sh
bash scripts/run_uss_noisy_student_pl025_conf085_margin015_maxlabels.sh
```

### Perch-adapted BirdCLEF pseudo-label teacher

当前 `perch_v2_no_dft.onnx` 是推理模型，不能端到端反向传播。因此实现的是可复现且
更轻量的替代方式：冻结 Perch v2，提取 1536 维 embedding，再用 focal + LSS 的比赛标签
训练一个 234 类 BirdCLEF MLP/linear head。该 head 与 CNN teacher 特征来源不同，可用于
独立 USS PL 或 CNN–Perch 共识筛选。

```bash
# focal cache 已存在时只需提取一次 LSS cache
PERCH_ONNX=models/perch_v2_no_dft.onnx PROVIDER=CPUExecutionProvider \
  bash scripts/run_extract_perch_lss_embeddings.sh

# 训练冻结 Perch embedding 上的 BirdCLEF 分类头
DEVICE=cuda BATCH_SIZE=512 bash scripts/run_train_perch_embedding_classifier.sh

# 生成独立 Perch-adapted USS soft PL cache
PERCH_ONNX=models/perch_v2_no_dft.onnx PERCH_PROVIDER=CPUExecutionProvider DEVICE=cuda \
  bash scripts/run_generate_perch_classifier_pseudolabels.sh
```

该流程不是 Perch backbone 的端到端 fine-tuning。若未来获取可训练的 Perch TensorFlow/JAX
权重及完整训练图，再将其作为单独的更高成本实验实现。

### CNN–Perch agreement pseudo-labels

在 CNN USS-1 和 Perch-adapted head 分别生成完整 USS soft probability cache 后，可按
`filename + start_seconds` 对齐窗口。第一版只保留两个模型 top-1 类别相同，且双方满足
各自 confidence / margin 门槛的窗口；输出概率为二者的 50/50 soft blend。这样可降低
同一 CNN 路线自我迭代产生的确认偏差。

```bash
# 默认读取 cache/uss_ns2_teacher_v1 与 cache/uss_perch_birdclef_head_v1
bash scripts/run_build_cnn_perch_agreement_pseudolabels.sh

# 确认 pseudo_label_summary.json 的样本量和类别覆盖正常后，训练 CNN student
DEVICE=cuda BATCH_SIZE=32 NUM_WORKERS=8 \
  bash scripts/run_uss_noisy_student_cnn_perch_agreement.sh
```

### Perch-head-only PL → E2b/LSS-Clean CNN student

Perch-adapted head 的 standalone PB 已超过当前 CNN USS-1，因此先单独测试它作为 teacher，
而不与 CNN cache 做共识。CNN student 从 E2b/LSS-Clean checkpoint 初始化，保留 LSS
injector，并只将 USS PL 的来源替换为 Perch head。

```bash
DEVICE=cuda BATCH_SIZE=32 NUM_WORKERS=8 EPOCHS=12 \
  bash scripts/run_uss_noisy_student_perch_head_e2b_lssclean.sh
```

默认输出：`outputs/effv2s_lssclean_perchhead_pl025_maxlabels_v1`。

### Perch-only / agreement PL experiment matrix

在 E2b/LSS-Clean 不再单独优化后，后续实验固定区分 teacher 来源和 student 架构：

```bash
# 0. 仅在首次训练 Perch-head student 前执行；生成可复用 USS Perch embedding cache
PERCH_ONNX=models/perch_v2_no_dft.onnx PROVIDER=CUDAExecutionProvider \
  bash scripts/run_extract_perch_uss_embeddings.sh

# 1. Perch-only PL → E2b/LSS-Clean EfficientNetV2-S SED student
bash scripts/run_uss_noisy_student_perch_head_e2b_lssclean.sh

# 2. E2b-CNN + Perch 共识 PL → E2b/LSS-Clean EfficientNetV2-S SED student
#    前提：先以 E2b 生成 cache/uss_e2b_clean_teacher_v1
bash scripts/run_build_cnn_perch_agreement_e2b_lssclean.sh
bash scripts/run_uss_noisy_student_cnn_perch_agreement_e2b_lssclean.sh

# 3. Perch-only PL → Perch MLP head student
bash scripts/run_train_perch_head_perch_only_pl.sh

# 4. E2b-CNN + Perch 共识 PL → Perch MLP head student
bash scripts/run_train_perch_head_cnn_perch_agreement_pl.sh
```

Perch-head student 的 `pseudo_sampling_fraction=0.125` 表示期望约 12.5% 的 embedding
训练样本来自 USS soft PL；这不是 waveform PL injection ratio。因为 Perch-only 和尤其
agreement PL 都可能类别集中，先用低比例以防止其压制 focal + LSS 真标签。

## 7. 阶段 F：专家模型

### Amphibia/Insecta specialist

专门处理两栖类和昆虫类。2026 原方案使用了额外的 Xeno-Canto/iNaturalist 数据；作者报告的数据规模约为 41,127 个样本、1,903 个物种。

需要确认这些额外数据是否已在本地。当前 `data/train.csv` 中的竞赛数据不能自动等同于作者使用的完整 specialist 数据。

### Genus specialist

把 species 标签按照 genus 合并，训练 genus-level 模型，再将 genus 预测扩散回同 genus 的多个 species。

当前 `taxonomy.csv` 没有直接的 `genus` 列，因此实现前需要确定 genus 提取规则，不能简单把 `class_name` 当成 genus。

## 8. 阶段 G：后处理和最终融合

### Fine-tuned 模型后处理

按顺序实验：

1. LSS site prior；
2. per-file / per-window max boost；
3. 时间平滑；
4. genus/class taxonomy smoothing；
5. SED delta TTA。

### Perch native 后处理

使用与 fine-tuned 模型不同的时间窗口平滑和 taxonomy smoothing。

### 最终 Rank Blending

大致权重：

```text
fine-tuned ensemble：0.8
Perch v2 native：0.2
```

由于两个 pipeline 的概率尺度不同，先对每个类别列做 rank transform，再进行融合，而不是直接平均 raw probability。

## 9. 建议的实验记录表

每个实验至少记录：

```text
experiment_id
backbone
head
input_size
pretrained/distilled_from
seed
split
epochs
batch_size
learning_rate
LSS ratio
PL ratio
PL power
drop_path_rate
postprocessing
validation score
public/private score
checkpoint path
```

建议实验命名：

```text
e001_b0_supervised
e002_b0_perch_distill
e003_b0_kd_lss
e004_b0_kd_lss_pl1
e005_b0_kd_lss_pl2
e006_regnety032_kd_lss_pl2
```

## 10. 第一阶段完成标准

在开始伪标签以前，必须完成：

- 一个 5 秒 EfficientNet-B0 SED 模型可以训练；
- 单个 batch 可以 forward/backward；
- GPU 显存占用稳定；
- validation prediction 能保存为 `.npz`；
- 能生成符合 `sample_submission.csv` 的提交文件；
- 能画出某个 5 秒窗口的 Mel 频谱；
- 能查看模型对一个音频的 Top-K 预测。

只有这些都通过后，才进入 Perch distillation。否则直接上 Noisy Student 会很难定位错误。

## 11. 当前 baseline 代码和运行命令

代码结构：

```text
src/birdclef2026/config.py
src/birdclef2026/data.py
src/birdclef2026/model.py
src/birdclef2026/losses.py
src/birdclef2026/metrics.py
src/birdclef2026/train_sed_baseline.py
scripts/smoke_test_sed_baseline.py
scripts/run_sed_baseline.ps1
```

先做 CPU smoke test：

```bash
python scripts/smoke_test_sed_baseline.py
```

租用 4090/4090D 后，先用较保守的 batch size：

```bash
python -m src.birdclef2026.train_sed_baseline \
  --data-root /workspace/BirdCLEF/data \
  --output-dir /workspace/BirdCLEF/outputs/sed_baseline_b0 \
  --backbone tf_efficientnet_b0.ns_jft_in1k \
  --pretrained \
  --device cuda \
  --batch-size 16 \
  --num-workers 4 \
  --epochs 15
```

如果显存余量明显，再把 batch size 调到 32。训练输出包括：

- `best.pt`：最佳验证 checkpoint；
- `best_valid_predictions.npz`：验证预测；
- `history.json`：每 epoch 的 loss/AUC；
- `label_map.json`：类别顺序；
- `run_config.json`：本次实验配置。

当前 Windows 开发机的 CUDA 环境缺少 `nvrtc-builtins64_118.dll`，所以 smoke test 固定使用 CPU 验证代码逻辑；正式训练应在租用的 Linux CUDA 环境执行。

Linux 服务器也可以直接使用启动脚本：

```bash
chmod +x scripts/run_sed_baseline.sh
bash scripts/run_sed_baseline.sh --pretrained --batch-size 16 --num-workers 4
```

也可以直接运行固定 Backbone 的脚本：

```bash
bash scripts/run_sed_baseline_b0.sh
bash scripts/run_sed_baseline_b3.sh
bash scripts/run_sed_baseline_effv2s.sh
bash scripts/run_sed_baseline_convnext_tiny.sh
```

默认输出目录分别为：

```text
outputs/sed_baseline_b0
outputs/sed_baseline_b3
outputs/sed_baseline_effv2s
outputs/sed_baseline_convnext_tiny
```

如果需要覆盖默认参数，可以使用环境变量，例如：

```bash
BATCH_SIZE=16 EPOCHS=10 bash scripts/run_sed_baseline_effv2s.sh
```

## 12. Perch distillation 启动脚本

先安装 Perch 相关依赖，并准备 Perch v2 ONNX 文件：

```bash
pip install -r requirements-perch-distill.txt
```

提取 focal audio 的 Perch embedding：

```bash
bash scripts/run_extract_perch_embeddings.sh \
  --perch-onnx /workspace/BirdCLEF/models/perch_v2.onnx \
  --batch-size 8
```

检查 embedding cache：

```bash
bash scripts/run_inspect_perch_embedding_cache.sh
```

先执行小规模 GPU smoke：

```bash
bash scripts/run_perch_distillation_smoke.sh
```

正式 distillation 训练使用 GPU：

```bash
bash scripts/run_perch_distillation.sh \
  --teacher-embeddings /workspace/BirdCLEF/cache/perch_focal_embeddings.npz \
  --device cuda \
  --batch-size 32
```

这里的 `--device cuda` 只用于训练阶段。Kaggle 提交 notebook 仍然固定使用 CPU，并不会调用这个训练脚本。

## 13. Perch 后的 234 类分类微调

Distillation 完成后，`best_distill.pt` 只包含对齐后的 Student 表征，不能直接提交。使用下面脚本加载 Student Backbone、重建 SED 分类头，并用 focal audio 监督微调：

```bash
bash scripts/run_perch_finetune.sh \
  --distill-checkpoint /workspace/BirdCLEF/outputs/effv2s_perch_distill/best_distill.pt \
  --device cuda \
  --epochs 12 \
  --batch-size 16
```

输出的 `outputs/effv2s_perch_finetune/best.pt` 与 baseline checkpoint 结构一致，可以复用单模型 Kaggle 推理脚本。

## 14. E2a LSS injection

E2a 从 Perch fine-tune 的 `best.pt` 初始化，对 25% focal 样本注入精确带标签的 LSS 5 秒窗口：

```bash
bash scripts/run_lss_injection_smoke.sh
```

Smoke 成功后执行完整训练：

```bash
bash scripts/run_lss_injection.sh \
  --finetune-checkpoint /workspace/BirdCLEF/outputs/effv2s_perch_finetune/best.pt \
  --device cuda \
  --epochs 10 \
  --batch-size 16
```

E2a 默认参数：

```text
LSS ratio = 0.25
LSS waveform lambda = 0.5
LSS label sum cap = 0.5
clean LSS per batch = 0
USS pseudo labels = disabled
```

## 15. E2b LSS injection + clean LSS

E2b 与 E2a 从相同的 Perch fine-tune checkpoint 开始，只增加每个 batch 2 个不混合的 clean LSS 窗口：

```bash
bash scripts/run_lss_injection_e2b_smoke.sh
```

GPU 完整训练：

```bash
bash scripts/run_lss_injection_e2b.sh
```

默认输出目录：

```text
outputs/effv2s_lss_e2b
```
