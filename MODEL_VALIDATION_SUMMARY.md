# BirdCLEF2026 SED Baseline Validation Summary

记录日期：2026-08-31

## 当前验证设置

- 数据：focal audio
- 划分：按 `primary_label` 分层的 90/10 holdout
- 随机种子：2026
- 类别数：234
- 指标：Macro ROC-AUC
- 输入：5 秒 Log-Mel
- 训练轮数：15 epochs

## 结果

| 模型 | Backbone | ImageNet pretrained | Batch size | 最佳 epoch | 最佳验证 Macro ROC-AUC | 最后 epoch Macro ROC-AUC | LB | PB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | `tf_efficientnet_b0.ns_jft_in1k` | 否 | 16 | 未保留 | 0.925109 | 未保留 | **0.71450** | **0.73099** |
| B3 | `tf_efficientnet_b3.ns_jft_in1k` | 是 | 16 | 14 | 0.928051 | 0.927542 | **0.75029** | **0.73937** |
| EfficientNetV2-S | `tf_efficientnetv2_s.in21k_ft_in1k` | 是 | 8 | 15 | 0.939134 | 0.939134 | **0.77876** | **0.77178** |
| EfficientNetV2-S + Perch distill → fine-tune | `tf_efficientnetv2_s.in21k_ft_in1k` | ImageNet + Perch | 16 | 12 | **0.948410** | 0.946069 | **0.79002** | **0.77723** |
| Perch v2 embedding + BirdCLEF MLP head | Frozen Perch v2 1536-D embedding + MLP | Perch v2 + BirdCLEF focal/LSS head | 512 | 16 | **0.961651** | 0.961552 | **0.87027** | **0.87942** |
| Perch head student (Perch-only PL 0.125) | Frozen Perch v2 1536-D embedding + MLP | Perch v2 + focal/LSS + Perch PL | 512 | 9 | 0.960049 | 0.959784 | **0.86596** | **0.87921** |
| Perch head student (CNN-Perch agreement PL 0.125) | Frozen Perch v2 1536-D embedding + MLP | Perch v2 + focal/LSS + agreement PL | 512 | 2 | 0.960369 | 0.959616 | **0.86525** | **0.86977** |
| EfficientNetV2-S + Perch fine-tune + LSS injection (E2a) | `tf_efficientnetv2_s.in21k_ft_in1k` | ImageNet + Perch | 16 | 2 | 0.942567 | 0.940749 | **0.83394** | **0.82994** |
| EfficientNetV2-S + Perch fine-tune + LSS injection (E2b) | `tf_efficientnetv2_s.in21k_ft_in1k` | ImageNet + Perch | 16 | 6 | 0.943681 | 0.941940 | **0.86574** | **0.86728** |
| EfficientNetV2-S + USS-1 Noisy Student | `tf_efficientnetv2_s.in21k_ft_in1k` | ImageNet + Perch + E2b teacher | 16 | 8 | 0.936169 | 0.936114 | **0.84643** | **0.84549** |
| EfficientNetV2-S + USS-1 Noisy Student (PL ratio 0.25) | `tf_efficientnetv2_s.in21k_ft_in1k` | ImageNet + Perch + E2b teacher | 16 | 10 | 0.945037 | 0.943299 | **0.86539** | **0.86513** |
| EfficientNetV2-S + USS-1 Noisy Student (PL ratio 0.40; observed 0.375) | `tf_efficientnetv2_s.in21k_ft_in1k` | ImageNet + Perch + E2b teacher | 16 | 10 | 0.942293 | 0.937160 | **0.86879** | **0.86403** |
| EfficientNetV2-S + USS-1 (PL 0.25, conf 0.60 / margin 0.08, max-label-sum) | `tf_efficientnetv2_s.in21k_ft_in1k` | ImageNet + Perch + E2b teacher | 32 | 12 | 0.943372 | 0.943372 | **0.87385** | **0.87688** |
| EfficientNetV2-S + USS-1 (PL 0.25, conf 0.75 / margin 0.12, max-label-sum) | `tf_efficientnetv2_s.in21k_ft_in1k` | ImageNet + Perch + E2b teacher | 32 | 1 | **0.945475** | 0.942805 | **0.86973** | **0.86634** |
| EfficientNetV2-S + USS-1 (PL 0.25, conf 0.85 / margin 0.15, max-label-sum) | `tf_efficientnetv2_s.in21k_ft_in1k` | ImageNet + Perch + E2b teacher | 32 | 1 | 0.945179 | 0.941928 | **0.86935** | **0.86673** |
| EfficientNetV2-S + USS-2 (PL 0.25, conf 0.60 / margin 0.08, max-label-sum) | `tf_efficientnetv2_s.in21k_ft_in1k` | ImageNet + Perch + USS-1 teacher | 32 | 1 | 0.943529 | 0.942750 | **0.86559** | **0.86903** |
| EfficientNetV2-S + E2b init + Perch-head PL (0.25) | `tf_efficientnetv2_s.in21k_ft_in1k` | ImageNet + Perch + LSS-Clean + Perch head PL | 32 | 4 | 0.944162 | 0.944062 | **0.87019** | **0.87033** |
| EfficientNetV2-S + E2b init + CNN-Perch agreement PL (0.125) | `tf_efficientnetv2_s.in21k_ft_in1k` | ImageNet + Perch + LSS-Clean + agreement PL | 32 | 1 | 0.945604 | 0.941582 | **0.87285** | **0.86536** |
| ConvNeXt-Tiny | `convnext_tiny.in12k_ft_in1k` | 是 | 8 | 14 | 0.834582 | 0.833329 | **0.63196** | **0.62828** |

## 注意事项

1. B0 的结果来自之前已生成的 run report；当前本地 `outputs/sed_baseline_b0` 目录已经不在 `outputs` 根目录中，因此最佳 epoch 和 loss 暂时无法重新读取。
2. B0 使用了 `pretrained=false`，其他三个模型使用了 ImageNet pretrained，因此当前分数不是完全公平的 Backbone 对比。
3. 如果要进行公平比较，应重新运行 B0：

```bash
bash scripts/run_sed_baseline_b0.sh
```

## 当前排序

```text
Perch v2 embedding + BirdCLEF MLP head  0.961651
Perch head student (CNN-Perch agreement PL 0.125)  0.960369
Perch head student (Perch-only PL 0.125)  0.960049
EfficientNetV2-S + Perch distill → fine-tune  0.948410
EfficientNetV2-S + E2b init + CNN-Perch agreement PL (0.125)  0.945604
EfficientNetV2-S + USS-1 (PL 0.25, conf 0.75)  0.945475
EfficientNetV2-S + USS-1 (PL 0.25, conf 0.85)  0.945179
EfficientNetV2-S + USS-1 Noisy Student (PL ratio 0.25)  0.945037
EfficientNetV2-S + E2b init + Perch-head PL (0.25)  0.944162
EfficientNetV2-S + Perch fine-tune + LSS injection (E2b)  0.943681
EfficientNetV2-S + USS-2 (PL 0.25, conf 0.60)  0.943529
EfficientNetV2-S + USS-1 (PL 0.25, conf 0.60)  0.943372
EfficientNetV2-S + Perch fine-tune + LSS injection (E2a)  0.942567
EfficientNetV2-S + USS-1 Noisy Student (PL ratio 0.40)  0.942293
EfficientNetV2-S  0.939134
EfficientNetV2-S + USS-1 Noisy Student  0.936169
EfficientNet-B3   0.928051
EfficientNet-B0   0.925109  # 但没有使用 pretrained
ConvNeXt-Tiny     0.834582
```

## 线上评测记录

当前线上结果：

```text
B0：LB 0.71450，PB 0.73099
B3：LB 0.75029，PB 0.73937
EfficientNetV2-S：LB 0.77876，PB 0.77178
EfficientNetV2-S + Perch distill → fine-tune：LB 0.79002，PB 0.77723
Perch v2 embedding + BirdCLEF MLP head：LB 0.87027，PB 0.87942
Perch head student（Perch-only PL 0.125）：LB 0.86596，PB 0.87921
Perch head student（CNN-Perch agreement PL 0.125）：LB 0.86525，PB 0.86977
EfficientNetV2-S + Perch fine-tune + LSS injection (E2a)：LB 0.83394，PB 0.82994
EfficientNetV2-S + Perch fine-tune + LSS injection (E2b)：LB 0.86574，PB 0.86728
EfficientNetV2-S + USS-1 Noisy Student：LB 0.84643，PB 0.84549
EfficientNetV2-S + USS-1 Noisy Student（PL ratio 0.25）：LB 0.86539，PB 0.86513
EfficientNetV2-S + USS-1 Noisy Student（PL ratio 0.40，实际 0.375）：LB 0.86879，PB 0.86403
EfficientNetV2-S + USS-1（PL 0.25，conf 0.60 / margin 0.08，max-label-sum）：LB 0.87385，PB 0.87688
EfficientNetV2-S + USS-1（PL 0.25，conf 0.75 / margin 0.12，max-label-sum）：LB 0.86973，PB 0.86634
EfficientNetV2-S + USS-1（PL 0.25，conf 0.85 / margin 0.15，max-label-sum）：LB 0.86935，PB 0.86673
EfficientNetV2-S + USS-2（PL 0.25，conf 0.60 / margin 0.08，max-label-sum）：LB 0.86559，PB 0.86903
EfficientNetV2-S + E2b init + Perch-head PL（0.25）：LB 0.87019，PB 0.87033
EfficientNetV2-S + E2b init + CNN-Perch agreement PL（0.125）：LB 0.87285，PB 0.86536
ConvNeXt-Tiny：LB 0.63196，PB 0.62828
```

本地 Macro ROC-AUC 与 Kaggle LB/PB 使用的评测数据和推理流程不同，因此不能直接比较数值大小。当前可以比较的是模型之间的相对趋势：B3 的线上结果优于 B0，且 B3 的 PB 相比 LB 下降较小。

## Perch distillation 阶段结论

与普通 EfficientNetV2-S baseline 相比：

```text
本地最佳验证 AUC：0.939134 → 0.948410（+0.009276）
LB：0.77876 → 0.79002（+0.01126）
PB：0.77178 → 0.77723（+0.00545）
```

最佳 checkpoint 来自第 12 epoch，对应：

```text
train loss：1.643031
valid loss：2.242918
valid Macro ROC-AUC：0.948410
```

## LSS injection E2a 阶段结论

E2a 从 Perch fine-tune 的最佳权重继续训练，训练时以约 25% 的比例注入 LSS，
波形混合系数为 0.5；本地验证仍只使用原始 focal holdout。

```text
本地最佳验证 AUC：0.948410 → 0.942567（-0.005843）
LB：0.79002 → 0.83394（+0.04392）
PB：0.77723 → 0.82994（+0.05271）
```

最佳 checkpoint 来自第 2 epoch，对应：

```text
train loss：2.522226
valid loss：2.442009
valid Macro ROC-AUC：0.942567
```

## LSS injection E2b 阶段结论

E2b 与 E2a 使用相同的 LSS 注入比例（25%）和波形混合系数（0.5），额外在每个
focal batch 附加 2 条未混合的干净 LSS 样本。

```text
E2a → E2b 本地最佳验证 AUC：0.942567 → 0.943681（+0.001114）
E2a → E2b LB：0.83394 → 0.86574（+0.03180）
E2a → E2b PB：0.82994 → 0.86728（+0.03734）
```

最佳 checkpoint 来自第 6 epoch，对应：

```text
train loss：2.152641
valid loss：2.503342
valid Macro ROC-AUC：0.943681
```

注：当前 `outputs` 中没有独立的 E3b 训练目录；上述分数按现有权重目录
`effv2s_lss_e2b` 记录为 E2b。

## USS-1 Noisy Student 阶段结论

USS-1 从 E2b checkpoint 初始化，使用 24,483 个高置信 USS pseudo-label windows，
并采用 75% 的 PL 注入、25% 的互斥 LSS 注入、每 batch 2 条 clean LSS、top-3 soft
target power transform 和 `drop_path_rate=0.15`。

```text
E2b → USS-1 本地最佳验证 AUC：0.943681 → 0.936169（-0.007512）
E2b → USS-1 LB：0.86574 → 0.84643（-0.01931）
E2b → USS-1 PB：0.86728 → 0.84549（-0.02179）
```

最佳 checkpoint 来自第 8 epoch，对应：

```text
train loss：2.982227
valid loss：2.182157
valid Macro ROC-AUC：0.936169
```

这说明原始 USS-1 配方尚未超过 E2b；后续通过收紧伪标签筛选、降低 PL 注入强度并采用
max-label-sum sampling 解决这一问题。

## USS-1 PL injection ratio 消融

在相同的 E2b teacher、USS pseudo-label cache、LSS 配方和训练轮数下，仅调整 PL
注入比例。`batch_size=16` 时，配置为 0.40 的比例会按样本数四舍五入为 6/16，故实际
观测比例为 0.375。

| PL ratio（配置 / 实际） | 最佳本地 AUC | LB | PB | 相对 E2b PB |
|---|---:|---:|---:|---:|
| 0.25 / 0.25 | **0.945037** | 0.86539 | 0.86513 | -0.00215 |
| 0.40 / 0.375 | 0.942293 | **0.86879** | 0.86403 | -0.00325 |

0.25 显著修复了原始 0.75 PL 版本的本地验证退化，并且 PB 已接近 E2b；0.40 取得目前
最高 LB，但 PB 仍低于 E2b。因此当前最稳健的单模型仍是 E2b，后续 USS 训练优先围绕
0.25 附近继续调节伪标签质量、标签权重或学习率。

## USS-1 strict pseudo-label + max-label-sum sampling 消融

三版均使用 `PL ratio=0.25`、`LSS ratio=0.25`、每 batch 2 条 clean LSS、batch size 32、
top-3 soft target power=2 和 per-file max-label-sum sampling。用户提供的分数顺序为
private / public，以下表格已按本文件约定转换为 PB / LB。

| PL confidence / margin | 接受 USS 窗口 | 最佳本地 AUC | LB | PB | 相对 E2b PB |
|---|---:|---:|---:|---:|---:|
| 0.60 / 0.08 | 19,733 | 0.943372 | 0.87385 | **0.87688** | **+0.00960** |
| 0.75 / 0.12 | 13,187 | **0.945475** | 0.86973 | 0.86634 | -0.00094 |
| 0.85 / 0.15 | 8,648 | 0.945179 | 0.86935 | 0.86673 | -0.00055 |

结论：`confidence=0.60 / margin=0.08` 与 max-label-sum sampling 的组合取得当前最高的
LB 和 PB，显著超过 E2b。继续收紧到 0.75 或 0.85 虽提高 focal 本地 AUC，却降低 PB，
说明该比赛的最佳点需要保留一定数量的测试域伪标签，不能只追求最高置信度。

## USS-2 第二轮自训练

USS-2 以最佳 USS-1（`conf=0.60 / margin=0.08 / max-label-sum`）为 teacher，重新生成
USS soft PL 后使用相同的 `PL ratio=0.25`、`LSS ratio=0.25` 和 max-label-sum sampling
训练。用户确认线上输入顺序为 private / public，故记录为 PB=0.86903、LB=0.86559。

```text
USS-1 → USS-2 本地最佳验证 AUC：0.943372 → 0.943529（+0.000157）
USS-1 → USS-2 LB：0.87385 → 0.86559（-0.00826）
USS-1 → USS-2 PB：0.87688 → 0.86903（-0.00785）
```

最佳 checkpoint 来自第 1 epoch，对应：

```text
train loss：2.548344
valid loss：1.817666
valid Macro ROC-AUC：0.943529
```

结论：第二轮 self-training 在本项目中没有超过 USS-1，说明冠军方案的“两轮最佳”并非可
直接迁移的固定规律。当前不要继续做 USS-3；保留 USS-1 为主模型，将后续算力投入 Perch
standalone、CNN–Perch 共识 PL 和 rank ensemble。

## Perch v2 embedding + BirdCLEF MLP head

该分支冻结 Perch v2 ONNX embedding extractor，仅在比赛 focal + LSS 标签上训练一个
234 类 MLP head；因此它与 EfficientNetV2-S CNN 路线具有较强的模型结构与表征多样性。

```text
最佳本地验证 AUC：0.961651（epoch 16）
最后 epoch AUC：0.961552
LB：0.87027
PB：0.87942
```

相对当前最佳 CNN USS-1（`conf=0.60 / margin=0.08 / max-label-sum`）：

```text
LB：0.87385 → 0.87027（-0.00358）
PB：0.87688 → 0.87942（+0.00254）
```

结论：Perch-adapted head 是当前 PB 最高的 standalone 模型，且与 CNN 的 public/private
表现不同，确认它值得同时用于 CNN–Perch 共识 PL 与最终 rank ensemble。

## Perch-only PL cross-teacher experiments

用户提供的下列线上分数顺序均为 PB / LB，已转换为本文件的 LB / PB 列顺序。

| 实验 | 最佳本地 AUC | LB | PB | 结论 |
|---|---:|---:|---:|---|
| Perch-only PL → E2b/LSS-Clean CNN student | 0.944162 | 0.87019 | 0.87033 | 相比 E2b 提升，但低于最佳 CNN USS-1。 |
| CNN-Perch agreement PL → E2b/LSS-Clean CNN student | **0.945604** | **0.87285** | 0.86536 | LB 上升，但 PB 下降；严格共识覆盖过窄。 |
| Perch-only PL → Perch head student | 0.960049 | 0.86596 | 0.87921 | 未超过原始 Perch head，纯 Perch self-training 不继续迭代。 |
| CNN-Perch agreement PL → Perch head student | 0.960369 | 0.86525 | 0.86977 | 相比原始 Perch head 明显下降，不继续迭代。 |

Perch-only PL 对 CNN student 有正向迁移（E2b PB 0.86728 → 0.87033），说明 Perch 提供的
USS 信号具有独立价值；但 Perch head 自训练没有超过原始 Perch head（PB 0.87942），后续
不再继续 Perch head student 的 PL 迭代。CNN–Perch strict agreement PL 虽提升 CNN 的 LB，
但 PB 低于 E2b 与 Perch-only PL；当前共识规则过于窄，不作为主训练路线。
