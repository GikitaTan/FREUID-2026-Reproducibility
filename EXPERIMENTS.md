# 实验日志

只记录正式大实验；数据未提交或未记录时留空。

---

## 数据增强定义

- `weak`（RGB 训练）：`Resize((image_size, image_size), bilinear)`；`ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02)`；`ToTensor()`；`Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))`。
- `strong`（RGB 训练）：`RandomResizedCrop((image_size, image_size), scale=(0.78, 1.0), ratio=(0.9, 1.1), bilinear)`；`RandomApply(RandomAffine(degrees=3, translate=(0.025, 0.025), scale=(0.95, 1.05), shear=2, fill=255), p=0.35)`；`RandomPerspective(distortion_scale=0.08, p=0.25, fill=255)`；`RandomApply(ColorJitter(brightness=0.35, contrast=0.35, saturation=0.2, hue=0.04), p=0.8)`；`RandomApply(RandomAutocontrast(), p=0.25)`；`RandomApply(RandomAdjustSharpness(1.8), p=0.25)`；`RandomApply(GaussianBlur(kernel_size=3), p=0.15)`；`RandomGrayscale(p=0.08)`；`ToTensor()`；`Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))`。
- RGB 验证/推理：不使用随机增强；只做 `Resize((image_size, image_size), bilinear)`、`ToTensor()`、ImageNet Normalize。
- 缓存特征输入：不走 RGB `weak/strong`；按各自缓存/模型管线 resize 或插值后做对应归一化。

---

## E001 - ConvNeXt-Tiny baseline v1

- 实验编号：E001
- 日期：2026-06-09
- run：`outputs/runs/baseline_v1/`
- 模型：`convnext_tiny.fb_in1k`，ImageNet-1K 预训练
- 输入尺寸：224 x 224
- loss：BCEWithLogitsLoss
- optimizer：AdamW
- learning rate：1e-4，CosineAnnealingLR
- batch size：32
- augmentation：`weak`。训练端固定 bilinear resize 到 224 x 224，轻度 `ColorJitter(0.1, 0.1, 0.05, 0.02)`，再 `ToTensor` + ImageNet Normalize；验证/推理只 resize + normalize。
- validation split：
  - seed=42
  - 按 `type x label` 分层
  - train 55,481 / validation 13,871
- epochs：20
- local metric（best epoch 4）：
  - validation loss：0.0017609
  - AUC：0.9999967
  - AuDET：0.0000033
  - APCER@1%BPCER：0.0001704
  - FREUID：约 0.0000868
  - BPCER：0.0087489
- public LB 分数：0.21614
- submission：`outputs/runs/baseline_v1/predictions/submission.csv`
- 结论：随机分层验证几乎完美，但 public LB 明显较差，说明随机验证集对泛化能力估计过乐观。

---

## E002 - type leave-one-out 五折与均值集成

- 实验编号：E002
- 日期：2026-06-10
- run：`outputs/runs/type_5fold_steps_v2_fold*/`
- 模型：ConvNeXt-Tiny，ImageNet-1K 预训练
- 输入尺寸：224 x 224
- loss：BCEWithLogitsLoss
- optimizer：AdamW
- learning rate：constant 1e-4
- batch size：64
- augmentation：`weak`。训练端固定 bilinear resize 到 224 x 224，轻度 `ColorJitter(0.1, 0.1, 0.05, 0.02)`，再 `ToTensor` + ImageNet Normalize；验证/推理只 resize + normalize。
- validation split：五折 leave-one-type-out，每折完整留出一个 `type`
- 训练：每折 3000 optimizer steps，每 100 steps 完整验证
- local metric（各折最佳 FREUID）：
  - BENIN/DL：0.321716，step 2800
  - EGYPT/DL：0.284835，step 2100
  - GUINEA/DL：0.011886，step 2400
  - MAURITIUS/ID：0.000374，step 300
  - MOZAMBIQUE/DL：0.376670，step 400
  - macro FREUID：0.199096
  - fold std：0.160286
- public LB 分数：best checkpoint mean 0.21050
- submission：
  - best：`outputs/cv/type_5fold_steps_v2/submission_best_mean.csv`
  - last：`outputs/cv/type_5fold_steps_v2/submission_last_mean.csv`
  - 142,818 行；private 134,997 行填 0
- 结论：跨证件类型泛化差异很大，GUINEA/MAURITIUS 相对容易，MOZAMBIQUE 最难；五折均值集成较 baseline 有小幅提升。

---

## E003 - 224px 五折续训至 9000 steps

- 实验编号：E003
- 日期：2026-06-11
- 状态：完成
- run：沿用 `outputs/runs/type_5fold_steps_v2_fold*/`
- 模型：ConvNeXt-Tiny，ImageNet-1K 预训练
- 输入尺寸：224 x 224
- loss：BCEWithLogitsLoss
- optimizer：AdamW
- learning rate：constant 1e-4
- batch size：64
- augmentation：`weak`。训练端固定 bilinear resize 到 224 x 224，轻度 `ColorJitter(0.1, 0.1, 0.05, 0.02)`，再 `ToTensor` + ImageNet Normalize；验证/推理只 resize + normalize。
- validation split：按 `type` leave-one-type-out 五折
- 训练计划：从各折 step 3000 的 `last.pt` 恢复，新增 6000 steps，总计到 step 9000，每 100 steps 完整验证
- 故障修复：Windows `WinError 1455` 后，将 DataLoader 从 4 个 persistent workers 改回 2 个 non-persistent workers
- local metric：
  - BENIN best：step 4600，FREUID 0.284257
  - EGYPT best：step 2100，FREUID 0.284835
  - GUINEA best：step 2400，FREUID 0.011886
  - MAURITIUS best：step 6000，FREUID 0.000312
  - MOZAMBIQUE best：step 6900，FREUID 0.258397
  - best macro FREUID：约 0.167937
  - step 9000 last macro FREUID：约 0.333657
- public LB 分数：
  - 原 3000-step best mean：0.21050
  - 续训后 9000-step best mean：0.23429
- submission：
  - `outputs/cv/type_5fold_steps_v2/submission_best_mean.csv`
  - `outputs/cv/type_5fold_steps_v2/submission_last_mean.csv`
- 结论：续训改善了部分 fold 的本地 best，但 public LB 变差；长时间 constant lr 训练存在明显过拟合，后期 fold 间预测相关性上升、多样性下降。

---

## E004 - TruFor 冻结主体 + 图像级分类头

- 实验编号：E004
- 日期：2026-06-15
- run：`outputs/trufor_head/`
- 模型：冻结 TruFor 主体，仅训练官方 `8 -> 128 -> 1` 图像级分类头
- 输入尺寸：384 x 384
- loss：BCEWithLogitsLoss
- optimizer：AdamW
- learning rate：1e-3
- batch size：1024（缓存特征训练）
- augmentation：无 RGB 随机增强。先离线/预计算 TruFor 图像级特征，再在缓存特征上训练分类头。
- validation split：seed=42，90%/10% label 分层单次划分，不使用五折
- 选模指标：最小 APCER@1%BPCER；并列时最小 AuDET
- 指标输入：FP32 raw logits
- best epoch：15
- local metric：
  - APCER@1%BPCER：0.928450
  - BPCER：0.009998
  - AuDET：0.357139
- public LB 分数：
- 输出：
  - `outputs/trufor_head/best_head.pt`
  - `outputs/trufor_head/public_scores.csv`
  - `outputs/trufor_head/submission.csv`
- 结论：冻结 TruFor 的 8 维图像级统计特征对 FREUID 攻击类别尾部排序能力有限，严格低 BPCER 工作点表现较弱。

---

## E005 - EdgeDoc / EdgeNeXt_xx_small baseline v1

- 实验编号：E005
- 日期：2026-06-16
- run：`outputs/edgedoc/`
- 模型：EdgeDoc 特征管线 + `edgenext_xx_small`
- 输入尺寸：512 x 512
- loss：BCEWithLogitsLoss
- optimizer：AdamW
- learning rate：3e-4，CosineAnnealingLR
- weight decay：5e-4
- batch size：8
- augmentation：无随机增强。原图按 bilinear resize 到 512 x 512，缩放到 `[0, 1]`，再用 ImageNet mean/std 归一化后输入 EdgeNeXt。
- validation split：
  - seed=42
  - validation_fraction=0.2
  - train 55,481 / validation 13,871
- epochs：20
- local metric（best epoch 17）：
  - validation loss：0.3187678
  - AUC：0.9160839
  - AuDET：0.0839161
  - APCER@1%BPCER：0.2749574
  - FREUID：0.1905562
  - BPCER：0.0099988
- public LB 分数：0.24939
- submission：`outputs/edgedoc/submission.csv`
- 结论：该 EdgeDoc/EdgeNeXt 设置明显弱于 ConvNeXt RGB baseline
- 可能是由于xx_small参数量太小的问题，待后续实验

---

## E006 - ConvNeXt 输入绿色通道 + Noiseprint++

- 实验编号：E006
- 日期：2026-06-17
- run：`outputs/runs/convnext_green_noise_v1/`
- 模型：`convnext_tiny.fb_in1k`，ImageNet-1K 预训练
- 输入尺寸：224 x 224
- 输入模式：2 通道，RGB 图像绿色通道 + Noiseprint++ 输出
- loss：BCEWithLogitsLoss
- optimizer：AdamW
- learning rate：1e-4，CosineAnnealingLR
- batch size：32
- augmentation：缓存特征输入，无 RGB `weak/strong`。使用 EdgeDoc cache 中的 `[green, Noiseprint++]` 2 通道特征；必要时 bilinear 插值到 224 x 224，再按 mean `(0.5, 0.0)`、std `(0.25, 1.0)` 归一化。
- validation split：
  - seed=42
  - 按 `type x label` 分层
  - train 55,481 / validation 13,871
- epochs：20
- local metric（best epoch 9 起多轮达到 0）：
  - validation loss：0.0003203（epoch 9）
  - AUC：1.000000
  - AuDET：0.000000
  - APCER@1%BPCER：0.000000
  - FREUID：0.000000
  - BPCER：0.000000
- public LB 分数：0.27631
- submission：`outputs/runs/convnext_green_noise_v1/predictions/submission.csv`
- 结论：本地随机验证达到满分但 public LB 明显恶化，说明 Noiseprint++ 相关输入更容易放大数据 shortcut 或验证泄漏式规律，不适合作为当前单模型方向。

---

## E007 - ConvNeXt-Tiny 224 strong augmentation baseline

- 实验编号：E007
- 日期：2026-06-18
- run：`outputs/runs/convnext_rgb_strong_aug_v1/`
- config：`configs/convnext_rgb_strong_aug.yaml`
- 模型：`convnext_tiny.fb_in1k`，ImageNet-1K 预训练
- 输入尺寸：224 x 224
- loss：BCEWithLogitsLoss
- optimizer：AdamW
- learning rate：1e-4，CosineAnnealingLR
- batch size：32
- augmentation：`strong`。训练端使用随机缩放裁剪、轻仿射、轻透视、强 ColorJitter、自动对比度、锐化、GaussianBlur、随机灰度，再 `ToTensor` + ImageNet Normalize；验证/推理只 resize 到 224 x 224 + normalize。
- validation split：
  - seed=42
  - 按默认 stratified split
  - train 55,481 / validation 13,871
- epochs：20
- 总训练时间：约 6,893.5 秒（约 114.9 分钟）
- local metric（best epoch 16）：
  - validation loss：0.0037756
  - AUC：0.9999846
  - AuDET：0.0000154
  - APCER@1%BPCER：0.0003407
  - FREUID：0.0001781
  - BPCER：0.0083740
- public LB 分数：0.19044
- submission：`outputs/runs/convnext_rgb_strong_aug_v1/predictions/submission.csv`
- submission 校验：142,818 行；ID 顺序与 sample 一致；NaN 0；越界 0；public 7,821 行预测；private 134,997 行填 0
- 结论：publib LB 分数有改善，说明数据增强能解决模型利用shortcut的问题

---

## E008 - ConvNeXt-Tiny 512 strong augmentation baseline

- 实验编号：E008
- 日期：2026-06-18
- run：`outputs/runs/convnext_rgb_512_strong_aug_v1/`
- config：`configs/convnext_rgb_512_strong_aug.yaml`
- 模型：`convnext_tiny.fb_in1k`，ImageNet-1K 预训练
- 输入尺寸：512 x 512
- loss：BCEWithLogitsLoss
- optimizer：AdamW
- learning rate：1e-4，CosineAnnealingLR
- batch size：8
- augmentation：`strong`。训练端使用随机缩放裁剪、轻仿射、轻透视、强 ColorJitter、自动对比度、锐化、GaussianBlur、随机灰度，再 `ToTensor` + ImageNet Normalize；验证/推理只 resize 到 512 x 512 + normalize。
- validation split：
  - seed=42
  - 按默认 stratified split
  - train 55,481 / validation 13,871
- epochs：20
- 总训练时间：约 13,371.5 秒（约 222.9 分钟）
- local metric（best epoch 12）：
  - validation loss：0.0006782
  - AUC：1.000000
  - AuDET：0.000000
  - APCER@1%BPCER：0.000000
  - FREUID：0.000000
  - BPCER：0.000000
- public LB 分数：0.12498
- submission：`outputs/runs/convnext_rgb_512_strong_aug_v1/predictions/submission.csv`
- submission 校验：142,818 行；ID 顺序与 sample 一致；NaN 0；越界 0；public 7,821 行预测；private 134,997 行填 0
- 结论：public LB分数有明显改善，说明增强分辨率方向正确，但是本地分数过于极端，后续还要解决OOD问题

---

## E009 - ConvNeXt-Tiny high-resolution patch MIL

- 实验编号：E009
- 日期：2026-07-02
- run：`outputs/runs/convnext_rgb_highres_patch_mil_v1/`
- config：`configs/convnext_rgb_highres_patch_mil.yaml`
- 模型：ConvNeXt-Tiny shared backbone + RegionMILModel
- 输入尺寸：原图 letterbox/resize 到 1536 x 960，再切成 3 列 x 2 行 6 个 patch，每个 patch 为 512 x 480
- patch 顺序：r1 r2 r3 / r4 r5 r6；r1、r4 为 portrait-related regions；r2、r3、r5、r6 为 text-related regions
- loss：BCEWithLogitsLoss（image-level logit）
- optimizer：AdamW
- learning rate：1e-4，CosineAnnealingLR，6000 steps 后衰减到 0
- batch size：2
- augmentation：`strong` highres patch 版。训练端先对整图做轻仿射、轻透视、ColorJitter、自适应对比度、锐化、GaussianBlur、随机灰度，再 letterbox 到 1536 x 960 并切 6 patch；验证端只做 letterbox + 切 patch + ImageNet Normalize。
- validation split：
  - seed=42
  - 按默认 stratified split
  - train 55,481 / validation 13,871
- MIL pooling：`noisy_or`
- region heads：common head 用于所有 patch；portrait head 用于 r1/r4；text head 用 stripe pooling，4 stripes，top-k=2
- 训练：6000 optimizer steps，每 2000 steps 完整验证一次
- 总训练时间：约 36.0 分钟
- local metric（best step 6000）：
  - validation loss：0.0080594
  - AUC：0.9996849
  - AuDET：0.0003151
  - APCER@1%BPCER：0.0006814
  - FREUID：0.0004983
  - BPCER：0.0066242
- 中间验证：
  - step 2000：FREUID 0.1939347，AUC 0.9115096
  - step 4000：FREUID 0.0014527，AUC 0.9991395
  - step 6000：FREUID 0.0004983，AUC 0.9996849
- checkpoint：
  - best：`outputs/runs/convnext_rgb_highres_patch_mil_v1/checkpoints/best.pt`
  - last：`outputs/runs/convnext_rgb_highres_patch_mil_v1/checkpoints/last.pt`
- debug 输出：
  - validation：`outputs/runs/convnext_rgb_highres_patch_mil_v1/validation_debug.csv`，包含 `image_id/final_prob/local_mil_prob/global_prob/r1_prob...r6_prob`
  - public test：`outputs/runs/convnext_rgb_highres_patch_mil_v1/predictions/public_debug.csv`
- public LB 分数：
- submission：`outputs/runs/convnext_rgb_highres_patch_mil_v1/predictions/submission.csv`
- submission 校验：142,818 行；ID 顺序与 sample 一致；NaN 0；越界 0；public 7,821 行预测；private 134,997 行填 0
- 结论：高分辨率 patch MIL 管线已跑通，最终本地 FREUID 接近 512 strong baseline 但未达到其 0.0；相比 step 2000，step 4000/6000 说明模型能较快学到局部区域线索。已生成 public 推理提交，下一步重点比较 public LB 是否优于 512 strong；若 public 不佳，再尝试 `topk_mean` pooling、冻结/低学习率 backbone 或更强退化增强。

---

## E010 - ConvNeXt-Tiny high-resolution patch MIL weak augmentation 20ep

- 实验编号：E010
- 日期：2026-07-02
- run：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_v1/`
- config：`configs/convnext_rgb_highres_patch_mil_weak_20ep.yaml`
- 模型：ConvNeXt-Tiny shared backbone + RegionMILModel
- 输入尺寸：原图 letterbox/resize 到 1536 x 960，再切成 3 列 x 2 行 6 个 patch，每个 patch 为 512 x 480
- loss：BCEWithLogitsLoss（image-level logit）
- optimizer：AdamW
- learning rate：1e-4，CosineAnnealingLR
- batch size：2
- augmentation：`weak` highres patch 版。训练端对整图做轻 `ColorJitter(0.1, 0.1, 0.05, 0.02)`，再 letterbox 到 1536 x 960 并切 6 patch；验证/推理端只做 letterbox + 切 patch + ImageNet Normalize。
- validation split：
  - seed=42
  - 按默认 stratified split
  - train 55,481 / validation 13,871
- MIL pooling：`noisy_or`
- region heads：common head 用于所有 patch；portrait head 用于 r1/r4；text head 用 stripe pooling，4 stripes，top-k=2
- 训练计划：20 epochs
- 实际状态：训练在 epoch 8 中途因 Windows DataLoader shared-memory `WinError 1455` 中断；已将配置里的 `num_workers` 从 4 改为 0，后续 resume/rerun 避免共享内存映射错误。
- local metric（已完成 epoch 1-7）：模型从 epoch 1 起塌缩为几乎全 attack。
  - validation loss：7.961384
  - AUC：0.500000
  - AuDET：0.500000
  - APCER@1%BPCER：1.000000
  - FREUID：1.000000
  - BPCER：0.000000
- 指标/训练异常处理：
  - 修复 `RegionMILModel` 的 `noisy_or`：不再先把 image probability clamp 后再 `logit`，改为从 region logits 用 log-domain 公式直接得到 image logits，避免概率接近 1 时负样本梯度被 clamp 截断。
  - 修复 `APCER@1%BPCER` 的 `inf` threshold 记录：当 ROC operating point 是“阈值高于最大分数”时，写入有限阈值，避免 `metrics.jsonl` 中被 JSON 安全转换成 `null`。
- checkpoint：
  - best：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_v1/checkpoints/best.pt`
  - last：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_v1/checkpoints/last.pt`
- debug 输出：
  - validation：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_v1/validation_debug.csv`
  - best public test：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_v1/predictions/submission_best_debug.csv`
  - last public test：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_v1/predictions/submission_last_debug.csv`
- submission：
  - best：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_v1/predictions/submission_best.csv`
  - last：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_v1/predictions/submission_last.csv`
- submission 校验：best/last 均为 142,818 行；ID 顺序与 sample 一致；NaN 0；越界 0；public 7,821 行预测；private 134,997 行填 0。
- public 预测分布：best/last 基本相同，public mean 约 0.999999，min 约 0.995650，中位数 1.000000，说明 checkpoint 已塌缩，不建议提交。
- 结论：weak augmentation + 旧 noisy_or probability clamp 导致 MIL image-level probability 饱和，训练失去有效负样本梯度并塌缩。代码已修复 stable noisy_or 和 threshold 记录问题；需要从修复后代码重新训练或从 last 恢复观察能否拉回。

---

## 实验模板

```markdown
## EXXX - 实验名称

- 实验编号：EXXX
- 日期：YYYY-MM-DD
- run：
- config：
- 模型：
- 输入尺寸：
- loss：
- optimizer：
- learning rate：
- batch size：
- augmentation：写明 `weak` / `strong` / 无随机增强 / 缓存特征输入，并列出关键 resize、颜色、几何和归一化参数
- validation split：
- epochs：
- local metric：
  - validation loss：
  - AUC：
  - AuDET：
  - APCER@1%BPCER：
  - FREUID：
  - BPCER：
- public LB 分数：
- submission：
- 结论：
- 下一步：
```
