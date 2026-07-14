# 实验日志

只记录正式大实验；数据未提交或未记录时留空。

---

## 数据增强定义

- `weak`（RGB 训练）：`Resize((image_size, image_size), bilinear)`；`ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02)`；`ToTensor()`；`Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))`。
- `strong`（RGB 训练）：`RandomResizedCrop((image_size, image_size), scale=(0.78, 1.0), ratio=(0.9, 1.1), bilinear)`；`RandomApply(RandomAffine(degrees=3, translate=(0.025, 0.025), scale=(0.95, 1.05), shear=2, fill=255), p=0.35)`；`RandomPerspective(distortion_scale=0.08, p=0.25, fill=255)`；`RandomApply(ColorJitter(brightness=0.35, contrast=0.35, saturation=0.2, hue=0.04), p=0.8)`；`RandomApply(RandomAutocontrast(), p=0.25)`；`RandomApply(RandomAdjustSharpness(1.8), p=0.25)`；`RandomApply(GaussianBlur(kernel_size=3), p=0.15)`；`RandomGrayscale(p=0.08)`；`ToTensor()`；`Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))`。
- `color_strong`（RGB/highres 训练）：不做裁剪、旋转、仿射、透视或模糊；只做颜色/对比度类增强。`RandomApply(ColorJitter(brightness=0.45, contrast=0.45, saturation=0.30, hue=0.06), p=0.90)`；`RandomApply(RandomAutocontrast(), p=0.35)`；`RandomApply(RandomEqualize(), p=0.15)`；再 `ToTensor()` + ImageNet Normalize。highres 模式中颜色增强发生在 letterbox/切 patch 之前。
- RGB 验证/推理：不使用随机增强；只做 `Resize((image_size, image_size), bilinear)`、`ToTensor()`、ImageNet Normalize。
- 缓存特征输入：不走 RGB `weak/strong`；按各自缓存/模型管线 resize 或插值后做对应归一化。
- 结果图：`validation_freuid.png` 和 dashboard 中的 validation FREUID 子图使用 base-10 log y 轴。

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

## E011 - ConvNeXt-Tiny high-resolution patch MIL weak augmentation 4090 rerun

- 实验编号：E011
- 日期：2026-07-03
- run：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_4090_b10w8_v3/`
- config：`configs/convnext_rgb_highres_patch_mil_weak_20ep_4090.yaml`
- 硬件：RTX 4090
- 模型：ConvNeXt-Tiny shared backbone + RegionMILModel
- 输入尺寸：原图 letterbox/resize 到 1536 x 960，再切成 3 列 x 2 行 6 个 patch，每个 patch 为 512 x 480
- loss：BCEWithLogitsLoss（image-level logit）
- optimizer：AdamW
- learning rate：1e-4，CosineAnnealingLR
- batch size：10
- DataLoader：`num_workers=8`
- augmentation：`weak` highres patch 版。训练端对整图做轻 `ColorJitter(0.1, 0.1, 0.05, 0.02)`，再 letterbox 到 1536 x 960 并切 6 patch；验证/推理端只做 letterbox + 切 patch + ImageNet Normalize。
- validation split：
  - seed=42
  - 按默认 stratified split
  - train 55,481 / validation 13,871
- MIL pooling：修复后的 stable `noisy_or`
- region heads：common head 用于所有 patch；portrait head 用于 r1/r4；text head 用 stripe pooling，4 stripes，top-k=2
- 训练计划：20 epochs
- 实际状态：按需求停止在 epoch 11 中途；epoch 1-10 均已完整保存 checkpoint 并完成 public test 推理。
- 前 10 个 epoch 总训练时间：约 14,723 秒（约 245.4 分钟）
- checkpoint：
  - epoch 1-10：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_4090_b10w8_v3/checkpoints/epochs/epoch_001.pt` 到 `epoch_010.pt`
  - last：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_4090_b10w8_v3/checkpoints/last.pt`
- local metric（epoch 10，前 10 个 epoch 中最佳 validation FREUID）：
  - train loss：0.0008184
  - validation loss：0.0003674
  - AUC：0.99999998
  - AuDET：0.0000000213
  - APCER@1%BPCER：0.0000000
  - FREUID：0.0000000106
  - BPCER：0.0001250
- 前 10 个 epoch 验证 FREUID：
  - epoch 1：0.000000543
  - epoch 2：0.000184318
  - epoch 3：0.000000767
  - epoch 4：0.000045610
  - epoch 5：0.000000138
  - epoch 6：0.0000000319
  - epoch 7：0.000000128
  - epoch 8：0.000003258
  - epoch 9：0.000000277
  - epoch 10：0.0000000106
- public LB 分数：
  - epoch 1：0.02621
  - epoch 2：0.07969
  - epoch 3：0.01728
  - epoch 4：0.20127
  - epoch 5：0.00710
  - epoch 6：0.06718
  - epoch 7：0.06488
  - epoch 8：0.02917
  - epoch 9：0.02699
  - epoch 10：0.05518
- submission：
  - 汇总：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_4090_b10w8_v3/predictions/epoch_001_to_010_summary.csv`
- 结论：修复 stable `noisy_or` 后，E010 的全 attack 塌缩问题消失；highres patch MIL + weak augmentation 在 public LB 上从历史 ConvNeXt 512 strong 的 0.12498 明显提升到 0.01728，是当前最佳单模型方向。本地随机验证仍然极乐观，后续需要用更贴近 public/private 分布的划分或跨 type/OOD 验证来选 checkpoint。
- 下一步：优先比较 epoch 1-10 的 LB/holdout 稳定性；尝试 epoch 6/10 与其他增强模型做 rank/概率集成；补充 OOD split，避免只按极低随机验证 FREUID 选模。

---

## E012 - ConvNeXt-Tiny high-resolution patch MIL text8 noisy-or

- 实验编号：E012
- 日期：2026-07-04
- run：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_4090_b10w8_text8_noisyor_v1/`
- config：`configs/convnext_rgb_highres_patch_mil_weak_20ep_4090_text8_noisyor.yaml`
- 硬件：RTX 4090
- 模型：ConvNeXt-Tiny shared backbone + RegionMILModel
- 输入尺寸：原图 letterbox/resize 到 1536 x 960，再切成 3 列 x 2 行 6 个 patch，每个 patch 为 512 x 480
- text-region 结构：四个 text-related patch 各自的 feature map 按高度方向分成 8 个 horizontal stripes；每个 stripe 输出一个异常 logit；stripe logits 通过 stable noisy-or 聚合成 text patch logit。
- loss：BCEWithLogitsLoss（image-level logit）
- optimizer：AdamW
- learning rate：1e-4，CosineAnnealingLR
- batch size：10
- DataLoader：`num_workers=8`
- augmentation：`weak` highres patch 版。训练端对整图做轻 `ColorJitter(0.1, 0.1, 0.05, 0.02)`，再 letterbox 到 1536 x 960 并切 6 patch；验证/推理端只做 letterbox + 切 patch + ImageNet Normalize。
- validation split：
  - seed=42
  - 按默认 stratified split
  - train 55,481 / validation 13,871
- MIL pooling：image-level stable `noisy_or`
- 训练计划：20 epochs
- 实际状态：按需求暂停于 epoch 18 中途；已完整完成 epoch 1-17，其中 epoch 1-10 已保存 checkpoint 并完成 public test 推理。
- checkpoint：
  - epoch 1-10：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_4090_b10w8_text8_noisyor_v1/checkpoints/epochs/epoch_001.pt` 到 `epoch_010.pt`
  - best：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_4090_b10w8_text8_noisyor_v1/checkpoints/best.pt`
  - last：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_4090_b10w8_text8_noisyor_v1/checkpoints/last.pt`
- local metric（epoch 8，前 17 个完整 epoch 中最佳 validation FREUID）：
  - train loss：0.0019769
  - validation loss：0.0014986
  - AUC：0.99999989
  - AuDET：0.0000001065
  - APCER@1%BPCER：0.0000000
  - FREUID：0.0000000532
  - BPCER：0.0003750
- 前 10 个 epoch 验证 FREUID：
  - epoch 1：0.000659137
  - epoch 2：0.000931284
  - epoch 3：0.000000341
  - epoch 4：0.000000234
  - epoch 5：0.000210255
  - epoch 6：0.000163853
  - epoch 7：0.0000000852
  - epoch 8：0.0000000532
  - epoch 9：0.000212607
  - epoch 10：0.000398249
- public LB 分数：
  - epoch 4：0.03391
  - epoch 5：0.02169
  - epoch 8：0.02996
- submission：
  - epoch 1-10：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_4090_b10w8_text8_noisyor_v1/predictions/epoch_001_submission.csv` 到 `epoch_010_submission.csv`
  - public debug：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_4090_b10w8_text8_noisyor_v1/predictions/epoch_001_submission_debug.csv` 到 `epoch_010_submission_debug.csv`
  - 汇总：`outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_4090_b10w8_text8_noisyor_v1/predictions/epoch_001_to_010_summary.csv`
- submission 校验：每个 epoch submission 均为 142,818 行；public 7,821 行预测；private 134,997 行填 0。
- public 预测分布（debug CSV，仅 public 7,821 张）：
  - epoch 1-10 mean 范围：0.508762 到 0.649603
  - epoch 8 mean：0.624242，median：1.000000，`>=0.5` 数量：4,875，`>=0.9` 数量：4,815
- 统计图：
  - `outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_4090_b10w8_text8_noisyor_v1/plots/dashboard.png`
  - `outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_4090_b10w8_text8_noisyor_v1/plots/validation_freuid.png`
  - `outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_4090_b10w8_text8_noisyor_v1/plots/epoch_001_to_010_prediction_summary.png`
  - `outputs/runs/convnext_rgb_highres_patch_mil_weak_20ep_4090_b10w8_text8_noisyor_v1/plots/epoch_001_to_010_prediction_boxplot.png`
- 结论：基本无效，排除

---

## E013 - E011 color-only strong RGB augmentation rerun

- 实验编号：E013
- 日期：2026-07-04
- 状态：运行中，PID 15328
- run：`outputs/runs/convnext_rgb_highres_patch_mil_colorstrong_20ep_4090_b10w8_v1/`
- config：`configs/convnext_rgb_highres_patch_mil_colorstrong_20ep_4090.yaml`
- 硬件：RTX 4090
- 模型：沿用 E011，ConvNeXt-Tiny shared backbone + RegionMILModel
- 输入尺寸：原图 letterbox/resize 到 1536 x 960，再切成 3 列 x 2 行 6 个 patch，每个 patch 为 512 x 480
- loss：BCEWithLogitsLoss（image-level logit）
- optimizer：AdamW
- learning rate：1e-4，CosineAnnealingLR
- batch size：10
- DataLoader：`num_workers=8`
- augmentation：`color_strong`。不使用裁剪、旋转、仿射、透视或模糊；仅使用强 ColorJitter、RandomAutocontrast、RandomEqualize。
- validation split：
  - seed=42
  - 按默认 stratified split
  - train 55,481 / validation 13,871
- MIL pooling：stable `noisy_or`
- region heads：沿用 E011；common head 用于所有 patch；portrait head 用于 r1/r4；text head 为 4 stripes、top-k=2。
- 训练计划：20 epochs，保存前 10 个 epoch checkpoint。
- local metric：
- public LB 分数：
  - epoch 4：0.03083
  - epoch 5：0.03872
- submission：
- 结论：效果不好，排除


---

## E014 - E011 head/portrait EdgeNeXt-Base, text unchanged

- 实验编号：E014
- 日期：2026-07-05
- 状态：运行中，queue PID 19823，当前 train PID 19827
- run：`outputs/runs/e011_head_edgenext_base_text_convnext_10ep_halfval_v1/`
- config：`configs/e011_head_edgenext_base_text_convnext_10ep_halfval.yaml`
- 模型：dual-backbone RegionMIL；r1/r4 portrait/head patch resize 到 512 x 512 后输入 `edgenext_base`；四个 text-related patch 保持 E011 的 ConvNeXt-Tiny + 4-stripe top-k text head。
- image MIL pooling：stable `noisy_or`
- 训练计划：10 epochs，`max_steps=55490`；每约 0.5 epoch 验证一次，`validation_interval_steps=2775`；保存前 20 个验证点 checkpoint。
- checkpoint：`checkpoints/steps/validation_001_step_002775.pt` 到 `validation_020_step_055490.pt`（训练完成后应生成）
- log：`outputs/e011_followup_queue_20260705_020012.log`
- local metric：
- public LB 分数：
- 结论：本地验证直接崩溃，可能为不同patch用不同backbone导致阈值出现问题

---

## E015 - E011 all six patches EdgeNeXt-Base 512

- 实验编号：E015
- 日期：2026-07-05
- 状态：队列中，等待 E014 完成后自动启动
- run：`outputs/runs/e011_allpatch_edgenext_base_512_10ep_halfval_v1/`
- config：`configs/e011_allpatch_edgenext_base_512_10ep_halfval.yaml`
- 模型：RegionMIL；六个 patch 均 resize 到 512 x 512 后输入 `edgenext_base`；region heads/text head 结构沿用 E011。
- image MIL pooling：stable `noisy_or`
- 训练计划：10 epochs，`max_steps=55490`；每约 0.5 epoch 验证一次，`validation_interval_steps=2775`；保存前 20 个验证点 checkpoint。
- checkpoint：`checkpoints/steps/validation_001_step_002775.pt` 到 `validation_020_step_055490.pt`（训练完成后应生成）
- log：`outputs/e011_followup_queue_20260705_020012.log`
- local metric：
- public LB 分数：
  - epoch 4.5：0.03968
  - epoch 5：0.03319
  - epoch 5.5：0.02743
  - epoch 10：0.02560
- 结论：效果不好，排除

---

## E016 - E011 ConvNeXt noisy-or pooling replaced by max

- 实验编号：E016
- 日期：2026-07-05
- 状态：队列中，等待 E014/E015 完成后自动启动
- run：`outputs/runs/e011_convnext_noisypool_max_10ep_halfval_v1/`
- config：`configs/e011_convnext_noisypool_max_10ep_halfval.yaml`
- 模型：沿用 E011，ConvNeXt-Tiny shared backbone + RegionMILModel；其余 patch/text head 均不变。
- image MIL pooling：`max`，替代 E011 的 stable `noisy_or`
- 训练计划：10 epochs，`max_steps=55490`；每约 0.5 epoch 验证一次，`validation_interval_steps=2775`；保存前 20 个验证点 checkpoint。
- checkpoint：`checkpoints/steps/validation_001_step_002775.pt` 到 `validation_020_step_055490.pt`（训练完成后应生成）
- log：`outputs/e011_followup_queue_20260705_020012.log`
- local metric：
- public LB 分数：
- 结论：本地验证效果不好，排除

---

## E017 - E011 leave-one-type-out EGYPT/DL fold

- 实验编号：E017
- 日期：2026-07-06
- 状态：运行中，queue PID 30333，当前 train PID 30337
- run：`outputs/runs/e011_typefold_egypt_dl_10ep_halfval_v1/`
- config：`configs/e011_typefold_egypt_dl_10ep_halfval.yaml`
- 模型：沿用 E011，ConvNeXt-Tiny shared backbone + RegionMILModel
- validation split：leave-one-type-out，完整留出 `EGYPT/DL`
  - train 53,485
  - validation 15,867
- 训练计划：10 epochs，`max_steps=53490`；每约 0.5 epoch 验证一次，`validation_interval_steps=2675`；保存前 20 个验证点 checkpoint。
- checkpoint：`checkpoints/steps/validation_001_step_002675.pt` 到 `validation_020_step_053490.pt`（训练完成后应生成）
- log：`outputs/e011_typefold_egypt_mozambique_20260706_032458.log`
- local metric：
- 结论：

---

## E018 - E011 leave-one-type-out MOZAMBIQUE/DL fold

- 实验编号：E018
- 日期：2026-07-06
- 状态：队列中，等待 E017 完成后自动启动
- run：`outputs/runs/e011_typefold_mozambique_dl_10ep_halfval_v1/`
- config：`configs/e011_typefold_mozambique_dl_10ep_halfval.yaml`
- 模型：沿用 E011，ConvNeXt-Tiny shared backbone + RegionMILModel
- validation split：leave-one-type-out，完整留出 `MOZAMBIQUE/DL`
  - train 55,987
  - validation 13,365
- 训练计划：10 epochs，`max_steps=55990`；每约 0.5 epoch 验证一次，`validation_interval_steps=2800`；保存前 20 个验证点 checkpoint。
- checkpoint：`checkpoints/steps/validation_001_step_002800.pt` 到 `validation_020_step_055990.pt`（训练完成后应生成）
- log：`outputs/e011_typefold_egypt_mozambique_20260706_032458.log`
- local metric：
- 结论：

---

## E019 - E011 leave-one-type-out BENIN/DL fold

- 实验编号：E019
- 日期：2026-07-06
- 状态：运行中，queue PID 35885，当前 train PID 35889
- run：`outputs/runs/e011_typefold_benin_dl_10ep_halfval_v1/`
- config：`configs/e011_typefold_benin_dl_10ep_halfval.yaml`
- 模型：沿用 E011，ConvNeXt-Tiny shared backbone + RegionMILModel
- validation split：leave-one-type-out，完整留出 `BENIN/DL`
  - train 55,983
  - validation 13,369
- 训练计划：10 epochs，`max_steps=55990`；每约 0.5 epoch 验证一次，`validation_interval_steps=2800`；保存前 20 个验证点 checkpoint。
- checkpoint：`checkpoints/steps/validation_001_step_002800.pt` 到 `validation_020_step_055990.pt`（训练完成后应生成）
- log：`outputs/e011_typefold_remaining_three_20260706_145912_setsid.log`
- local metric：
- 结论：

---

## E020 - E011 leave-one-type-out GUINEA/DL fold

- 实验编号：E020
- 日期：2026-07-06
- 状态：队列中，等待 E019 完成后自动启动
- run：`outputs/runs/e011_typefold_guinea_dl_10ep_halfval_v1/`
- config：`configs/e011_typefold_guinea_dl_10ep_halfval.yaml`
- 模型：沿用 E011，ConvNeXt-Tiny shared backbone + RegionMILModel
- validation split：leave-one-type-out，完整留出 `GUINEA/DL`
  - train 55,963
  - validation 13,389
- 训练计划：10 epochs，`max_steps=55970`；每约 0.5 epoch 验证一次，`validation_interval_steps=2799`；保存前 20 个验证点 checkpoint。
- checkpoint：`checkpoints/steps/validation_001_step_002799.pt` 到 `validation_020_step_055970.pt`（训练完成后应生成）
- log：`outputs/e011_typefold_remaining_three_20260706_145912_setsid.log`
- local metric：
- 结论：

---

## E021 - E011 leave-one-type-out MAURITIUS/ID fold

- 实验编号：E021
- 日期：2026-07-06
- 状态：队列中，等待 E020 完成后自动启动
- run：`outputs/runs/e011_typefold_mauritius_id_10ep_halfval_v1/`
- config：`configs/e011_typefold_mauritius_id_10ep_halfval.yaml`
- 模型：沿用 E011，ConvNeXt-Tiny shared backbone + RegionMILModel
- validation split：leave-one-type-out，完整留出 `MAURITIUS/ID`
  - train 55,990
  - validation 13,362
- 训练计划：10 epochs，`max_steps=55990`；每约 0.5 epoch 验证一次，`validation_interval_steps=2800`；保存前 20 个验证点 checkpoint。
- checkpoint：`checkpoints/steps/validation_001_step_002800.pt` 到 `validation_020_step_055990.pt`（训练完成后应生成）
- log：`outputs/e011_typefold_remaining_three_20260706_145912_setsid.log`
- local metric：
- 结论：

---

## E022 - E011 text multi-scale 8-stripe noisy-or head

- 实验编号：E022
- 日期：2026-07-07
- 状态：运行中，queue PID 43693，当前 train PID 43697
- run：`outputs/runs/e022_e011_text_multiscale_8stripe_10ep_halfval_v1/`
- config：`configs/e022_e011_text_multiscale_8stripe_10ep_halfval.yaml`
- 模型：E011 ConvNeXt-Tiny shared backbone + RegionMILModel；头像 patch 结构不变。
- text region 结构：
  - 每个 text patch 同时输出整 patch coarse logit 和 8 个 horizontal stripe logits。
  - coarse + stripes 使用 noisy-or 聚合为 text patch logit。
  - text patch logit 替代原 common GAP + stripe residual 加法，避免重复粗粒度证据。
- image MIL pooling：stable `noisy_or`
- 训练计划：10 epochs，`max_steps=55490`；每约 0.5 epoch 验证一次，`validation_interval_steps=2775`；保存前 20 个验证点 checkpoint。
- log：`outputs/e022_e023_now_20260707_144240_retry.log`
- local metric：
- public LB 分数：0.03
- 结论：LB效果不好，排除

---

## E023 - E011 portrait/text two-branch affine noisy-or fusion

- 实验编号：E023
- 日期：2026-07-07
- 状态：队列中，等待 E022 完成后自动启动
- run：`outputs/runs/e023_e011_two_branch_affine_noisyor_5ep_halfval_v1/`
- config：`configs/e023_e011_two_branch_affine_noisyor_5ep_halfval.yaml`
- 模型：E011 ConvNeXt-Tiny shared backbone + RegionMILModel；patch/text head 结构沿用 E011。
- image pooling 结构：
  - portrait patches 和 text patches 先分别 noisy-or 聚合为两个 group logits。
  - 两个 group logits 经过轻量可学习 affine 校准。
  - 校准后的 portrait/text group logits 再 noisy-or 为 image logit。
- 训练计划：5 epochs，`max_steps=27745`；每约 0.5 epoch 验证一次，`validation_interval_steps=2775`；保存前 10 个验证点 checkpoint。
- log：`outputs/e022_e023_now_20260707_144240_retry.log`
- local metric：
- public LB 分数：0.00414(epoch4)
- 结论：效果很好，采用

---

## E025 - E023 portrait 2x2 grid top-k head

- 实验编号：E025
- 日期：2026-07-08
- 状态：训练完成；10 个 checkpoint 已完成 public 推理
- run：`outputs/runs/e025_e023_portrait_grid2x2_5ep_halfval_v1/`
- config：`configs/e025_e023_portrait_grid2x2_5ep_halfval.yaml`
- 模型：E023 portrait/text two-branch affine noisy-or fusion；text head 沿用 E011/E023 stripe top-k。
- patch 内部结构：
  - portrait/head patches 使用 `2x2` spatial grid head。
  - 每个 cell 输出一个 logit，`top_k=2` 后取均值作为 portrait patch residual/head logit。
- 训练计划：5 epochs，`max_steps=27745`；每约 0.5 epoch 验证一次，`validation_interval_steps=2775`；保存前 10 个验证点 checkpoint。
- log：`outputs/e025_e026_now_20260708_030813.log`
- local metric（best validation 6，epoch 3.0）：
  - validation loss：0.0008057
  - AUC：1.000000
  - AuDET：0.000000
  - APCER@1%BPCER：0.000000
  - FREUID：0.000000
- prediction summary：`outputs/runs/e025_e023_portrait_grid2x2_5ep_halfval_v1/predictions/validation_001_to_010_summary.csv`
- public LB 分数：0.00546
- 结论：效果不好，待优化？

---

## E026 - E023 coarse + local residual heads

- 实验编号：E026
- 日期：2026-07-08
- 状态：训练完成；10 个 checkpoint 已完成 public 推理
- run：`outputs/runs/e026_e023_coarse_local_residual_5ep_halfval_v1/`
- config：`configs/e026_e023_coarse_local_residual_5ep_halfval.yaml`
- 模型：E023 portrait/text two-branch affine noisy-or fusion。
- patch 内部结构：
  - portrait/head patches：coarse GAP logit + `alpha * 2x2 grid top-k logit`。
  - text patches：coarse GAP logit + `alpha * 4-stripe top-k logit`。
  - `alpha` 可学习，初始化为 `0.25`。
- 训练计划：5 epochs，`max_steps=27745`；每约 0.5 epoch 验证一次，`validation_interval_steps=2775`；保存前 10 个验证点 checkpoint。
- log：`outputs/e025_e026_now_20260708_030813.log`
- local metric（best validation 1，epoch 0.5）：
  - validation loss：0.0013321
  - AUC：0.9999997
  - AuDET：0.0000003
  - APCER@1%BPCER：0.000000
  - FREUID：0.0000001
- prediction summary：`outputs/runs/e026_e023_coarse_local_residual_5ep_halfval_v1/predictions/validation_001_to_010_summary.csv`
- public LB 分数：0.016
- 结论：效果不好，排除

---

## E027 - E023 negative-region auxiliary loss lambda 0.2

- 实验编号：E027
- 日期：2026-07-08
- 状态：运行中，queue PID 55440，当前 train PID 55444
- run：`outputs/runs/e027_e023_neg_region_aux_lam02_5ep_halfval_v1/`
- config：`configs/e027_e023_neg_region_aux_lam02_5ep_halfval.yaml`
- 模型：E023 portrait/text two-branch affine noisy-or fusion。
- loss：
  - `image_bce = BCE(image_logit, y)`
  - 若 `y == 0`：`loss_neg_region = BCE(portrait_group_logit, 0) + BCE(text_group_logit, 0) + mean(BCE(each_patch_logit, 0))`
  - 若 `y == 1`：`loss_neg_region = 0`
  - `loss = image_bce + 0.2 * loss_neg_region`
- 训练计划：5 epochs，`max_steps=27745`；每约 0.5 epoch 验证一次，`validation_interval_steps=2775`；保存前 10 个验证点 checkpoint。
- 自动推理：训练完成后自动推理全部 step checkpoint。
- log：`outputs/e027_e028_train_then_infer_20260708_182308.log`
- local metric：
- public LB 分数：
- 结论：

---

## E028 - E023 negative-region auxiliary loss lambda 0.1

- 实验编号：E028
- 日期：2026-07-08
- 状态：队列中，等待 E027 完成后自动启动
- run：`outputs/runs/e028_e023_neg_region_aux_lam01_5ep_halfval_v1/`
- config：`configs/e028_e023_neg_region_aux_lam01_5ep_halfval.yaml`
- 模型：E023 portrait/text two-branch affine noisy-or fusion。
- loss：
  - `image_bce = BCE(image_logit, y)`
  - 若 `y == 0`：`loss_neg_region = BCE(portrait_group_logit, 0) + BCE(text_group_logit, 0) + mean(BCE(each_patch_logit, 0))`
  - 若 `y == 1`：`loss_neg_region = 0`
  - `loss = image_bce + 0.1 * loss_neg_region`
- 训练计划：5 epochs，`max_steps=27745`；每约 0.5 epoch 验证一次，`validation_interval_steps=2775`；保存前 10 个验证点 checkpoint。
- 自动推理：训练完成后自动推理全部 step checkpoint。
- log：`outputs/e027_e028_train_then_infer_20260708_182308.log`
- local metric：
- public LB 分数：
- 结论：

---

## E029 - E023 negative-region auxiliary loss lambda 0.1 fixed reduction

- 实验编号：E029
- 日期：2026-07-09
- 状态：训练完成；10 个 checkpoint 已完成 public 推理
- run：`outputs/runs/e029_e023_neg_region_aux_lam01_fixed_5ep_halfval_v1/`
- config：`configs/e029_e023_neg_region_aux_lam01_fixed_5ep_halfval.yaml`
- 模型：E023 portrait/text two-branch affine noisy-or fusion。
- 代码修正：
  - E027/E028 的 `loss_neg_region` 原实现只对 `y == 0` 样本求均值，等价于在负样本占比约 1/2 时把 λ 放大约 2 倍。
  - 本实验修正为：正样本 auxiliary loss 为 0，然后对整个 batch 求均值，与伪代码语义一致。
- loss：
  - `image_bce = BCE(image_logit, y)`
  - 若 `y == 0`：`loss_neg_region = BCE(portrait_group_logit, 0) + BCE(text_group_logit, 0) + mean(BCE(each_patch_logit, 0))`
  - 若 `y == 1`：`loss_neg_region = 0`
  - `loss = image_bce + 0.1 * mean_batch(loss_neg_region)`
- 训练计划：5 epochs，`max_steps=27745`；每约 0.5 epoch 验证一次，`validation_interval_steps=2775`；保存前 10 个验证点 checkpoint。
- 自动推理：训练完成后自动推理全部 step checkpoint。
- log：`outputs/e029_e030_e031_train_then_infer_20260709_041901_retry.log`
- local metric（best validation 8，epoch 4.0）：
  - validation loss：0.0003628
  - AUC：0.99999996
  - AuDET：0.000000043
  - APCER@1%BPCER：0.000000
  - FREUID：0.000000021
  - BPCER：0.00024997
- last metric（validation 10，epoch 5.0）：
  - validation loss：0.0012524
  - AUC：0.99999987
  - AuDET：0.000000128
  - APCER@1%BPCER：0.000000
  - FREUID：0.000000064
- predictions：`outputs/runs/e029_e023_neg_region_aux_lam01_fixed_5ep_halfval_v1/predictions/validation_001_step_002775_submission.csv` 到 `validation_010_step_027745_submission.csv`
- public LB 分数：
  - epoch4：0.01626
  - epoch5：0.01238
- 结论：效果不好，待分析

---

## E030 - E023 batch soft-threshold loss

- 实验编号：E030
- 日期：2026-07-09
- 状态：训练完成；10 个 checkpoint 已完成 public 推理
- run：`outputs/runs/e030_e023_soft_threshold_5ep_halfval_v1/`
- config：`configs/e030_e023_soft_threshold_5ep_halfval.yaml`
- 模型：E023 portrait/text two-branch affine noisy-or fusion。
- loss：
  - `loss_bce = BCE(image_logits, y)`
  - batch 内取 `logits_genuine = image_logits[y == 0]`，`logits_fake = image_logits[y == 1]`
  - `t = quantile(logits_genuine.detach(), 0.99)`
  - `loss_genuine_tail = topk_mean(softplus(logits_genuine - t), k_ratio=0.05)`
  - `loss_fake_margin = softplus(t + 0.5 - logits_fake).mean()`
  - `loss = loss_bce + 0.05 * loss_genuine_tail + 0.1 * loss_fake_margin`
- 训练计划：5 epochs，`max_steps=27745`；每约 0.5 epoch 验证一次，`validation_interval_steps=2775`；保存前 10 个验证点 checkpoint。
- 自动推理：训练完成后自动推理全部 step checkpoint。
- log：`outputs/e029_e030_e031_train_then_infer_20260709_041901_retry.log`
- local metric（best validation 2，epoch 1.0）：
  - validation loss：0.0028076
  - AUC：0.99999987
  - AuDET：0.000000128
  - APCER@1%BPCER：0.000000
  - FREUID：0.000000064
  - BPCER：0.00024997
- last metric（validation 10，epoch 5.0）：
  - validation loss：0.0032150
  - AUC：0.99974446
  - AuDET：0.00025554
  - APCER@1%BPCER：0.000511
  - FREUID：0.000383
- predictions：`outputs/runs/e030_e023_soft_threshold_5ep_halfval_v1/predictions/validation_001_step_002775_submission.csv` 到 `validation_010_step_027745_submission.csv`
- public LB 分数：
  - epoch4：0.02856
  - epoch5：0.02799
- 结论：效果不好，待分析

---

## E031 - E023 weak augmentation + p0.25 single degradation

- 实验编号：E031
- 日期：2026-07-09
- 状态：训练完成；10 个 checkpoint 已完成 public 推理
- run：`outputs/runs/e031_e023_weak_degrade_p25_5ep_halfval_v1/`
- config：`configs/e031_e023_weak_degrade_p25_5ep_halfval.yaml`
- 模型：E023 portrait/text two-branch affine noisy-or fusion。
- augmentation：
  - 沿用 E023 的 `weak` color jitter。
  - 额外以 `p=0.25` 随机选择一种退化：
    - JPEG quality 70-100
    - downscale 0.7-0.95 后再 upscale
    - Gaussian blur sigma 0.2-0.5
    - gamma 0.9-1.1
  - 不使用裁剪、旋转、透视等几何增强。
- 训练计划：5 epochs，`max_steps=27745`；每约 0.5 epoch 验证一次，`validation_interval_steps=2775`；保存前 10 个验证点 checkpoint。
- 自动推理：训练完成后自动推理全部 step checkpoint。
- log：`outputs/e029_e030_e031_train_then_infer_20260709_041901_retry.log`
- local metric（best validation 7，epoch 3.5）：
  - validation loss：0.0009957
  - AUC：0.99999979
  - AuDET：0.000000213
  - APCER@1%BPCER：0.000000
  - FREUID：0.000000106
  - BPCER：0.00112486
- last metric（validation 10，epoch 5.0）：
  - validation loss：0.0012826
  - AUC：0.99999962
  - AuDET：0.000000383
  - APCER@1%BPCER：0.000000
  - FREUID：0.000000192
- predictions：`outputs/runs/e031_e023_weak_degrade_p25_5ep_halfval_v1/predictions/validation_001_step_002775_submission.csv` 到 `validation_010_step_027745_submission.csv`
- public LB 分数：
  - epoch4：0.02981
  - epoch5：0.02970
- 结论：效果不好，待分析

---

## E032 - E023 validation_008 frozen-logit LinearCalibrator

- 实验编号：E032
- 日期：2026-07-09
- 状态：完成；已生成 submission
- run：`outputs/runs/e032_e023008_linear_calibrator_v1/`
- config：`configs/e032_e023008_linear_calibrator.yaml`
- frozen checkpoint：`outputs/runs/e023_e011_two_branch_affine_noisyor_5ep_halfval_v1/checkpoints/steps/validation_008_step_022200.pt`
- 输入特征：冻结 E023 对 train/val/public 的 9 个 logit：
  - `r1_logit` 到 `r6_logit`
  - `portrait_group_logit`
  - `text_group_logit`
  - `final_logit`
- logit 表：`outputs/runs/e032_e023008_linear_calibrator_v1/logits/e023008_train_val_public_logits.csv`
  - train：55,481
  - val：13,871
  - public：7,821
- calibrator：单层 LinearCalibrator；输入先用 train split 的 mean/std 标准化。
- 初始化：校准器初始化为复现原 E023 `final_logit` 的恒等映射，再用 BCE 微调；避免随机初始化破坏已有近完美排序。
- loss：`BCEWithLogitsLoss`
- optimizer：`AdamW`
- learning rate：`1e-3`
- weight decay：`1e-4`
- batch size：`4096`
- epochs：10
- submission：`outputs/runs/e032_e023008_linear_calibrator_v1/predictions/submission.csv`
- debug：
  - `outputs/runs/e032_e023008_linear_calibrator_v1/predictions/public_calibrated_debug.csv`
  - `outputs/runs/e032_e023008_linear_calibrator_v1/predictions/calibrated_logits_debug.csv`
- public LB 分数：
  - epoch10：0.00415
- 结论：效果变差，待分析
---

## 2026-07-10 - 全项目代码审查（非模型实验）

- 范围：`src/`、`scripts/`、全部 YAML 配置及当前未提交的 E027-E032 代码。
- 主要逻辑修复：
  - AuDET 兼容 NumPy 1.x/2.x。
  - 高分辨率 timm NHWC feature map 布局判断。
  - AMP GradScaler checkpoint 恢复与扩展训练的 cosine `T_max`。
  - EdgeDoc 已有 Noiseprint++ 复用。
  - TruFor infer 阶段避免加载完整主模型。
  - LinearCalibrator CPU best-state 深拷贝及输入/输出完整性检查。
  - highres MIL checkpoint 的 validation audit 支持。
  - FREUID 零值绘图下限。
- 简化：统一 timm model builder、local-head aggregation、dual-backbone noisy-or、
  YAML/seed 公共工具调用，移除已无用途的重复实现。
- 验证：
  - `python -m unittest discover -s tests -v`：11/11 通过。
  - `ruff check src tests scripts/*.py`：通过。
  - `python -m compileall -q src scripts tests`：通过。
  - baseline 真实数据 smoke test：train/validation batch 均正常。
  - E023 validation_008 checkpoint：strict load，missing/unexpected keys 均为空。
- 未运行新的长时训练或 public LB 提交，因此无新增模型指标。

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


---

## E034 - E023 document type-conditioned branch calibration

- 日期：2026-07-10
- 状态：训练、10 个 validation checkpoint public 推理和汇总已完成。
- run：`outputs/runs/e034_e023_type_conditioned_affine_5ep_halfval_v1/`
- config：`configs/e034_e023_type_conditioned_affine_5ep_halfval.yaml`
- 初始化：严格加载 E023 `validation_008_step_022200.pt`；仅四个 type affine 参数为允许的 missing keys，零初始化时与 E023 输出逐元素一致。
- 结构：保留 E023 的 shared ConvNeXt-Tiny、六 patch、portrait/text heads、group affine 和 noisy-or；只在两个 E023 group logits 后、最终 noisy-or 前增加 type-conditioned residual affine。
- 类型映射：`BENIN/DL=0`、`EGYPT/DL=1`、`GUINEA/DL=2`、`MAURITIUS/ID=3`、`MOZAMBIQUE/DL=4`、`__GLOBAL_DEFAULT__=5`。public 无类型元数据，因此统一使用第 5 个 identity default。
- loss：`BCEWithLogitsLoss + 1e-3 * (mean(log_scale^2) + mean(bias^2))`；无其他 auxiliary loss。
- 优化：前 2,775 step 仅训练 type affine；之后 backbone `1e-5`、E023 原有参数 `5e-5`、type affine `3e-4`，AdamW + E023 cosine。
- 实现：`src/model.py`、`src/dataset.py`、`src/train.py`、`src/infer.py`、`src/train_e034_type_conditioned.py`、`src/finalize_e034_type_conditioned.py`。
- 产物：`predictions/checkpoint_summary.csv`、`predictions/type_affine_by_checkpoint.csv`、`validation/*_debug.csv`、`validation/*_type_stats.csv` 及 10 个 `validation_*_submission.csv`。

验证指标与 public LB 待填写表：

| val | step | epoch | train loss | val loss | AUC | AuDET | APCER@1%BPCER | FREUID | BPCER | public LB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 2775 | 0.50 | 0.00019229345 | 0.00093487464 | 0.99999994 | 6.3876172e-08 | 0 | 3.1938087e-08 | 0.00012498438 ||
| 2 | 5550 | 1.00 | 0.00029920752 | 0.0014946094 | 0.99999996 | 4.2584115e-08 | 0 | 2.1292058e-08 | 0.00012498438 | 待填写 |
| 3 | 8325 | 1.50 | 0.00025941112 | 0.0018811844 | 0.99999996 | 4.2584115e-08 | 0 | 2.1292058e-08 | 0.00012498438 | 待填写 |
| 4 | 11100 | 2.00 | 0.0008093907 | 0.0022357865 | 0.99999994 | 6.3876172e-08 | 0 | 3.1938087e-08 | 0.00012498438 | 待填写 |
| 5 | 13875 | 2.50 | 0.00041779054 | 0.0022547925 | 0.99999994 | 6.3876172e-08 | 0 | 3.1938087e-08 | 0.00012498438 | 待填写 |
| 6 | 16650 | 3.00 | 0.00061728608 | 0.0022527792 | 0.99999994 | 6.3876172e-08 | 0 | 3.1938087e-08 | 0.00012498438 | 待填写 |
| 7 | 19425 | 3.50 | 0.00030946259 | 0.0022959807 | 0.99999994 | 6.3876172e-08 | 0 | 3.1938087e-08 | 0.00012498438 | 待填写 |
| 8 | 22200 | 4.00 | 0.00062925589 | 0.0022918349 | 0.99999994 | 6.3876172e-08 | 0 | 3.1938087e-08 | 0.00012498438 | 待填写 |
| 9 | 24975 | 4.50 | 0.00027724631 | 0.0023082003 | 0.99999994 | 6.3876172e-08 | 0 | 3.1938087e-08 | 0.00012498438 | 待填写 |
| 10 | 27745 | 5.00 | 0.00065159578 | 0.0023071695 | 0.99999994 | 6.3876172e-08 | 0 | 3.1938087e-08 | 0.00012498438 | 待填写 |

最后 checkpoint 的 type affine：

| type | id | portrait scale | portrait bias | text scale | text bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| BENIN/DL | 0 | 1 | 1.4979881e-41 | 1 | -1.4940644e-41 |
| EGYPT/DL | 1 | 1.0000001 | 1.9829304e-08 | 1 | 6.6260728e-15 |
| GUINEA/DL | 2 | 1.0000014 | 1.7151837e-08 | 1 | 1.4630925e-15 |
| MAURITIUS/ID | 3 | 1.0000037 | -4.8303485e-07 | 1.0000051 | -1.0132011e-06 |
| MOZAMBIQUE/DL | 4 | 1 | -1.4885994e-41 | 1 | 1.482854e-41 |
| __GLOBAL_DEFAULT__ | 5 | 1 | 0 | 1 | 0 |
- public LB 分数：0.00362
- 结论：效果好，采用
最后 checkpoint 相对 E023 validation_008 public 输出差异：mean abs logit `32.133334`，max abs logit `146.01997`，mean abs probability `0.003970195`，max abs probability `0.99574266`。

---

## E035 - E034 two portrait patches + six overlapping text strips

- 实验编号：E035
- 日期：2026-07-11
- 状态：训练完成；10 个 validation checkpoint 已完成 public 推理。
- run：`outputs/runs/e035_e034_portrait_text6strip_gap_5ep_halfval_v1/`
- config：`configs/e035_e034_portrait_text6strip_gap_5ep_halfval.yaml`
- 初始化：加载 E034 `best.pt`；backbone、`common_head`、portrait head、group fusion 和 type affine 严格复用。仅废弃 E034 的 `text_head.*`，这是 text head 由 feature stripe 改为 GAP→Linear 的预期架构差异。
- 输入结构：
  - portrait：保留 E034 左列两张 patch，`512x480`。
  - text：canvas 右侧 `x=512:1536`；沿高度裁 6 条原始 `1024x240` strip，起点为 `0,144,288,432,576,720`，相邻重叠 `96px`。
  - text strip resize：`768x192`；每条独立通过同一个 ConvNeXt-Tiny shared backbone。
- 模型：portrait 沿用 E034 的 `common GAP + portrait GAP`；text 只使用 shared `common_head` 的 GAP→Linear，不使用 feature stripe；6 个 text logits noisy-or 成 text group logit。E034 的 group affine、type-conditioned affine 和最终 stable noisy-or 均不变。
- 类型映射与 public 默认类型：沿用 E034，`__GLOBAL_DEFAULT__=5` 且保持 identity。
- loss：`BCEWithLogitsLoss + 1e-3 * type_reg`；无其他 auxiliary loss。
- 优化：前 2,775 step 仅训练 type affine；之后 backbone `1e-5`、既有参数 `5e-5`、type affine `3e-4`，AdamW + cosine。
- 训练：5 epochs，`max_steps=27745`，每 2,775 step（约 0.5 epoch）完整验证；batch size 10；`weak` color augmentation；固定 seed 42 和 E034 相同 stratified validation split。
- checkpoint：`checkpoints/steps/validation_001_step_002775.pt` 至 `validation_010_step_027745.pt`。
- submission：`predictions/validation_001_step_002775_submission.csv` 至 `predictions/validation_010_step_027745_submission.csv`。
- 最后验证点（step 27745 / epoch 5）：
  - train loss：`0.000003`
  - validation loss：`0.001451`
  - AUC：`0.999996`
  - AuDET：`0.000004`
  - APCER@1%BPCER：`0.000170`
  - FREUID：`0.000087`
  - BPCER：`0.000125`
- public LB 分数：0.03601
- 结论：效果不好，排除条带方法

---

## E036 - E034 raw-logit rank scoring and public type recovery

- 实验编号：E036
- 日期：2026-07-11
- 状态：完成；两种 inference-only 单 checkpoint 候选均已生成。
- 起点：E034 `last.pt`（已知 probability submission public LB 0.00362）。
- 关键审计：E034 last 的 7,821 张 public probability 仅 329 个唯一值；
  raw logits 有 4,085 个唯一值。大量 `sigmoid(logit)` 精确饱和到 1，可能在
  排序型 AuDET/APCER 上产生不必要 ties。
- rank 候选：只将同一 E034 last checkpoint 的 raw logits 转为 `[0,1]`
  average rank；不改模型次序，不使用 TTA/ensemble/fold。
- rank submission：
  `outputs/runs/e034_e023_type_conditioned_affine_5ep_halfval_v1/predictions/e036b_e034_last_rank_submission.csv`
- type recovery：用五类证件各 200 张训练图的 `16x10` RGB 版式特征训练
  multinomial logistic regression；20% 分层留出准确率 100%。public 预测类型
  分布为 BENIN 1713、EGYPT 996、GUINEA 1652、MAURITIUS 1727、MOZAMBIQUE
  1733，平均置信度 0.9508。
- type-aware 候选：E034 validation 1 checkpoint 使用上述 public type 元数据，
  真正启用其 type affine；相对同 checkpoint default-type 输出 Spearman
  0.998280，probability MAE `3.88e-5`。
- type-aware submission：
  `outputs/runs/e034_e023_type_conditioned_affine_5ep_halfval_v1/predictions/e036_type_aware_validation_001_submission.csv`
- public LB 分数：E034 last raw-logit rank `0.00383`；type-aware validation 1 未提交。
- 结论：优先提交 E034 last rank，先验证当前最佳模型是否受 sigmoid ties 限制；
  type-aware 变化较小，优先级低于后续 E038。

---

## E037 - E034 full-data fusion-head continuation

- 实验编号：E037
- 日期：2026-07-11
- 状态：完成 1 epoch；half/full checkpoint、probability/rank submission 均已生成。
- run：`outputs/runs/e037_e034_full_data_heads_1ep_v2/`
- config：`configs/e037_e034_full_data_heads_1ep.yaml`
- 初始化：E034 `last.pt`。
- 数据：保留原 20% validation 仅作数值诊断，同时把全部 69,352 张标注图加入
  optimizer；不按重叠 validation 选模。
- 训练参数：冻结 ConvNeXt backbone，仅训练 2,335 个 existing/type fusion 参数；
  batch size 30，1 epoch 2,312 step，cosine LR `1e-5 -> 0`。
- half（step 1156）：train loss 0.0012770，diagnostic val loss 0.0022702。
- full（step 2312）：train loss 0.0006447，diagnostic val loss 0.0022685。
- full 相对 E034 last public raw logits：Spearman 0.999946，logit MAE 0.2029，
  max diff 1.1352；unique raw logits 4,554。
- full probability：
  `outputs/runs/e037_e034_full_data_heads_1ep_v2/predictions/validation_002_step_002312_submission.csv`
- full rank：
  `outputs/runs/e037_e034_full_data_heads_1ep_v2/predictions/validation_002_step_002312_rank_submission.csv`
- public LB 分数：未提交。
- 结论：全数据只调融合头产生了非常克制的重排；half/full Spearman
  0.99999985，因此只需保留 full 候选，优先级低于 E038。

---

## E038 - E034 full-data low-LR backbone continuation

- 实验编号：E038
- 日期：2026-07-11
- 状态：完成 half epoch 后主动暂停；checkpoint 可恢复到 full epoch。
- run：`outputs/runs/e038_e034_full_data_low_lr_1ep_v1/`
- config：`configs/e038_e034_full_data_low_lr_1ep.yaml`
- 初始化/数据：与 E037 相同，E034 last + 全部 69,352 张标注图；重叠
  validation 仅作数值健康检查。
- 优化：batch size 10；backbone LR `2e-6`，existing/type heads LR `1e-5`，
  cosine 目标总长 6,936 step。
- half（step 3468）：train loss 0.0012621，diagnostic val loss 0.0016450；
  val loss 低于 E034 last 约 0.002307 和 E037 full 0.002268，排名指标未退化。
- 相对 E034 last public raw logits：Spearman 0.999430，logit MAE 0.9713，
  max diff 6.5847，unique raw logits 4,423；变化明显大于 E037。
- probability：
  `outputs/runs/e038_e034_full_data_low_lr_1ep_v1/predictions/validation_001_step_003468_submission.csv`
- rank：
  `outputs/runs/e038_e034_full_data_low_lr_1ep_v1/predictions/validation_001_step_003468_rank_submission.csv`
- public LB 分数：half probability `0.00392`；full probability `0.00426`；
  half raw-logit rank `0.00383`。
- 结论：当前最有信息量的新训练候选。若 E034 rank 优于原 0.00362，则优先提交
  E038 rank；否则先提交 E038 probability。根据 public 结果再决定是否恢复到 full。

### E038 public 反馈更新

- E038 half/full probability 均差于 E034 0.00362，且训练越久越差；普通 BCE
  续训虽然显著降低重叠诊断 loss，却在 public 上持续过拟合现有五类模板。
- E038 type-aware 与 global-default public Spearman 0.99999996，类型 affine 的
  实际影响可忽略，不需要分别提交。
- 结论更新：排除普通全数据 BCE 续训，不再恢复或延长 E038。

---

## E039 - E034 full-data light label smoothing

- 日期：2026-07-12
- 状态：完成，排除。
- run：`outputs/runs/e039_e034_full_data_label_smooth_halfep_v1/`
- config：`configs/e039_e034_full_data_label_smooth_halfep.yaml`
- 设置：E034 last 初始化；label smoothing 0.002；backbone `1e-6`、heads
  `5e-6`；全数据 half epoch。
- 结果：train loss 0.019539；diagnostic val loss 0.004373、AUC 0.999864、
  APCER 0.000341、FREUID 0.000239。
- 相对 E034 public logits Spearman 0.949847，变化过大。
- public LB：未提交。
- 结论：即使极轻 smoothing 也会全局压缩当前高度分离的 logits 并破坏排序，排除。

---

## E040 - E034 full-data hard-pair ranking half epoch

- 日期：2026-07-12
- 状态：完成；当前最佳 public 单模型。
- run：`outputs/runs/e040_e034_full_data_hard_pair_halfep_v1/`
- config：`configs/e040_e034_full_data_hard_pair_halfep.yaml`
- loss：原 BCE + batch 内最难 50% 正负对的平滑 pairwise loss；weight 0.01、
  margin 1、temperature 2。
- 结果：train loss 0.001269；diagnostic val loss 0.002304、FREUID
  `3.19e-8`；相对 E034 public Spearman 0.999892。
- submission：
  `outputs/runs/e040_e034_full_data_hard_pair_halfep_v1/predictions/validation_001_step_003468_submission.csv`
- public LB：`0.00361`，略优于 E034 `0.00362`。
- 结论：唯一得到正向 public 反馈的新训练目标，后续 OOD 实验均从 E040 初始化。

---

## E041 - E034 sigmoid temperature saturation audit

- 日期：2026-07-12
- 状态：完成，停止温度搜索。
- T=0.90 public LB：`0.00362`，与原 T=1.0 相同。
- T=0.75 public LB：`0.00392`，明显变差。
- T=0.50：未提交；根据趋势无需提交。
- 结论：原 FP32 sigmoid 饱和强度已经接近 public 最优，更强高分 ties 会损失排序。

---

## E042 - E038 full ultra-low-LR new-seed continuation

- 日期：2026-07-12
- 状态：完成，排除。
- run：`outputs/runs/e042_e038_full_ultralow_seed2026_halfep_v1/`
- 设置：从 E038 full 初始化；seed 2026；backbone `5e-7`、heads `2e-6`；
  全数据 half epoch。
- 结果：train loss 0.000902；重叠 diagnostic val loss `5.50e-7`；相对
  E034 public Spearman 0.999206、probability MAE 0.000877。
- public LB：未提交。
- 结论：与已经退化的 E038 continuation 属于同类变化；诊断完美反而进一步说明
  记忆现有数据，排除。

---

## E043 - E040 stronger hard-pair new-seed continuation

- 日期：2026-07-12
- 状态：完成，public 已回传。
- run：`outputs/runs/e043_e040_hard_pair_stronger_seed2027_halfep_v1/`
- config：`configs/e043_e040_hard_pair_stronger_seed2027_halfep.yaml`
- 设置：E040 初始化；seed 2027；hard ratio 0.75、weight 0.02；backbone
  `5e-7`、heads `2e-6`；half epoch。
- 结果：train loss 0.001297；diagnostic val loss `5.50e-7`、FREUID 0；
  相对 E040 public Spearman 0.999968、probability MAE `5.03e-5`。
- submission：
  `outputs/runs/e043_e040_hard_pair_stronger_seed2027_halfep_v1/predictions/validation_001_step_003468_submission.csv`
- public LB：`0.00366`。
- 结论：比 E040 `0.00361` 略差；hard-pair 强度已经越过最佳点，停止增加
  pairwise 权重。

---

## E044c - E040 2% patch evidence dropout

- 日期：2026-07-12
- 状态：完成，public 已回传；p=0.15 和 p=0.05 的早期 run 因过强已中止，
  不可提交。
- run：`outputs/runs/e044c_e040_patch_dropout_p02_seed2028_halfep_v1/`
- config：`configs/e044c_e040_patch_dropout_p02_seed2028_halfep.yaml`
- 设置：训练时独立屏蔽 2% region logits，并保证 portrait/text 每组至少保留一处
  证据；推理/验证自动关闭；保留 E040 hard-pair loss。
- 结果：dropout train loss 0.095586；关闭 dropout 后 diagnostic val loss
  0.000939、FREUID 0；相对 E040 public Spearman 0.997754。
- submission：
  `outputs/runs/e044c_e040_patch_dropout_p02_seed2028_halfep_v1/predictions/validation_001_step_003468_submission.csv`
- public LB：`0.00305`，显著优于 E040 `0.00361`，当前最佳。
- 结论：变化较大但未损害现有边界，并显著改善 public；成为新的主方向，继续做
  dropout 强度和随机种子稳定性扫描。

---

## E045 - E040 weak layout jitter

- 日期：2026-07-12
- 状态：完成，public 已回传。
- run：`outputs/runs/e045_e040_weak_layout_seed2029_halfep_v1/`
- config：`configs/e045_e040_weak_layout_seed2029_halfep.yaml`
- augmentation：weak color jitter + 80% 概率的 ±3% translation、0.97–1.03
  scale、±1° rotation；无透视、裁剪或强颜色变化。
- 结果：train loss 0.000834；diagnostic val loss `5.50e-7`、FREUID 0；
  相对 E040 public Spearman 0.999485、probability MAE 0.001045。
- submission：
  `outputs/runs/e045_e040_weak_layout_seed2029_halfep_v1/predictions/validation_001_step_003468_submission.csv`
- public LB：`0.00432`。
- 结论：比 E040/E044c 明显变差；这种全图几何扰动破坏了有效证据，排除。

---

## E046 - E040 1% patch evidence dropout

- 日期：2026-07-13
- 状态：完成，public 已回传。
- run：`outputs/runs/e046_e040_patch_dropout_p01_seed2028_halfep_v1/`
- config：`configs/e046_e040_patch_dropout_p01_seed2028_halfep.yaml`
- 设置：除 `region_dropout_p=0.01` 外与 E044c 对齐，同为 seed 2028、E040
  初始化、全数据 half epoch。
- 结果：train loss `0.037942`；diagnostic val loss `0.001134`；相对 E040
  public Spearman `0.999343`、probability MAE `0.001517`。
- 机制：相对 E040 的 logit 增量与 E044c 高度同向，但中位幅度约为 2% 的
  `1/2.14`；属于 private 风险更低的保守剂量。
- submission：
  `outputs/runs/e046_e040_patch_dropout_p01_seed2028_halfep_v1/predictions/validation_001_step_003468_submission.csv`
- public LB：`0.00328`。
- 结论：优于 E040 `0.00361`，但明显弱于 2%；dropout 收益存在剂量关系，
  1% 正则不足。

---

## E047 - E040 2% patch evidence dropout new seed

- 日期：2026-07-13
- 状态：完成，public 已回传。
- run：`outputs/runs/e047_e040_patch_dropout_p02_seed2030_halfep_v1/`
- config：`configs/e047_e040_patch_dropout_p02_seed2030_halfep.yaml`
- 设置：E044c 的严格新随机种子复现，seed 2030；其余训练参数不变。
- 结果：train loss `0.078821`；diagnostic val loss `0.000811`；相对 E040
  public Spearman `0.998725`。
- 跨种子审计：与 E044c public Spearman `0.998974`、probability MAE
  `0.000431`；两次相对 E040 的 logit 改变方向 `99.81%` 一致。类型内
  Spearman 均不低于 `0.9980`，机制可复现，尾部仍保留可测的 seed 方差。
- submission：
  `outputs/runs/e047_e040_patch_dropout_p02_seed2030_halfep_v1/predictions/validation_001_step_003468_submission.csv`
- public LB：`0.00300`。
- 结论：跨 seed 复现并略优于 E044c `0.00305`；2% region dropout 是稳定
  主方向，不再浪费提交次数做随机种子复现。

---

## E048 - E040 3% patch evidence dropout

- 日期：2026-07-13
- 状态：完成，public 已回传。
- run：`outputs/runs/e048_e040_patch_dropout_p03_seed2028_halfep_v1/`
- config：`configs/e048_e040_patch_dropout_p03_seed2028_halfep.yaml`
- 设置：seed 2028、E040 初始化，仅把 `region_dropout_p` 提到 `0.03`。
- 结果：train loss `0.121309`；diagnostic val loss `0.000967`；相对 E040
  public Spearman `0.997797`、probability MAE `0.003344`。
- 与 E044c：public Spearman `0.999914`、probability MAE `0.000194`；相对
  E040 的增量 Pearson `0.994843`、方向 `99.987%` 一致。它是 2% 的略强
  剂量，没有进入已中止 5% run 的新失真模式。
- submission：
  `outputs/runs/e048_e040_patch_dropout_p03_seed2028_halfep_v1/predictions/validation_001_step_003468_submission.csv`
- public LB：`0.00305`。
- 结论：与 E044c 2% 完全相同，没有额外收益；region dropout 最优区间已定位
  在 2% 附近，停止继续扫该强度。

---

## E049 - E044c 1% dropout ultra-low-LR continuation

- 日期：2026-07-13
- 状态：完成，public 已回传。
- run：`outputs/runs/e049_e044c_patch_dropout_p01_seed2031_ultralow_halfep_v1/`
- config：`configs/e049_e044c_patch_dropout_p01_seed2031_ultralow_halfep.yaml`
- 设置：从 E044c 再续 half epoch，seed 2031、region dropout 1%；backbone
  `5e-7`、heads `2e-6`。
- 结果：train loss `0.038352`；diagnostic val loss `0.001624`；相对 E044c
  public Spearman `0.999706`、probability MAE `0.000457`，median/p90/p99
  rank shift 为 `7/53.5/157`。
- 审计：第二阶段增量与第一阶段 E040→E044c 增量 Pearson `0.9340`，且
  `97.15%` 同方向，主要是继续放大已有五类模板的证据。
- submission：
  `outputs/runs/e049_e044c_patch_dropout_p01_seed2031_ultralow_halfep_v1/predictions/validation_001_step_003468_submission.csv`
- public LB：`0.00339`。
- 结论：再次确认第二阶段 continuation 伤 public；彻底停止该方向。

---

## E050 - shared/specialized head residual dropout

- 日期：2026-07-13
- 状态：完成，public 已回传；当前最佳。
- run：`outputs/runs/e050_e040_patch_dropout_p02_head_residual_p05_seed2032_halfep_v1/`
- config：`configs/e050_e040_patch_dropout_p02_head_residual_p05_seed2032_halfep.yaml`
- 实现：新增默认关闭的 `head_residual_dropout_p`。训练时以 5% 独立概率只
  关闭 portrait/text 专用 head，并回退到同位置 shared common head；region
  dropout 仍为 2%。验证/推理完全关闭，不新增参数，旧 checkpoint 严格兼容。
- 假设：迫使所有坐标共享的 common head 学到伪造证据，降低 private 新证件中
  portrait/text 位置改变时对现有专用 head 的依赖。
- 结果：train loss `0.081751`；相对 E040 public Spearman `0.996972`、
  probability MAE `0.003505`；median/p90/p99 rank shift `32.5/267/570.6`。
  与 E044c 的总增量 Pearson 仅 `0.7047`；扣除普通 2% dropout 增量后，残差
  有 `38.8%` 样本反向，说明产生了不同于单纯 region dropout 的探索性信号。
- submission：
  `outputs/runs/e050_e040_patch_dropout_p02_head_residual_p05_seed2032_halfep_v1/predictions/validation_001_step_003468_submission.csv`
- public LB：`0.00286`，优于 E047 `0.00300` 和 E044c `0.00305`。
- 结论：共享头泛化正则同时改善 public 与 private 假设，成为新主方向；下一轮
  扫描正则强度、拆分 portrait/text 分支，并与低比例 local splice 组合。

---

## E051/E051b - same-type bona-fide local splice

- 日期：2026-07-13
- 实现：新增默认关闭的 `same_type_bona_fide_splice`。只在训练原始 PIL 阶段，
  对 bona-fide 用同证件类型另一 bona-fide 的同坐标矩形替换 10%–25% 面积，
  成功后标为 attack；验证/推理不启用，donor 不会跨出当前训练 frame。
- 假设：低比例制造随机位置的照片/文字局部篡改，针对 private 新伪造方式，
  同类型 donor 避免模型只学“不同证件模板拼接”的捷径。
- E051：`probability=0.03`，前 200/400/600 step loss 为
  `0.2691/0.2630/0.2804`，合成样本初始巨大 BCE 主导梯度，安全中止，不生成
  submission。
- E051b run：
  `outputs/runs/e051b_e040_patch_dropout_p02_local_splice_p005_seed2033_halfep_v1/`
- E051b config：
  `configs/e051b_e040_patch_dropout_p02_local_splice_p005_seed2033_halfep.yaml`
- E051b 设置：把 bona-fide splice 概率降到 `0.005`；half epoch 期望约 100 个
  合成样本；保留 E040 初始化与 2% region dropout。
- E051b 结果：train loss 从早期约 `0.143` 平滑降到最终 `0.105104`；相对
  E040 public Spearman `0.996531`、probability MAE `0.002840`；相对 E044c
  Spearman `0.999282`，但 p99 rank shift 扩到 `699`，且 public probability
  唯一值 `308`；扣除普通 2% dropout 后有 `30.1%` 样本残差反向，不是简单
  增加 sigmoid 饱和。
- submission：
  `outputs/runs/e051b_e040_patch_dropout_p02_local_splice_p005_seed2033_halfep_v1/predictions/validation_001_step_003468_submission.csv`
- public LB：`0.00305`。
- 结论：没有改善 2% dropout 的 public，但也未造成代价；保留其 private 新
  伪造方式价值，并测试与 E050 共享头正则的单模型组合。
