# FREUID EdgeDoc 交接

> 更新日期：2026-06-16（Asia/Shanghai）

## 本次目标

在 FREUID 上复现 EdgeDoc，并按以下约束改造：

- 使用仓库内 EdgeDoc 论文和源码。
- 使用 Noiseprint++ 生成 EdgeDoc 输入，并兼容此前保存的 Noiseprint++ 数组。
- 去掉 U-Net 解码器、分割头和分割损失，只保留分类。
- 分类模型输出 raw logits，训练使用 `BCEWithLogitsLoss`。
- Noiseprint++ 输入可以按原始 H×W 全尺寸保存到本地。
- 不使用五折训练，只做一次可复现的分层训练/验证划分。
- 输出与此前一致的概率文件：`public_scores.csv` 和 `submission.csv`，列为 `id,label`。

## 已实现文件

```text
configs/edgedoc.yaml
src/edgedoc_model.py
src/train_edgedoc.py
HANDOFF.md
```

### 模型

`src/edgedoc_model.py` 中的 `EdgeDocClassifier`：

- 使用 `timm` 的 `edgenext_xx_small`。
- 输入为 2 通道。
- 保留 EdgeNeXt 编码器。
- 使用最后一级特征、全局平均池化和线性层做二分类。
- 不包含 decoder、mask head 或 sigmoid。
- `forward()` 返回 shape 为 `[B]` 的 logits。

参数量实测约 1,157,665。

### 输入缓存

默认输入遵循论文第 2.4 节：

```text
channel 0 = 原图绿色通道 / 256
channel 1 = Noiseprint++
```

每张图保存为：

```text
outputs/edgedoc/cache/train/<id>.npz
outputs/edgedoc/cache/test/<id>.npz
```

NPZ 内字段为 `input`，shape 是 `[2,H,W]`，dtype 是 `float16`。H、W 保留原图尺寸。

缓存逻辑优先查找已有文件：

```text
<id>_noiseprint.npy
<id>.npy
<id>_noiseprint.npz
<id>.npz
```

默认已有 Noiseprint++ 目录：

```text
outputs/trufor/noiseprint_only
```

找不到已有数组时，直接加载：

```text
Trufor/repo/TruFor-main/TruFor_train_test/pretrained_models/noiseprint++/noiseprint++.th
```

这里只构建 17 层 Noiseprint++ DnCNN，不加载完整 TruFor。

## 论文与发布代码差异

论文明确写的是“绿色通道 + Noiseprint++”。

发布代码先拼接：

```text
[TruFor mask, confidence, Noiseprint++, green]
```

但随后使用 `x[:,1:3]`，实际送入的是：

```text
[confidence, Noiseprint++]
```

当前实现默认按论文和本次需求使用 `[green, Noiseprint++]`。如果后续要严格复刻发布代码输入，需要额外运行完整 TruFor 生成 confidence map，不能只用 Noiseprint++ 权重。

## 训练设计

- 标签：`0=bona fide`，`1=attack`。
- 损失：`torch.nn.BCEWithLogitsLoss`。
- 可按训练集比例自动设置 `pos_weight`。
- 划分：一次 `train_test_split`。
- 分层优先使用 `type + label`；小型 smoke cache 中某个组合不足 2 张时退化为按 `label` 分层。
- 优化器：AdamW。
- 学习率调度：CosineAnnealingLR。
- 模型选择：最低 validation loss。
- 不存在 KFold、fold checkpoint 或概率均值集成。

全尺寸缓存不会直接强迫全尺寸训练。默认训练读取缓存后缩放到 `512×512`，避免 RTX 3080 12GB 在约 `1000×1585` 输入上反向传播时显存失控。将 `train.image_size` 设为 `0` 可保留全尺寸张量，但这时必须使用 batch size 1，并自行处理不同尺寸无法组成 batch 的问题。

## 正式运行命令

环境：

```powershell
.\.venv\Scripts\python.exe -c "import torch,timm; print(torch.__version__, torch.cuda.is_available(), timm.__version__)"
```

生成全部训练缓存：

```powershell
.\.venv\Scripts\python.exe -m src.train_edgedoc cache-train --config configs\edgedoc.yaml --device cuda:0
```

生成全部 public-test 缓存：

```powershell
.\.venv\Scripts\python.exe -m src.train_edgedoc cache-test --config configs\edgedoc.yaml --device cuda:0
```

单次划分训练：

```powershell
.\.venv\Scripts\python.exe -m src.train_edgedoc train --config configs\edgedoc.yaml --device cuda:0
```

推理并生成概率：

```powershell
.\.venv\Scripts\python.exe -m src.train_edgedoc infer --config configs\edgedoc.yaml --device cuda:0
```

也可以连续执行全部阶段：

```powershell
.\.venv\Scripts\python.exe -m src.train_edgedoc all --config configs\edgedoc.yaml --device cuda:0
```

缓存阶段可以中断后重跑，已存在的 `<id>.npz` 会跳过。

## 正式输出

默认正式目录：

```text
outputs/edgedoc/
  best.pt
  history.csv
  train_split.csv
  validation_split.csv
  public_scores.csv
  submission.csv
  manifest.json
  cache/
    train/
    test/
```

`public_scores.csv` 只包含本地 7,821 张 public-test 图像：

```csv
id,label
0009cd06cf8c426789aa58b2b05c60d2,0.123
```

`submission.csv` 保持 sample submission 的 142,818 行。当前不存在图像的 private ID 默认填 `0.0`，由 `inference.private_fill_value` 控制。

## 已完成验证

以下检查均已通过：

- `py_compile` 通过。
- `EdgeDocClassifier(pretrained=False)` 前向通过，输入 `[2,2,128,128]`，输出 `[2]`。
- 对 20 张真实 FREUID 训练图生成了全尺寸缓存。
- 缓存 shape 示例：
  - `[2,875,1387]`
  - `[2,1000,1585]`
- 绿色通道范围约 `[0,0.996]`。
- Noiseprint++ 范围示例约 `[-1.65,1.12]`。
- 现有 `<id>_noiseprint.npy` 可正常读取。
- 20 张缓存完成 1 epoch 的 `BCEWithLogitsLoss` 训练。
- 2 张 public-test 图完成推理。
- `public_scores.csv` 和 142,818 行 `submission.csv` 成功生成。

烟雾测试使用：

```text
20 张训练图
2 张测试图
128×128
1 epoch
不加载 ImageNet 预训练权重
```

它只能证明流程连通，指标和 checkpoint 没有实验意义。烟雾产物位于：

```text
outputs/edgedoc_smoke/
```

不要把其中的 `best.pt` 或 `submission.csv` 当正式结果。

## 磁盘与耗时

20 张训练缓存共约 72.4 MB，平均约 3.62 MB/张。按该均值粗略外推：

- 69,352 张训练图约 251 GB。
- 7,821 张 public-test 图约 28 GB。
- 合计约 279 GB。

实际大小取决于图像尺寸和 NPZ 压缩率。正式全量缓存前必须确认目标磁盘至少有约 300 GB 可用空间，并预留 checkpoint、临时文件和文件系统开销。

本机实测 Noiseprint++ 缓存速度约 1.5 张/秒，但全量运行仍需要数小时，并会产生大量小文件。缓存支持续跑。

## 预训练权重注意

`configs/edgedoc.yaml` 默认：

```yaml
model:
  pretrained: true
```

这与发布训练代码一致，但本机 torch cache 中目前没有 EdgeNeXt-XX-Small 的 ImageNet 权重。首次正式训练可能需要联网下载。离线验证可以使用：

```powershell
.\.venv\Scripts\python.exe -m src.train_edgedoc train --no-pretrained ...
```

这不属于严格复现，只适合连通性检查。

## 当前数据与环境

```text
训练 CSV：data/train_labels.csv，69,352 行
训练图：data/train/train，69,352 张
public-test 图：data/public_test/public_test，7,821 张
sample submission：142,818 行
PyTorch：2.9.0+cu128
timm：1.0.27
CUDA：可用
GPU：RTX 3080 12GB
```

## 下一步建议

1. 先检查磁盘空间，再生成全量训练和测试缓存。
2. 确认 EdgeNeXt 预训练权重可下载或已放入 torch cache。
3. 按默认 512 输入跑正式单次划分训练。
4. 检查 `history.csv` 的 validation loss、AUC、APCER@1%BPCER 和 FREUID。
5. 用 `infer` 生成正式概率文件，再提交 `outputs/edgedoc/submission.csv`。

## Git 状态注意

工作区原本已有大量未提交修改和实验文件。本次没有回滚或覆盖这些改动。不要执行：

```text
git reset --hard
git clean
```

本次新增的核心文件尚未提交。
