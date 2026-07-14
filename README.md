# FREUID 2026 document-fraud research archive

> **项目定位：** 这个仓库既保存 FREUID Challenge 2026 的 E050 单模型复现，
> 也作为一个可长期学习的高分辨率证件欺诈检测研究档案。它有意保留失败实验、
> 中间配置、诊断工具和设计决策，而不是只包含一次比赛提交所需的最小代码。

最终 checkpoint、官方数据布局和原生 Python 推理命令见
[REPRODUCIBILITY.md](REPRODUCIBILITY.md)。详细模型公式、E027 之后的实验演化、
失败原因和最终 E050 训练流程见 [`report/`](report/) 中的技术报告。

## 建议阅读顺序

1. [`report/freuid_technical_report.pdf`](report/freuid_technical_report.pdf)：从
   输入切块、模型公式、损失函数到 E027--E051 的完整技术复盘。
2. [`EXPERIMENTS.md`](EXPERIMENTS.md)：逐实验的运行记录、路径、指标和结论。
3. [`configs/`](configs/)：每个实验的可执行超参数；重点比较 E023、E034、
   E040、E044c 和 E050。
4. [`src/model.py`](src/model.py)、[`src/train.py`](src/train.py) 和
   [`src/dataset.py`](src/dataset.py)：分别对应模型前向、训练目标与数据变换。
5. [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)：下载发布权重并复现最终推理。

## 项目目标

本项目最初用于参加 Kaggle 比赛 **The FREUID Challenge 2026 - IJCAI-ECAI**，
现在同时保留为个人研究与学习项目。
任务是身份文件欺诈检测：根据证件图像判断样本是真实/正常（bona fide），
还是欺诈/伪造/攻击（attack）。

官方赛事入口：[IJCAI-ECAI 2026 Competitions](https://2026.ijcai.org/competitions/)

当前 baseline 使用 `timm` 提供的 **ConvNeXt-Tiny** 完成二分类。
主要关注的评价指标为：

- AUC
- AuDET
- APCER@1%BPCER

通过 `train_sample` 图像抽样核验，当前按 `label=0` 为 bona fide、
`label=1` 为 attack 处理。提交列将输出 attack 概率；正式提交前仍需
与 Kaggle Evaluation 页的精确口径做最终核对。

## 当前数据概览

原始数据保存在 `data/`，初始化时观察到：

- `train_labels.csv`：69,352 行，字段为
  `id,image_path,label,is_digital,type`
- `train_sample_labels.csv`：13 行，字段与训练标签相同
- `sample_submission.csv`：142,818 行，字段为 `id,label`
- `train/train/`：69,352 张 JPEG 图像
- `train_sample/train_sample/`：13 张 JPEG 图像
- `public_test/public_test/`：7,821 张 JPEG 图像

官方 IJCAI 竞赛页说明 preliminary phase 使用 7,821 张验证图，
final phase 使用 134,997 张测试图；两者之和正好是 submission 的
142,818 行，因此本地仅包含 preliminary public test 是预期情况。

当前解压目录存在双层同名目录。例如 CSV 中的
`train/example.jpeg` 实际位于 `data/train/train/example.jpeg`。
代码需要显式处理该路径结构，且不得移动或修改原始数据。

## 项目结构

```text
.
├── configs/                  # YAML 等实验配置
├── data/                     # 原始比赛数据，只读使用
├── notebooks/                # 数据探索与可视化
├── outputs/
│   ├── runs/                 # 每次训练一个完全独立的运行目录
│   │   └── <run_id>/
│   │       ├── checkpoints/  # 当前 run 的 best.pt 和 last.pt
│   │       ├── predictions/  # 当前 run 对应的推理结果
│   │       ├── config.yaml   # 初始有效配置快照
│   │       ├── events.jsonl  # 启动与恢复事件
│   │       ├── metrics.jsonl # 每个 epoch 的指标
│   │       ├── run.json      # 环境、设备和模型元数据
│   │       └── train.log     # 当前 run 的文本日志
│   └── shared/               # 跨 run 共享且不属于单次训练的资源
│       ├── data_audit.json
│       └── model_cache/      # 预训练模型权重缓存
├── src/
│   ├── dataset.py            # Dataset、图像读取与路径解析
│   ├── model.py              # ConvNeXt-Tiny baseline
│   ├── train.py              # 训练入口
│   ├── infer.py              # 推理与 submission 生成入口
│   ├── metrics.py            # 本地验证指标
│   ├── audit_data.py         # 只读数据完整性与图像属性审计
│   └── utils.py              # 随机种子、目录和日志工具
├── EXPERIMENTS.md            # 实验日志；每次实验或发现都要更新
├── PROGRESS.md               # 当前进度；重新开始工作时优先阅读
├── TODO.md                   # 下一步任务清单
├── README.md                 # 项目说明
└── requirements.txt          # Python 依赖
```

## 环境安装

以下命令目前是项目约定，后续可按实际 CUDA/PyTorch 环境调整：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

当前环境已经安装并验证：

- Python 3.12
- PyTorch 2.9.0+cu128
- torchvision 0.24.0+cu128
- CUDA runtime 12.8 / cuDNN 9.10
- NVIDIA RTX 3080 12GB，驱动 572.61
- timm 1.0.27
- Jupyter、Albumentations、Matplotlib、Seaborn

预训练权重使用 `convnext_tiny.fb_in1k`，从 Meta 官方公共文件源下载，
缓存在 `outputs/shared/model_cache/`。这样不依赖当前不可达的
Hugging Face。

## 训练与推理

重新生成只读数据审计报告：

```powershell
python -m src.audit_data
```

只加载训练/验证各一个 batch，不初始化模型或训练：

```powershell
python -m src.train --config configs/baseline.yaml --smoke-test
```

正式训练入口：

```powershell
python -m src.train --config configs/baseline.yaml
```

每次执行都会自动创建类似下面的独立目录：

```text
outputs/runs/20260609_173000_123456_convnext_tiny_baseline/
```

如需指定可读的 run ID：

```powershell
python -m src.train `
  --config configs/baseline.yaml `
  --run-id baseline_fold0
```

若指定目录已存在，程序会拒绝覆盖；继续该实验应使用 `--resume`。

从中断 checkpoint 恢复：

```powershell
python -m src.train `
  --config configs/baseline.yaml `
  --resume outputs/runs/<run_id>/checkpoints/last.pt
```

恢复会继续写原 run，并额外保存 `resume_config_<时间>.yaml`；
初始 `config.yaml` 和 `run.json` 不会被覆盖。

推理当前 public test 并生成完整 submission：

```powershell
python -m src.infer `
  --config configs/baseline.yaml `
  --checkpoint outputs/runs/<run_id>/checkpoints/best.pt
```

默认输出到该 run 的
`outputs/runs/<run_id>/predictions/submission.csv`。
也可以用 `--output` 显式指定其他文件。

当前只有 7,821 张 public-test 图像可用。推理脚本会：

1. 保持 `sample_submission.csv` 的 142,818 行及原始 ID 顺序。
2. 用模型概率覆盖 7,821 个 public-test ID。
3. 对尚未发布且当前不计分的 134,997 个 private-test ID 填固定值。

默认 private 占位值为 `0.0`，由配置中的
`inference.private_fill_value` 控制，也可在命令行覆盖：

```powershell
python -m src.infer `
  --config configs/baseline.yaml `
  --checkpoint outputs/runs/<run_id>/checkpoints/best.pt `
  --private-fill-value 0.5
```

调试时可添加 `--max-batches 2`。此时尚未处理的 public ID 也会保留
占位值，脚本会明确警告该调试文件不可提交。

Dataset/DataLoader、分层验证划分、训练/验证循环、AMP、checkpoint、
恢复训练、基础指标和本地 public-test 推理均已实现。

当前 AuDET 按线性 DET 曲线积分实现，即以 BPCER 为横轴、APCER 为纵轴
做梯形积分，数值越低越好，且在线性坐标下等于 `1 - AUC`。若官方
evaluator 使用 normal-deviate 坐标或 partial DET，需要替换为官方实现。

官方组合指标为：

```text
g_audet = 1 - AuDET
g_apcer = 1 - APCER@1%BPCER
FREUID = 1 - 2 * g_audet * g_apcer / (g_audet + g_apcer)
```

FREUID 越低越好；训练会按最低 validation FREUID 保存 `best.pt`。
验证指标直接使用 FP32 raw logits 计算 ROC 排序，避免 AMP/FP16 sigmoid
在高置信度区域产生大量相同的 `1.0`，从而破坏 APCER@1%BPCER。

## Baseline v1

首个完整 ConvNeXt-Tiny baseline 已运行：

- run：`outputs/runs/baseline_v1/`
- 训练：10 epochs，224×224，batch size 32，AMP，4 workers
- 最佳 checkpoint：epoch 4
- validation AUC：0.9999967
- validation AuDET：0.0000033
- validation APCER@1%BPCER：0.0001704
- validation FREUID：约 0.0000868
- public FREUID：0.21614
- submission：`outputs/runs/baseline_v1/predictions/submission.csv`

该验证分数异常接近完美，不能直接视为可靠泛化结果。审计确认没有精确
重复文件或训练/验证 ID 交集；严格 pHash group split 的单轮 AUC 仍为
0.999669。当前更可能是攻击生成流程留下了稳定的视觉痕迹。

## 当前验证策略

- 固定随机种子 `42`。
- 快速 baseline 可按 `type × label` 随机分层，保留 20% validation。
- 跨类型诊断使用 leave-one-type-out 五折：每折完整留出一种证件类型。
- `configs/type_5fold.yaml` 使用 batch size 64、每折 3000 optimizer
  steps、每 100 steps 完整验证、恒定 learning rate 1e-4。
- 初始增强只使用轻度 ColorJitter，不使用水平翻转和随机裁剪，
  避免镜像文字或裁掉局部欺诈线索。
- pHash 分组仍可用于模板隔离，但不能替代跨类型或 source-group 验证。

运行五折训练：

```powershell
python -m src.train_cv `
  --config configs/type_5fold.yaml `
  --cv-id type_5fold_steps_v2
```

每折写入独立的 `outputs/runs/<cv_id>_fold.../`，五折汇总写入
`outputs/cv/<cv_id>/summary.json`。

五折完成后执行集成推理：

```powershell
python -m src.infer_cv `
  --config configs/type_5fold.yaml `
  --cv-id type_5fold_steps_v2 `
  --checkpoint-kind best
```

五个 fold 的独立 submission 保存在各自 run 的 `predictions/`，最终均值
文件默认为 `outputs/cv/type_5fold_steps_v2/submission_best_mean.csv`。
将 `--checkpoint-kind` 改为 `last` 可生成
`submission_last_mean.csv`，且不会覆盖 best 预测。

## 指标曲线

每次训练正常完成后，会在对应 run 下自动生成：

```text
outputs/runs/<run_id>/plots/
├── dashboard.png
├── train_loss.png
├── learning_rate.png
├── validation_freuid.png
├── ...其余所有数值指标曲线
└── manifest.json
```

step 训练以 step 为横轴，旧 epoch 训练自动以 epoch 为横轴。旧指标文件
缺少 FREUID 时，会根据 AuDET 和 APCER 自动补算后绘图。

五折汇总还会生成：

```text
outputs/cv/<cv_id>/plots/
├── best_fold_metrics.png
├── folds_validation_freuid.png
├── folds_validation_auc.png
└── ...其余五折对比曲线
```

为已有输出批量补画：

```powershell
python -m src.plot_metrics --all
```

也可以只处理指定目录：

```powershell
python -m src.plot_metrics `
  --run outputs/runs/<run_id> `
  --cv outputs/cv/<cv_id>
```

复查 checkpoint 的验证预测与分组指标：

```powershell
python -m src.audit_validation `
  --checkpoint outputs/runs/<run_id>/checkpoints/best.pt
```

运行低分辨率 shortcut 对照：

```powershell
python -m src.audit_shortcuts --image-size 16
python -m src.audit_shortcuts `
  --image-size 32 `
  --output outputs/shared/low_resolution_32px_shortcut_audit.json
```

## 工作约定

每次完成代码修改、实验或发现问题后：

1. 更新 `PROGRESS.md`，说明当前状态、发现和下一步。
2. 更新 `EXPERIMENTS.md`；即使实验失败，也记录参数、结果和原因。
3. 对照 `TODO.md` 更新任务状态。
