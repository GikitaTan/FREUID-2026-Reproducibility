# 项目进度

## 2026-07-13 E046-E051b public 反馈

- public LB：E047 p=2% 新 seed `0.00300`、E046 p=1% `0.00328`、E050
  shared-head residual dropout `0.00286`、E051b local splice `0.00305`、
  E048 p=3% `0.00305`、E049 continuation `0.00339`。
- E047 跨 seed 复现 E044c `0.00305`，确认 2% region dropout 稳定；不再做
  随机种子复现。1% 正则不足，3% 无额外收益，停止 region dropout 强度扫描。
- E050 成为当前最佳，说明训练时让 portrait/text 专用头偶尔回退 shared common
  head 能减少已知版式依赖；下一轮集中扫描 2.5%/10% 强度并拆分两个分支。
- E051b 与 2% baseline 持平，保留 private 新伪造方式价值；下一轮只测试一次
  E050 + 0.5% local splice 单模型组合，不继续扫描 splice 概率。
- E049 再次验证 continuation 退化；停止所有同类二阶段续训。

## 2026-07-13 E046-E051b dropout 与 private OOD 扫描

- 完成 patch evidence dropout 剂量与随机种子扫描：E046 p=1%、E047 p=2%
  新 seed、E048 p=3%。E047 与当前最佳 E044c 的 public Spearman 为
  `0.998974`、probability MAE 为 `0.000431`，两次相对 E040 的改变方向
  `99.81%` 一致，确认 2% 机制不是单次随机偶然。
- E048 与 E044c Spearman `0.999914`，是同方向略强剂量；p=3% 仍稳定，
  而历史 p=5%/15% 保持中止。
- 完成 E049：从 E044c 以 1% dropout 和超低 LR 再续 half epoch；相对 E044c
  Spearman `0.999706`，97.15% 继续放大首阶段方向。鉴于普通 continuation 的
  public 历史退化，降为最后/可选诊断。
- 新增 `head_residual_dropout_p` 并完成 E050：训练时专用 portrait/text head
  偶尔回退 shared common head，推理关闭且不新增参数；用于 private 新证件布局。
- 新增同类型 bona-fide local splice。E051 的 3% 强度因合成样本主导梯度在
  step 600 中止；E051b 降到 0.5%，half epoch 约 100 个合成样本，最终 train
  loss `0.105104`，正常完成，用于 private 新局部伪造方式。
- E046/E047/E048/E049/E050/E051b 均已生成完整 submission；逐份验证
  142,818 行、ID 顺序、7,821 public、134,997 private placeholder、NaN/范围
  全部通过。
- 新增 region dropout、head residual dropout 和 local splice 回归覆盖；18 项
  unittest、Ruff、compileall、`git diff --check` 全部通过，旧 E040 checkpoint
  可严格加载。

## 2026-07-13 E043-E045 public 反馈

- E043 stronger hard-pair、E045 weak-layout、E044c 2% patch dropout public LB
  分别为 0.00366、0.00432、0.00305。
- stronger hard-pair 超过 E040 最佳强度后轻微退化；停止继续增加 pairwise 权重。
- weak-layout 虽符合新证件 OOD 假设，但 public 代价过大，不作为主模型方向。
- 2% patch dropout 相对 E040 0.00361 提升约 15.5%，成为当前最佳，并同时
  降低固定 patch/已知版式依赖；下一轮集中做 1%/2%新 seed/3% 强度与保守收尾。

## 2026-07-12 public 反馈与 private OOD 实验

- public LB 反馈：E034/E038 rank 均 0.00383；E038 half/full probability 分别
  0.00392/0.00426；E034 temperature 0.90/0.75 分别 0.00362/0.00392；
  E040 hard-pair 0.00361，成为当前最佳。
- 结论：普通全数据 BCE 续训越久越差；更强 sigmoid ties 也变差；停止这两类搜索。
- 新增 batch hard-pair ranking loss；低权重 E040 获得唯一正向 public 反馈。
- E039 label smoothing 诊断与 public 排序变化过大，排除。
- E042 新 seed 超低 LR 普通续训继续记忆现有数据，排除。
- 完成 E043 stronger hard-pair：相对 E040 Spearman 0.999968，待 public。
- 新增 region evidence dropout；p=0.15/0.05 过强并在早期安全停止，p=0.02
  完成且关闭 dropout 后诊断 FREUID 0，作为 private 新伪造位置候选。
- 新增 `weak_layout`：轻平移/缩放/旋转，不使用强几何破坏；E045 完成且诊断
  FREUID 0，作为 private 新证件布局候选。
- 新增可强制关闭 public type metadata 的推理开关；确认 E038 type-aware/default
  几乎完全一致，无需重复提交。
- 16 项回归测试、Ruff、compileall、真实 highres batch smoke test通过。

## 2026-07-11 E036-E038 单模型提分实验

- 审计确认 E034 的 public type affine 实际一直走 identity default，0.00362 的
  提升主要来自低 LR 续训；后续不再堆无 public 元数据支撑的校准头。
- 发现 E034 last public sigmoid 概率只有 329 个唯一值，而 raw logits 有
  4,085 个；新增 raw-logit rank submission，避免排序指标被数值饱和 ties 限制。
- 新增低分辨率证件版式分类器与 public metadata sidecar；五类分层留出准确率
  100%，支持 type-conditioned 单模型真实走对应类型分支。
- 新增 `include_validation_in_training`，用于最终 leaderboard continuation 把全部
  69,352 张标注图交给 optimizer；重叠 validation 明确只作数值诊断。
- E037 从 E034 last 出发冻结 backbone、全数据只调融合头 1 epoch；full public
  raw-logit Spearman vs E034 为 0.999946，变化较小。
- E038 从 E034 last 出发以 backbone 2e-6 / heads 1e-5 训练 half epoch；
  diagnostic val loss 0.001645，public raw-logit Spearman vs E034 为 0.999430，
  是当前优先 public 验证的新训练候选。
- 新增从保存的 raw-logit debug CSV 无 GPU 生成 probability/rank 完整 submission
  的工具，并逐字节验证与标准 inference rank 输出一致。
- 修复 step-based 训练在中途 validation 后吞吐日志分子未重置的问题。
- 14 项回归测试、compileall 和 submission 完整性检查通过。

## 2026-07-10 全项目代码审查与修复

- 通读主训练/推理、CV、指标、绘图、EdgeDoc、TruFor、线性校准器与脚本。
- 修复 NumPy 1.x 下 `np.trapezoid` 不存在、导致验证指标直接失败的问题。
- 修复高分辨率 NHWC 特征图在空间尺寸大于 16 时可能被当作 NCHW 的问题。
- 合并重复的 timm 构建、局部 logit 聚合和 noisy-or 实现，并补充 patch、
  augmentation、DataLoader 与 auxiliary loss 配置校验。
- checkpoint 新增 AMP GradScaler 状态；恢复扩展训练时，余弦 scheduler 会采用
  新的目标步数/epoch 数，不再被旧 checkpoint 的 `T_max` 静默覆盖。
- 验证只对确实缺少双类别的小型 debug 集返回 NaN，不再吞掉其他 `ValueError`。
- EdgeDoc 恢复优先复用 `noiseprint.existing_dirs` 的既有 Noiseprint++ 数组，
  避免无意义地重新运行大模型；补充 cache shape 与 submission 校验。
- TruFor head 的纯 infer 阶段不再加载完整 TruFor，features 阶段完成后也及时释放
  主模型显存。
- 线性校准器禁用不必要的预训练权重下载，修复 CPU 上 best state 未 clone 的风险，
  并补充复用 logit、public 覆盖和 submission 完整性校验。
- `audit_validation` 现支持普通分类器、highres region MIL 与缓存输入模型。
- 修复 FREUID=0 绘图点被放到不合理 `1e-12` 下限的问题。
- 新增 `tests/test_core_logic.py`；11 个回归测试、Ruff、compileall、真实数据
  smoke test、E023 历史 checkpoint 严格加载均通过。

## 2026-06-16 项目迁移交接

- 新增根目录 `HANDOFF.md`，用于项目移动后给新 Codex 对话恢复上下文。
- 交接内容包括：完整需求时间线、数据与环境、代码入口、关键实验/LB、
  9000-step 退化分析、TruFor/EdgeDoc 状态、Git 未提交状态、迁移检查清单
  和建议下一步。
- 当前没有主动训练任务。迁移后应先检查路径、环境、数据、checkpoint 和
  submission 完整性，不要直接恢复训练。
- `.venv` 移动后可能包含旧绝对路径，建议在新目录重新创建。
- 历史 manifest 中存在 `D:\kaggle\FREUID` 绝对路径；新位置应改用当前
  项目根目录解析，不要因此把项目移回旧路径。

## 2026-06-15 TruFor 分类头五折训练与均值推理

- 将冻结 TruFor 特征上的单次分层训练改为 5 折分层交叉验证：
  `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
- 每折均按最低 APCER@1%BPCER 选择 `best_head.pt`，APCER 并列时选择
  AuDET 更低的 epoch。
- 五折最佳 epoch：28、92、28、26、24。
- 五折 APCER@1%BPCER：0.921465、0.930324、0.919748、0.915147、
  0.935594；macro mean 为 0.924456。
- 五折 AuDET macro mean 为 0.359739，FREUID macro mean 为 0.864980。
- 每折模型分别预测 7,821 张 public-test，最终结果使用五折 sigmoid
  概率算术平均。
- 当前有效模型与逐折预测位于 `outputs/trufor_head/fold_0` 至 `fold_4`。
- 最终均值结果：
  - `outputs/trufor_head/public_scores.csv`
  - `outputs/trufor_head/submission.csv`
  - `outputs/trufor_head/cv_summary.json`
  - `outputs/trufor_head/manifest.json`
- 根目录旧的 `best_head.pt` 和 `history.csv` 属于此前单次划分实验，不参与
  当前五折均值推理。

## 2026-06-15 TruFor 分类头按 APCER 选模

- `src/train_trufor_head.py` 已改为复用 `src.metrics.compute_binary_metrics`。
- APCER@1%BPCER 的定义与项目既有实现一致：
  `label=1` 为 attack，预测规则为 `score >= threshold`；在经验 ROC 点中筛选
  `BPCER <= 0.01`，取最低 `APCER = 1 - TPR`。
- 排序指标使用 FP32 raw logits，避免 sigmoid 饱和造成并列。
- `best_head.pt` 的主选模指标改为最低 `apcer_at_1pct_bpcer`；APCER 相同时，
  使用最低 AuDET 作为次级判据。
- 复用冻结 TruFor 主体生成的 69,352 个 8 维训练特征重新训练分类头。
- 新最佳 checkpoint：epoch 45，APCER@1%BPCER `0.928450`，
  实际 BPCER `0.009998`，AuDET `0.357139`。
- 已重新生成 `outputs/trufor_head/public_scores.csv` 和
  `outputs/trufor_head/submission.csv`。

## 2026-06-11：224px 五折续训

- 当前阶段：`type_5fold_steps_v2` 已从 step 3000 续训到 step 9000，
  best/last 五折均值 submission 已生成。
- 保持配置：ConvNeXt-Tiny、224×224、batch size 64、AdamW、
  constant LR 1e-4、每 100 steps 完整验证。
- 每折新增 6000 optimizer steps，继续写入原
  `outputs/runs/type_5fold_steps_v2_fold*/` 目录。
- 恢复来源：各折原有 `checkpoints/last.pt`；历史指标、best checkpoint
  和训练曲线不会清空。
- 已确认后台训练成功启动，fold 0 从 step 3000 恢复并运行到
  `step=3100/9000`，但首次进入验证时因 Windows `WinError 1455`
  页面文件不足退出，尚未保存 step 3100 checkpoint。
- 根因是 4 个 persistent train workers 与新启动的 4 个 validation
  workers 同时加载 PyTorch/CUDA DLL，超过系统内存提交限制。
- 已恢复原 224 五折成功配置：`num_workers: 2`、
  `persistent_workers: false`，随后重新启动续训。
- 修复后已完成 fold 0 的 step 3100 完整验证并成功更新
  `metrics.jsonl` 与 `checkpoints/last.pt`，确认 `WinError 1455`
  不再复现；后台五折训练继续运行。
- 五折最终均完成到 step 9000。
- 续训后各折 best step/FREUID：
  - BENIN：4600 / 0.284257
  - EGYPT：2100 / 0.284835
  - GUINEA：2400 / 0.011886
  - MAURITIUS：6000 / 0.000312
  - MOZAMBIQUE：6900 / 0.258397
- 已重新生成并校验：
  - `outputs/cv/type_5fold_steps_v2/submission_best_mean.csv`
  - `outputs/cv/type_5fold_steps_v2/submission_last_mean.csv`
- 两份 submission 均为 142,818 行，ID 与 sample 同序，无重复、NaN
  或越界概率；未发布 private 的 134,997 行均填 0。
- step 9000 的 EGYPT FREUID 为 0.900584，说明 last 模型存在明显过拟合；
  提交优先级应为 best mean 高于 last mean。
- 9000-step best mean 的 public LB 为 0.23429，差于原 3000-step best
  mean 的 0.21050（FREUID 越低越好）。
- 已确认不是 submission 混用：旧 `submission_mean.csv` 与五个旧
  `submission.csv` 的均值逐元素一致，新 `submission_best_mean.csv`
  与五个新 `submission_best.csv` 的均值也逐元素一致。
- 新 best 实际只替换了 BENIN、MAURITIUS、MOZAMBIQUE 三折；
  EGYPT 和 GUINEA checkpoint 未变化。
- MAURITIUS 是主要风险来源：本地 FREUID 仅从 0.000374 改善到
  0.000312，但 27.6% 的 public 概率变化超过 0.1；单独替换该折造成
  ensemble 相对旧版平均绝对变化 0.02351，占全部变化的大部分。
- 长训练使成员输出更饱和、模型间相关性更高：public 上平均 fold
  标准差从 0.1654 降至 0.1311，平均预测落在极端区间的比例从
  54.5% 升至 68.3%，削弱了 ensemble 的互补性。
- 当前判断：本地 leave-one-type-out 指标不足以可靠选择已近饱和的
  MAURITIUS checkpoint；直接平均未校准 sigmoid 概率又放大了后期
  logit 尺度变化。下一版应保留旧 MAURITIUS，并优先测试 rank/logit
  标准化集成，而不是继续按 raw probability 等权平均。

> 这是每次重新打开 Codex 后应优先阅读的文件。
> 每次完成修改、实验或发现问题后，必须同步更新本文件和
> `EXPERIMENTS.md`。

## 当前状态

- 日期：2026-06-10（Asia/Shanghai）
- 当前阶段：修正后的 leave-one-type-out 五折训练与集成已完成
- 状态：`type_5fold_steps_v2` 五折均已训练 3000 steps，并生成可提交的
  五模型均值 submission

## 已完成事项

- 检查项目根目录，确认初始化前仅有 `data/`。
- 只读检查数据目录，未移动、删除或修改原始数据。
- 创建 `configs/`、`src/`、`outputs/` 和 `notebooks/` 等目录。
- 创建 README、进度、任务和实验记录文件。
- 创建 Dataset、模型、训练、推理、指标及工具模块 skeleton。
- 将 ConvNeXt-Tiny（`timm`）确定为第一版二分类 baseline。
- 添加 `.gitignore`，避免提交原始数据、权重、日志和 submission。
- 使用 Python 3.12 对 `src/` 完成编译级语法检查，结果通过。
- 创建 `.venv` 并安装 baseline 核心依赖。
- 新增只读数据审计入口 `python -m src.audit_data`。
- 完成 Dataset、保守图像 transforms、分层 split 和 DataLoader。
- 完成 `--smoke-test`，实际加载训练/验证各一个 batch。
- 验证 `timm` ConvNeXt-Tiny 可离线构建，共 27,820,897 个参数。
- 验证 AUC 和 APCER@1%BPCER 基础样例可正常计算。
- 实现标准线性 DET AuDET；在线性坐标下等于 `1 - AUC`。
- 实现官方 FREUID 组合指标，后续 `best.pt` 按最低 FREUID 保存。
- 完成 BCEWithLogitsLoss、AdamW、Cosine scheduler 和 AMP 支持。
- 完成逐 epoch JSONL 指标、文本日志、best/last checkpoint。
- 完成 `--resume`，并实际验证 optimizer/scheduler/epoch 可恢复。
- 新增 `configs/debug_cpu.yaml`，完成真实前向、反向和验证闭环。
- 完成本地 7,821 张 public-test 图像的推理映射与概率输出逻辑。
- 安装 PyTorch 2.9.0+cu128、torchvision 0.24.0+cu128 和 pip 26.1.2。
- 安装 requirements 中全部探索、增强和 Jupyter 依赖。
- 验证 CUDA 12.8、cuDNN 9.10、RTX 3080 12GB 和矩阵运算。
- 新增 `configs/debug_gpu.yaml`，跑通 224×224、batch 8、AMP 训练。
- 将 baseline 模型切换为 `convnext_tiny.fb_in1k`，并强制使用 Meta
  官方 URL，绕过当前不可达的 Hugging Face。
- 预训练权重已缓存至 `outputs/shared/model_cache/checkpoints/`。
- 使用预训练权重完成 GPU forward/backward/validation/checkpoint。
- `pip check` 和 `uv pip check` 均确认依赖无冲突。
- 重构输出布局为 `outputs/runs/<run_id>/`，每次训练独立归档。
- 每个 run 保存配置、环境元数据、事件、指标、日志、checkpoint 和预测。
- 默认 run ID 为“微秒时间戳 + 实验名”，避免同名实验覆盖。
- `--resume` 会继续写原 run，并保留初始配置与恢复配置。
- 推理默认写入 checkpoint 所属 run 的 `predictions/`。
- 旧 CPU/GPU 调试产物已迁移到 `outputs/runs/legacy_*`。
- 预训练权重和数据审计移到 `outputs/shared/`。
- 推理已改为生成完整 142,818 行 submission：
  - 7,821 个 public ID 使用模型概率。
  - 134,997 个未发布 private ID 使用可配置常数占位。
  - 严格保持 sample submission 的 ID 顺序。
- 使用调试 checkpoint 完成全部 public-test 推理，耗时约 2 分 4 秒。
- 完整 submission 格式检查通过：无重复、无缺失、顺序一致。
- 初始化 Git 仓库并创建初始项目提交。
- 完成 `baseline_v1`：ConvNeXt-Tiny、10 epochs、224×224、batch 32。
- 正式训练使用 4 个 DataLoader workers 和 AMP，总耗时约 73.8 分钟。
- best checkpoint 为 epoch 4，validation AUC 0.9999967。
- 使用 best checkpoint 完成全部 7,821 张 public-test 推理。
- 生成第一版完整 submission，private 134,997 行填 0.0。
- 完成训练集全量 SHA256 检查：69,352 张图均为唯一文件，无精确重复。
- 完成全量 pHash/dHash/aHash 审计；发现大量相同证件模板，但并非相同图像。
- 新增 `stratified_group` split，可按 pHash 组隔离训练与验证模板。
- 完成 `group_phash_diagnostic_v1`：严格 pHash 分组、1 epoch，
  AUC 仍为 0.999669。
- 新增 `src/audit_validation.py`，可重建 checkpoint 的验证集并输出分层指标。
- 新增 `src/audit_shortcuts.py`，使用极低分辨率线性模型量化数据 shortcut。
- 复查 `baseline_v1` 最佳 checkpoint：pHash 未见模板子集共 5,656 张，
  AUC 为 1.0；五种证件类型的 AUC 均不低于 0.9999707。
- 提交 `baseline_v1`，public LB 为 0.21614。
- 实现按五种 `type` 逐类留出的 leave-one-type-out 五折验证。
- batch size 64 的 AMP 前向/反向通过，峰值显存约 3.93 GiB。
- 实现每折 3000 optimizer steps、每 100 steps 完整验证与 checkpoint。
- 诊断 `type_5fold_v2_fold0_benin_dl`：最佳 epoch 3 FREUID 为 0.328189。
- 诊断 `type_5fold_steps_v1_fold0_benin_dl`：最佳 step 800 FREUID 为
  0.346686；step cosine 在 3000 steps 内衰减到 0，明显快于旧版。
- 诊断 EGYPT fold：FP16 sigmoid 会压缩高置信度分数并破坏低 BPCER ROC；
  改用 FP32 logits 后，best step 200 从 0.616347 修正为 0.582649，
  last step 3000 从 1.0 修正为 0.935747。
- 清理早期 CPU/GPU debug、吞吐 probe、layout 测试、失败五折 run、
  临时 FP32 重算目录和不再使用的 debug 配置。
- 新增五折集成推理入口 `python -m src.infer_cv`，五个 best checkpoint
  分别推理后按 ID 求概率均值。
- 完成 `type_5fold_steps_v2`：五折、batch 64、每折 3000 steps、
  每 100 steps 完整验证、恒定 LR 1e-4。
- 五折最佳 FREUID：
  - BENIN/DL：0.321716（step 2800）
  - EGYPT/DL：0.284835（step 2100）
  - GUINEA/DL：0.011886（step 2400）
  - MAURITIUS/ID：0.000374（step 300）
  - MOZAMBIQUE/DL：0.376670（step 400）
- 五折 macro FREUID 为 0.199096，折间标准差为 0.160286。
- 完成五次 public-test 推理并生成
  `outputs/cv/type_5fold_steps_v2/submission_best_mean.csv`。
- 均值 submission 已通过完整校验：142,818 行、ID 顺序一致、无重复/
  缺失，7,821 个 public 概率为五折精确均值，134,997 个 private 值为 0。

## 当前数据观察结果

- 图像格式：JPEG，共 77,186 张，约 17.58 GB。
- `train_labels.csv`：
  - 69,352 行。
  - 字段：`id,image_path,label,is_digital,type`。
  - 标签分布：`label=0` 有 40,005 行，`label=1` 有 29,347 行。
  - `type` 当前有 5 个不同取值。
  - `is_digital=True` 有 69,332 行，`False` 有 20 行。
- `train_sample_labels.csv`：13 行，对应 13 张 sample 图像。
- `sample_submission.csv`：
  - 142,818 行。
  - 字段：`id,label`。
- 图像目录：
  - `data/train/train/`：69,352 张。
  - `data/train_sample/train_sample/`：13 张。
  - `data/public_test/public_test/`：7,821 张。
- 当前解压结构有双层同名目录。CSV 中 `train/<id>.jpeg` 实际位于
  `data/train/train/<id>.jpeg`。
- 训练 CSV 无缺失、无重复 ID、无重复路径；所有训练路径均存在，
  且 ID 与文件名 stem 完全一致。
- 本地 7,821 个 public test ID 全部出现在 submission 中；其余
  134,997 个 submission ID 没有本地图像。
- 官方 IJCAI 竞赛页给出的 preliminary/final 数据规模分别是
  7,821 和 134,997，正好解释 submission 总行数 142,818。
- 抽样 1,000 张训练图和 1,000 张 public test 图均为 RGB，
  无 EXIF orientation；主要尺寸包括 `1585x1000`、`1584x1000`、
  `1387x875` 和 `1000x630`。
- 通过 `train_sample` 人工抽样核验，当前按 `label=0` 为 bona fide、
  `label=1` 为 attack 处理。
- `is_digital=False` 在完整训练集中仅 20 条，不适合加入分层键。
- 数据审计报告位于 `outputs/shared/data_audit.json`。
- 当前 `.venv` 为 Python 3.12、PyTorch 2.9.0+cu128。
- NVIDIA GeForce RTX 3080 12GB，驱动 572.61，CUDA 可用。
- Hugging Face 当前网络不可达；baseline 已改用 Meta 官方权重 URL。
- 调试训练只使用 1 个 train batch 和 4 个 validation batch；
  AUC 约 0.509，仅证明工程闭环有效，不代表模型能力。
- 早期调试 checkpoint、吞吐 probe、失败五折和临时重算输出已清理；
  当前仅保留正式 baseline、pHash 诊断和后续有效实验。
- 正式实验位于 `outputs/runs/baseline_v1/`。
- 正式 submission 位于
  `outputs/runs/baseline_v1/predictions/submission.csv`。
- public 预测均值 0.47828，其中 3,741 条概率不低于 0.5。
- 验证分数异常接近完美，随机 `type × label` split 可能没有隔离
  文档模板、生成来源或近重复样本。
- 训练/验证 ID、路径无交集；全量 SHA256 无重复，因此不存在直接文件泄漏。
- pHash 严格分组后，训练和验证无相同 pHash 组，但 ConvNeXt 单轮 AUC
  仍为 0.999669；模板复用会轻微抬高分数，但不是近满分的主要原因。
- `16×16` 和 `32×32` 灰度线性分类器在严格 pHash 分组上的 AUC 分别为
  0.7946 和 0.8364，说明整体布局、色调、渲染或压缩风格携带强标签信号。
- `baseline_v1` 的 pHash 未见模板子集 AUC 为 1.0，进一步排除“仅记住模板”
  这一解释。当前最可能原因是攻击样本生成流程留下稳定且容易学习的视觉痕迹。
- 当前高分不能解释为代码中的标签串用或 train/validation 直接重叠，但也不能
  视为真实世界泛化能力；最终应由不同生成来源分组验证和 public LB 判断。
- `baseline_v1` public FREUID 为 0.21614，且该指标越低越好。它是
  `1 - harmonic_mean(1-AuDET, 1-APCER@1%BPCER)`，不能由单个 LB 数值
  反推出 public AUC、AuDET 或 APCER。
- 按官方公式重算，本地随机 split 最佳 FREUID 约 0.0000868，pHash group
  单轮 FREUID 约 0.001103；与 public 0.21614 差距极大。
- 重算 `baseline_v1` 全部 10 个 epoch 后，epoch 4 同时也是最低本地
  FREUID，因此现有 `best.pt` 没有因旧的 AUC 选模规则选错。
- BENIN step 版未达到旧 epoch 版 0.328 的主要原因是调度单位错误：
  cosine 从每 epoch 更新变成每 step 更新，却仍在 3000 steps 内走完整周期。
  约 2625 steps 时 LR 已接近 `4e-6`，旧 epoch 3 期间仍约 `9.05e-5`。
- EGYPT 的 FREUID=1 部分来自 FP16 sigmoid 排序并列，但修正后仍很差。
  best step 200 时 bona fide/attack logit 中位数约为 5.29/5.91；
  在 BPCER≤1% 时 APCER 仍为 0.717，说明该类型存在真实跨域困难。
- EGYPT step 3000 时两类 logits 进一步同时上移并重叠，FP32 APCER 为
  0.9663、FREUID 为 0.9357，说明继续拟合其他四类会加重跨类型过拟合。
- 修正后恒定 LR 的 EGYPT 最佳 FREUID 降到 0.284835，证明旧 step cosine
  是主要训练问题之一，但不同证件类型的可迁移难度仍有巨大差异。
- GUINEA 和 MAURITIUS 留类型验证接近完美，而 BENIN、EGYPT、MOZAMBIQUE
  明显更难；单一 macro 均值应结合最差折一起判断。
- 五折 public 概率均值为 0.533684，3,624/7,821 条不低于 0.5；
  各折 public 预测相关性约为 0.55 至 0.86。
- 训练吞吐审计显示主要瓶颈不是 GPU 算力或 SSD：
  - 纯 GPU 假数据约 9.90 batches/s。
  - 当前 2-worker 真实端到端约 2.02 batches/s。
  - 6-worker persistent 真实端到端约 4.96 batches/s。
  - 每 100 steps 的完整验证中位数约 58–106 秒，占每个训练/验证周期
    约 51%–68%，是总耗时最大的部分。
- PIL 对约百万像素 JPEG 的解码、Resize 和 ColorJitter 是主要输入瓶颈；
  SSD 只降低文件读取时间，无法消除 CPU 图像解码成本。
- Windows worker 创建成本显著：4-worker persistent loader 首次 20 batches
  约 30 秒，后续同样 20 batches 约 5.2–5.6 秒。
- 4 个 persistent workers、prefetch factor 1 的 train/validation 双 loader
  共存测试通过，未重现 error 1455；已作为新的保守默认配置。
- 新增 `src.plot_metrics`，训练完成后自动为每个 run 生成全部数值参数的
  step/epoch 曲线、单参数 PNG、dashboard 和字段 manifest。
- CV 汇总完成后自动生成五折同图对比曲线与最佳折指标柱状图。
- 已为现有 7 个 run 和 `type_5fold_steps_v2` CV 汇总补画，共生成
  88 张 PNG；旧 baseline 缺失的 FREUID 已自动补算后绘制。
- 五折 best checkpoint 均值 public LB 为 0.21050，优于单模型 baseline
  的 0.21614，但提升有限。
- 已完成五个 `last.pt` 的独立 public 推理与均值：
  `outputs/cv/type_5fold_steps_v2/submission_last_mean.csv`。
- last 均值 submission 校验通过；public 均值 0.550108，best/last public
  预测相关系数 0.988852，平均绝对差 0.032122。
- 官方任务强调跨域泛化，public 结果验证了训练攻击生成器与 public 攻击类型
  或采集流程之间存在明显 domain shift。

## 下一步计划

1. 提交 `outputs/cv/type_5fold_steps_v2/submission_last_mean.csv` 并记录
   public LB，与 best mean 0.21050 对比。
2. 后续训练根据 checkpoint 搜索精度需求，将完整验证间隔从 100 调整到
   200–500 steps，可显著缩短总时间。
3. 训练 train-vs-public 域分类器并分析尺寸、JPEG、色彩及预训练 embedding
   差异，定位 public domain shift。
3. 聚类攻击样本的生成/压缩风格，建立 source-group split；LODO 仅作为辅助，
   因为 public 很可能仍是相同五类证件、但攻击生成方式不同。
4. 以跨域验证选择抗 shortcut 方案：更强 JPEG/resize/blur/noise 增强、
   patch/local-residual 分支、DINOv2 特征和 bona-fide anomaly detection。
5. 优先提交少量正交方案：强退化增强、局部 patch/residual、bona-fide
   anomaly 分支；暂不投入普通 ensemble 和 9-crop。
6. private-test 图像发布后移除占位填充并对其执行真实推理。

## 重要决策记录

| 日期 | 决策 | 原因 |
|---|---|---|
| 2026-06-09 | 原始 `data/` 只读，不调整当前双层目录 | 保留 Kaggle 原始数据，避免路径和复现实验失配 |
| 2026-06-09 | 第一版模型使用 `timm` 的 ConvNeXt-Tiny | 成熟、易复现，适合作为图像二分类 baseline |
| 2026-06-09 | 正式开发前先确认标签和官方指标语义 | APCER/BPCER 对正负类定义敏感，错误映射会使验证失真 |
| 2026-06-09 | 所有实验均写入 `EXPERIMENTS.md` | 保留失败实验和决策依据，避免重复踩坑 |
| 2026-06-09 | baseline 按 `type × label` 分层，validation 占 20% | 保持五类证件和正负样本比例，且可复现 |
| 2026-06-09 | 初始 transforms 不做水平翻转或随机裁剪 | 避免镜像文字或裁掉局部欺诈线索 |
| 2026-06-09 | 暂不把 `is_digital` 加入分层键 | 完整训练集中 `False` 仅 20 条，分层过稀 |
| 2026-06-09 | 调试配置限制 train/validation batch 数 | CPU-only 环境只验证工程闭环，避免无意义的长时间训练 |
| 2026-06-09 | 局部推理只输出已有 public-test ID | 不用默认值伪造缺失的 134,997 个 final-test 预测 |
| 2026-06-09 | 保留未完成的 `.uv-cache` 下载缓存 | CUDA wheel 较大，后续续传可避免完全重新下载 |
| 2026-06-09 | baseline 使用 `convnext_tiny.fb_in1k` | 权重可从 Meta 官方 URL 获取，避开不可达的 Hugging Face |
| 2026-06-09 | 模型权重缓存放在 `outputs/shared/model_cache/` | 项目目录可写、跨 run 复用，且不会污染版本控制 |
| 2026-06-09 | 每次训练创建独立 `outputs/runs/<run_id>/` | 防止日志、指标、checkpoint 和预测在多次实验间混放或覆盖 |
| 2026-06-09 | 恢复训练继续写原 run | 一个实验的完整历史保留在同一目录中 |
| 2026-06-09 | 未发布 private ID 默认填 0.0 | 当前 private 部分不计分，同时保证 submission schema 完整 |
| 2026-06-09 | baseline 正式训练使用 4 workers | 实测吞吐显著优于 0 workers，且 Windows 环境运行稳定 |
| 2026-06-09 | 暂不相信接近完美的随机 split 分数 | 证件模板与生成数据可能导致验证泄漏，需要更严格分组 |
| 2026-06-09 | 后续模型比较优先使用 pHash group split | 随机划分包含大量相同模板，分组验证更保守且可复现 |
| 2026-06-09 | 不把近满分简单归因于直接重复泄漏 | SHA256 无重复，未见 pHash 模板子集同样满分；更可能是稳定攻击生成痕迹 |
| 2026-06-09 | 停止用随机/pHash split 近满分选择模型 | public LB 0.21614 证明这两种本地划分无法预测跨域表现 |
| 2026-06-09 | 下一阶段优先 LODO 与 train-vs-public 域审计 | 先建立可信验证信号，再投入更大模型、patch inference 或 ensemble |
| 2026-06-09 | 本地训练日志直接记录官方 FREUID | LB 是 AuDET 与 APCER 的组合，不能再用 AUC 或单个误差近似解释 |
| 2026-06-09 | source-group split 优先级高于 LODO | public 失配更可能来自攻击生成方式，而不是证件类型本身 |
| 2026-06-10 | ROC/AuDET/APCER 使用 FP32 raw logits | 排序指标不需要 sigmoid；避免 AMP FP16 sigmoid 饱和和大量并列 |
| 2026-06-10 | 3000-step 配置使用恒定 `1e-4` LR | 旧版前三个 epoch 基本保持高 LR；短周期 cosine 到 0 会提前冻结模型 |
| 2026-06-10 | EGYPT fold 作为关键压力测试 | 它在 1% BPCER 下的 APCER 极高，能揭示其他类型训练产生的 shortcut |
| 2026-06-10 | 五折提交使用五个 best checkpoint 的概率均值 | 各折 public 预测相关性并非完全一致，均值可降低单折类型偏差 |
| 2026-06-10 | DataLoader 改为 4 persistent workers、prefetch 1 | 双 loader 压力测试稳定，端到端吞吐约提升 87%，同时控制 Windows 共享内存 |
| 2026-06-10 | 所有训练输出自动附带指标曲线 | 便于快速识别过拟合、最佳 step、折间差异和吞吐异常 |
| 2026-06-10 | best/last 五折推理使用独立文件名和 manifest | 防止不同 checkpoint 集成结果互相覆盖，便于直接比较 LB |

## 更新规则

后续任何代码修改、实验、数据发现、异常或比赛规则确认，都应：

- 更新“当前状态”和“已完成事项”。
- 把新发现补入“当前数据观察结果”。
- 调整“下一步计划”。
- 对不可逆或影响实验可比性的选择添加“重要决策记录”。
- 同步在 `EXPERIMENTS.md` 记录对应实验或调研条目。

## 2026-06-11 TruFor 推理更新

- 已在 `Trufor/repo/` 解压官方 TruFor 源码，在 `Trufor/weights_bundle/` 解压官方权重。
- 权重压缩包 MD5 为 `7bee48f3476c75616c3c5721ab256ff8`，与官方 README 一致。
- 新增 `src/infer_trufor.py`，兼容 PyTorch 2.9 的旧 checkpoint 加载，并支持进度落盘和断点续跑。
- 使用官方 TruFor 图级 detection score，对 7,821 张 public-test 图像完成 FP32 推理。
- 输出位于 `outputs/trufor/`：
  - `submission.csv`：完整 142,818 行提交文件。
  - `public_scores.csv`：7,821 条 public-test 分数和单图耗时。
  - `inference_manifest.json`：推理参数、统计和完整性状态。
  - `failures.json`：失败记录，本次为空。
- 完整推理耗时 2,924.50 秒；public score 均值 0.942798，范围 0.214889 到 0.997714。
- 完整性校验通过：public ID 无缺失或重复，submission ID 顺序与样例一致，无 NaN 或越界概率，private 134,997 行填 0.0。
- AMP 对 10 张样本造成最大约 0.0681 的分数偏差，因此正式结果采用官方风格的 FP32 推理。
