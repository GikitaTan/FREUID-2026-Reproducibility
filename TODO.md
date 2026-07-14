# TODO

## 数据与规则

- [x] 分析 `train_labels.csv`、`train_sample_labels.csv`、
      `sample_submission.csv` 的完整格式
- [x] 检查缺失值、重复 ID、图像缺失和 submission ID 覆盖情况
- [x] 抽样核验 `label=0` 为 bona fide、`label=1` 为 attack
- [x] 确认 FREUID 组合公式与方向：越低越好
- [ ] 最终确认官方 AuDET 是否使用线性、normal-deviate 或 partial DET
- [x] 实现按 `type × label` 分层、固定种子的 baseline validation split
- [x] 检查精确重复、近重复和模板泄漏，并实现 pHash group split
- [ ] 识别攻击生成批次或来源，建立更严格的 source-group split
- [x] 实现 leave-one-document-type-out 五折验证
- [ ] 训练 train-vs-public 域分类器，量化并定位 domain shift

## Baseline

- [x] 编写 Dataset 和 DataLoader
- [x] 实现 ConvNeXt-Tiny baseline 构建函数
- [x] 实现本地验证指标 AUC 和 APCER@1%BPCER
- [x] 实现标准线性 DET AuDET，并记录官方口径待核验
- [x] 实现官方 FREUID 组合指标
- [x] 修复 AMP FP16 sigmoid 导致的 ROC/APCER 分数并列
- [x] 修复 3000-step cosine 学习率过快衰减
- [x] 跑通 Dataset/DataLoader 冒烟测试
- [x] 跑通第一次端到端调试训练、验证和 checkpoint 恢复
- [x] 在 GPU 环境完成 ConvNeXt-Tiny baseline 10 epoch 训练
- [x] 跑通本地 public-test 局部推理
- [x] 完成 CUDA PyTorch 安装并确认 RTX 3080 可被 torch 使用
- [x] 跑通完整 142,818 行 submission 生成与格式校验
- [x] 使用正式训练 checkpoint 生成第一版可提交 submission
- [x] 检查异常高验证分数的模板、近重复和直接数据泄漏风险
- [x] 提交 `baseline_v1`；public LB 0.21614，确认明显域偏移
- [x] 完成修正后的 type 五折 3000-step 训练
- [x] 生成五折 public 概率均值 submission
- [x] 提交 best 五折均值；public LB 0.21050
- [x] 生成 last 五折均值 submission
- [ ] 提交 last 五折均值并记录 public LB
- [ ] 在提交预算允许时比较 `best.pt` 与 `last.pt`

## 后续实验

- [x] 根据 public 反馈停止普通 BCE 全数据续训与更强 sigmoid 饱和搜索
- [x] 完成低权重与 stronger hard-pair ranking 实验
- [x] 完成安全强度 2% patch evidence dropout OOD 实验
- [x] 完成 weak-layout 新证件版式 OOD 实验
- [x] 提交 E043、E045、E044c 并记录 public LB
- [x] 完成 patch dropout 1%/2%新 seed/3% 强度扫描
- [x] 从 E044c 做 1% dropout 超低 LR 新 seed 收尾
- [x] 完成 shared/specialized head residual dropout 新证件布局实验
- [x] 实现同类型 bona-fide local splice；中止过强 3%，完成 0.5% 版本
- [x] 按信息量顺序提交 E047、E046、E050、E051b、E048，记录 public LB
- [x] 提交 E049 continuation 诊断并确认退化
- [ ] 扫描 head residual dropout 2.5%/10% 强度
- [ ] 拆分 portrait-only 与 text-only head residual dropout
- [ ] 测试 E050 + 0.5% same-type local splice 单模型组合

- [x] 审计 sigmoid 饱和 ties，并生成 E034 raw-logit rank submission
- [x] 推断 public 证件类型并支持 type-conditioned inference metadata
- [x] E034 使用全部标注数据只续训融合头 1 epoch
- [x] E034 使用全部标注数据低 LR 微调 backbone 至 half epoch
- [ ] 根据 E034 rank / E038 public LB 决定是否恢复 E038 到 full epoch

- [x] 定位训练吞吐瓶颈并验证 4 persistent workers 配置
- [ ] 根据实验需求将完整验证间隔调整为 200–500 steps
- [ ] 评估预生成 224px 图像或 uint8 cache，减少重复 JPEG 解码
- [ ] 尝试抗 shortcut 的 JPEG/resize/blur/noise 增强
- [ ] 尝试 patch/local-residual 训练与推理
- [ ] 尝试 DINOv2 特征或微调
- [ ] 尝试仅用 bona-fide 建模的 anomaly detection
- [ ] 9-crop inference 暂缓，待可信跨域验证建立后再评估
- [ ] 尝试多模型、多尺度或多折 ensemble

## 维护约定

- [x] 增加核心数值、调度恢复、变换校验和 EdgeDoc 缓存复用回归测试
- [x] 完成全项目静态检查、真实 DataLoader smoke test 和历史 checkpoint 兼容验证
- [x] 每个训练 run 自动生成全部指标曲线和 dashboard
- [x] 五折汇总自动生成跨折对比图
- [x] 每次修改后更新 `PROGRESS.md`
- [x] 每次实验或重要发现后更新 `EXPERIMENTS.md`
- [x] 每次训练使用独立 run 目录，禁止混写输出
