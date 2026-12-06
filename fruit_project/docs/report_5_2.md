# 5.2 模型对比与实验分析（初稿 · 成员B）

> 说明：本文件是报告 5.2 节的写作框架。所有 `【待填：…】` 处待正式评测产出的数值/图片补齐后替换；当前 `outputs/eval/` 内为 `--smoke` 自检产物，**不可直接作为报告数据**。

## 5.2.1 实验设置

- **测试集**：`data/test`，共 【待填：类别数】 类、每类 【待填：样本数】 张，合计 【待填：总样本数】 张；按 ImageFolder 结构组织，仅用于评测，不参与训练。
- **对比模型**：
  - 自定义 CNN：3 个卷积块（32/64/128 通道）+ 全局平均池化 + 全连接分类头；
  - ResNet18：ImageNet 预训练骨干 + 替换分类头微调。
- **统一预处理**：Resize(256) → CenterCrop(224) → ToTensor → ImageNet 归一化。
- **评测环境**：Python 3.13.7，PyTorch 2.15.0（CPU），Windows；GPU 不可用，所有推理在 CPU 上完成。
- **评测指标**：参数量、训练耗时、推理耗时（总时长/单张）、Accuracy、Macro-F1、Weighted-F1、每类 P/R/F1、混淆矩阵、分歧样本数。
- **评测脚本**：`notebooks/eval_compare.py`，两模型共用同一数据管道与指标实现，保证可比性。
- **可复现命令**：

```bash
python notebooks/eval_compare.py \
    --data-dir data/test \
    --num-classes 【待填：15】 \
    --cnn-weights models/custom_cnn_best.pth \
    --resnet-weights models/resnet18_best.pth \
    --train-log outputs/eval/train_log.json \
    --output-dir outputs/eval
```

## 5.2.2 模型规模与效率对比

【待填：粘贴 `outputs/eval/comparison.md` 生成的对比表】

表 5-x  CNN 与 ResNet18 定量对比

| 指标 | 自定义 CNN | ResNet18 |
|---|---:|---:|
| 参数量 | 【待填】 | 【待填】 |
| 训练耗时 (s) | 【待填】 | 【待填】 |
| 推理总耗时 (s) | 【待填】 | 【待填】 |
| 单张平均推理 (ms) | 【待填】 | 【待填】 |
| Accuracy | 【待填】 | 【待填】 |
| Macro-F1 | 【待填】 | 【待填】 |
| Weighted-F1 | 【待填】 | 【待填】 |
| 分歧样本数 | — | — |

**分析要点**：
- 参数量倍数：ResNet18 约为自定义 CNN 的 【待填：X】 倍，模型文件与显存/内存占用相应更高；
- 训练成本差异：【待填：结合 `--train-log` 说明】；
- 推理速度差异：【待填：单张耗时与总耗时对比，是否满足部署要求】。

## 5.2.3 分类性能对比

- 总体表现：Accuracy 【待填】、Macro-F1 【待填】、Weighted-F1 【待填】；
- 差距分析：ResNet18 相对自定义 CNN 的 Acc 提升 【待填】 个百分点，Macro-F1 提升 【待填】；
- 每类指标：从 `metrics_cnn.json` / `metrics_resnet.json` 中整理各类 P/R/F1，指出：
  - 两模型都表现好的类别：【待填】；
  - 明显偏弱的类别：【待填】，可能原因（类间相似、样本少、光照/遮挡）【待填】。

【待填：表 5-y 各类别 Precision / Recall / F1 对比表】

## 5.2.4 混淆矩阵分析

- 图 5-x：自定义 CNN 混淆矩阵（`outputs/eval/confusion_matrix_cnn.png`）
- 图 5-y：ResNet18 混淆矩阵（`outputs/eval/confusion_matrix_resnet.png`）

**分析要点**：
- 自定义 CNN 的主要混淆类别对：【待填：如 A→B，出现 N 次】；
- ResNet18 的主要混淆类别对：【待填】；
- 对比结论：ResNet18 是否在易混类别上明显改善，改善幅度 【待填】；仍未解决的难点 【待填】。

## 5.2.5 分歧样本与错误分析

- 图 5-z：两模型预测不一致样本（`outputs/eval/disagreement_samples.png`），共 【待填：N】 张，占测试集 【待填：比例】。

**分析要点**：
- 分歧样本中「CNN 对、ResNet18 错」的数量：【待填】；反向情况：【待填】；
- 典型错误类型：高置信错误 【待填：举 1-2 例】、低置信/接近拒识阈值的样本 【待填】；
- 对拒识策略的启示：分歧样本与低置信样本是否重合，阈值设置对准确率/覆盖率的影响 【待填】。

## 5.2.6 结论与选型建议

- **性能**：ResNet18 在准确率与 F1 上 【待填：是否领先、幅度】，迁移学习在小样本场景下 【待填：优势/局限】；
- **成本**：自定义 CNN 参数量约为 ResNet18 的 【待填：1/X】，单张推理 【待填：快/慢】 【待填：百分比】，更适合低算力、离线或端侧部署；
- **鲁棒性**：结合分歧样本与混淆矩阵，【待填：哪个模型在难类上更稳】；
- **选型建议**：
  - 追求精度、算力充足 → 【待填：ResNet18】；
  - 追求轻量、低延迟、可解释性 → 【待填：自定义 CNN】；
  - 本系统实际采用 【待填：模型】 作为主模型，理由 【待填】。

## 待补充清单（交稿前核对）

- [ ] 正式测试集 `data/test` 就位（成员A）
- [ ] 两个模型训练权重 `models/custom_cnn_best.pth`、`models/resnet18_best.pth`（队长）
- [ ] 训练日志 `outputs/eval/train_log.json`（含各模型 `train_time_sec`）
- [ ] 运行正式评测命令，替换全部 `【待填】`
- [ ] 插入混淆矩阵、分歧样本三张图并配图注
- [ ] 统一全文数值精度（如 Acc/F1 保留 4 位小数、耗时保留 2 位）
- [ ] 与 5.1（模型结构）、5.3（拒识策略）的口径对齐，避免重复或矛盾
