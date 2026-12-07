# 实验评测说明（成员B）

本文档说明成员B负责的 **CNN vs ResNet18 对比评测** 部分：评测脚本用法、产物清单、指标定义，以及报告「模型对比」章节（5.2）可直接复用的素材。

## 1. 脚本位置

- 对比评测：[`notebooks/eval_compare.py`](file:///C:/Users/13433/Documents/Trae-CN/default/-CNN-/fruit_project/notebooks/eval_compare.py)
- 一键正式评测（含前置检查）：[`notebooks/run_formal_eval.py`](file:///C:/Users/13433/Documents/Trae-CN/default/-CNN-/fruit_project/notebooks/run_formal_eval.py)
- 分歧样本导出：[`notebooks/export_disagreement.py`](file:///C:/Users/13433/Documents/Trae-CN/default/-CNN-/fruit_project/notebooks/export_disagreement.py)
- 模型定义与推理接口：[`models/model.py`](file:///C:/Users/13433/Documents/Trae-CN/default/-CNN-/fruit_project/models/model.py)、[`models/infer.py`](file:///C:/Users/13433/Documents/Trae-CN/default/-CNN-/fruit_project/models/infer.py)

## 2. 统一口径

评测与训练必须使用同一套模型与预处理，当前约定：

- **模型**：`models/model.py` 的 `CustomCNN` 与 `build_resnet18`（ResNet18 使用 ImageNet 预训练后微调）；
- **输入**：96×96，`Resize((96,96)) → ToTensor → ImageNet 归一化`；
- **权重**：`notebooks/train.py` 保存的 `state_dict`（`models/custom_cnn_best.pth`、`models/resnet18_best.pth`）；
- **类别顺序**：`models/class_names.json`（15 类）；测试集目录必须与之一致；
- **训练耗时**：读取 `outputs/train_log_cnn.csv`、`outputs/train_log_resnet18.csv` 的 `seconds` 列求和。

> 早期 `models/model_interface.py`（224×224、127K 参数 CNN）与正式训练模型不一致，已不参与评测；保留该文件仅为历史接口约定。

## 3. 运行方法

在 `fruit_project/` 目录下执行。

### 3.1 先跑通闭环（不需要真实权重）

```bash
python notebooks/eval_compare.py --smoke
```

`--smoke` 会在 `data/_smoke_test/` 下按 15 个真实类别名生成合成图片（每类 5 张），用随机初始化的两个模型跑完整条流水线，验证：数据加载 → 推理 → 指标 → 出图 → 对比表 → 汇总 JSON 全部正常。产物写入 `outputs/_smoke/`，不会覆盖正式结果，适合演示与自检。

### 3.2 正式评测

前置条件：

- 测试集按 ImageFolder 结构放在 `data/test/<类别>/xxx.jpg`，类别与 `models/class_names.json` 一致；
- 两个权重文件存在：`models/custom_cnn_best.pth`、`models/resnet18_best.pth`。

推荐用一键脚本（自带前置检查，数据/权重没到位会直接报错退出，避免用随机权重跑出无效结果）：

```bash
python notebooks/run_formal_eval.py --dry-run   # 只检查数据与权重是否就绪
python notebooks/run_formal_eval.py             # 检查通过后正式评测
```

一键脚本会校验：测试集类别与 `class_names.json` 完全一致、每个类别非空、两个权重文件存在且非空；训练日志缺失只警告、不阻塞。

也可以直接调用评测脚本：

```bash
python notebooks/eval_compare.py \
    --data-dir data/test \
    --cnn-weights models/custom_cnn_best.pth \
    --resnet-weights models/resnet18_best.pth \
    --output-dir outputs/eval
```

训练耗时默认自动从 `outputs/train_log_cnn.csv`、`outputs/train_log_resnet18.csv` 读取；如需指定其他路径，用 `--cnn-train-log` / `--resnet-train-log`。

### 3.3 单独导出分歧样本

```bash
python notebooks/export_disagreement.py \
    --cnn-weights models/custom_cnn_best.pth \
    --resnet-weights models/resnet18_best.pth
```

输出 `outputs/test_predictions.csv`（全部 149 张的逐张预测）、`outputs/disagreement.csv`（仅分歧样本）、`outputs/disagreement_samples.png`（最多 12 张对比图）。

## 4. 产物清单（输出到 `outputs/eval/`）

| 文件 | 内容 |
|---|---|
| `comparison.md` / `comparison.csv` | 模型对比表（参数量、训练/推理耗时、Acc、宏F1、加权F1） |
| `confusion_matrix_cnn.png` | 自定义 CNN 混淆矩阵 |
| `confusion_matrix_resnet.png` | ResNet18 混淆矩阵 |
| `disagreement_samples.png` | 两模型预测不一致的样本网格图（含真实类别与各自预测/置信度） |
| `metrics_cnn.json` / `metrics_resnet.json` | 单模型每类 precision / recall / f1-score + 混淆矩阵 |
| `eval_summary.json` | 汇总：所有指标、对比表、分歧样本数，供报告/画图二次使用 |

## 5. 指标定义

- **参数量**：`sum(p.numel() for p in model.parameters())`，衡量模型大小与存储开销。
- **训练耗时**：来自 `train.py` 的训练日志 CSV，衡量训练成本。
- **推理耗时**：测试集上总推理时间与单张平均时间，衡量部署开销。
- **准确率 Accuracy**：预测正确样本数 / 总样本数。
- **宏 F1 (Macro-F1)**：先对每个类别算 F1 再取平均，均衡看待各类，适合类别不均衡场景。
- **加权 F1 (Weighted-F1)**：按各类样本数加权平均的 F1。
- **每类 P / R / F1**：来自 `sklearn.classification_report`，定位哪个类别难分。
- **混淆矩阵**：行=真实类别，列=预测类别，对角线为预测正确数。
- **分歧样本**：CNN 与 ResNet18 预测不一致的样本，用于模型对比与错误分析。

## 6. 报告「5.2 模型对比」可用素材

- **对比表**：正式评测后直接粘贴 `outputs/eval/comparison.md`；
- **混淆矩阵**：可插入 `outputs/confusion_cnn.png`、`outputs/confusion_resnet18.png`（正式评测脚本产物），或 `outputs/eval/confusion_matrix_*.png`；
- **训练曲线**：`outputs/train_log_cnn.csv`、`outputs/train_log_resnet18.csv`；
- **分歧样本**：`outputs/disagreement_samples.png` 与 `outputs/disagreement.csv`，结合高置信错误讨论；
- **定量结论模板**：
  - 参数量：ResNet18 是自定义 CNN 的约 2.3 倍（11.18M vs 4.82M）；
  - 准确率/F1：ResNet18 在测试集上领先约 10 个百分点；
  - 训练成本：ResNet18 单轮更慢但收敛更快，总训练耗时反而更少。

## 7. 环境要求

- Python 3.13.7（Windows）；
- 依赖见根目录 `requirements.txt`（已锁定版本）：torch 2.15.0（CPU）、torchvision 0.29.2、numpy 2.3.4、pandas 2.3.3、matplotlib 3.10.7、scikit-learn 1.6.1、pillow 12.0.0、streamlit 1.68.0；
- 安装：`pip install -r requirements.txt`。
