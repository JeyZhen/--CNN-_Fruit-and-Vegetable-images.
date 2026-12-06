# 实验评测说明（成员B）

本文档说明成员B负责的 **CNN vs ResNet18 对比评测** 部分：评测脚本用法、产物清单、指标定义，以及报告「模型对比」章节（5.2）可直接复用的素材。

## 1. 脚本位置

- 评测脚本：[`notebooks/eval_compare.py`](file:///C:/Users/13433/Documents/Trae-CN/default/-CNN-/fruit_project/notebooks/eval_compare.py)
- 模型接口契约：[`models/model_interface.py`](file:///C:/Users/13433/Documents/Trae-CN/default/-CNN-/fruit_project/models/model_interface.py)

## 2. 与队长的接口约定

评测脚本通过 `models.model_interface` 调用模型，不依赖模型内部实现。队长的模型只要满足以下公共接口即可被评测：

```python
from models.model_interface import build_model, count_parameters, load_weights

model = build_model("cnn", num_classes=15)   # 或 "resnet18"
model.load_weights("models/custom_cnn_best.pth")   # 无权重时跳过，用随机初始化
logits = model(x)                             # (B, num_classes)
feats  = model.extract_features(x)            # (B, model.feature_dim)
n      = count_parameters(model)              # 参数量
print(model.feature_dim)                      # 检索特征维度
```

> 队长可替换 `CustomCNN` / `ResNet18` 的内部实现，但 **`build_model`、`extract_features`、`forward`、`feature_dim`、`load_weights` 这些公共签名不能变**，否则评测脚本会失效。

## 3. 运行方法

在 `fruit_project/` 目录下执行。

### 3.1 先跑通闭环（不需要数据和权重）

```bash
python notebooks/eval_compare.py --smoke
```

`--smoke` 会在 `data/_smoke_test/` 下生成 3 类合成图片，用随机初始化的两个模型跑完整条流水线，验证：数据加载 → 推理 → 指标 → 出图 → 对比表 → 汇总 JSON 全部正常。适合 **演示脚本、自检、PPT 截图**。

### 3.2 正式评测

前置条件：
- 成员A 已把测试集按 ImageFolder 结构放到 `data/test/<类别>/xxx.jpg`；
- 队长已训练完权重，放在 `models/custom_cnn_best.pth` 与 `models/resnet18_best.pth`。

推荐用一键脚本（自带前置检查，数据/权重没到位会直接报错退出，避免用随机权重跑出无效结果）：

```bash
python notebooks/run_formal_eval.py --dry-run   # 只检查数据与权重是否就绪
python notebooks/run_formal_eval.py             # 检查通过后正式评测
```

一键脚本会校验：测试集类别数与 `--num-classes` 一致、每个类别非空、两个权重文件存在且非空；并自动读取 `outputs/eval/train_log.json`（若存在）。

也可以直接调用评测脚本：

```bash
python notebooks/eval_compare.py \
    --data-dir data/test \
    --num-classes 15 \
    --cnn-weights models/custom_cnn_best.pth \
    --resnet-weights models/resnet18_best.pth \
    --output-dir outputs/eval
```

可选：若有训练日志（含训练耗时），用 `--train-log` 传入，对比表会自动填入训练耗时：

```bash
python notebooks/eval_compare.py --smoke --train-log outputs/eval/train_log.json
```

`train_log.json` 格式：

```json
{
  "cnn":     { "train_time_sec": 180, "epochs": 10 },
  "resnet18": { "train_time_sec": 320, "epochs": 5 }
}
```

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
- **训练耗时**：来自 `--train-log`（队长训练脚本记录），衡量训练成本。
- **推理耗时**：测试集上总推理时间与单张平均时间，衡量部署开销。
- **准确率 Accuracy**：预测正确样本数 / 总样本数。
- **宏 F1 (Macro-F1)**：先对每个类别算 F1 再取平均，均衡看待各类，适合类别不均衡场景。
- **加权 F1 (Weighted-F1)**：按各类样本数加权平均的 F1。
- **每类 P / R / F1**：来自 `sklearn.classification_report`，定位哪个类别难分。
- **混淆矩阵**：行=真实类别，列=预测类别，对角线为预测正确数。
- **分歧样本**：CNN 与 ResNet18 预测不一致的样本，用于模型对比与错误分析。

## 6. 报告「5.2 模型对比」可用素材

- **对比表**：直接粘贴 `outputs/eval/comparison.md`。
- **混淆矩阵**：插入 `confusion_matrix_cnn.png`、`confusion_matrix_resnet.png`，分析两模型各自容易混淆的类别对。
- **分歧样本**：插入 `disagreement_samples.png`，说明「自定义 CNN 与 ResNet18 在哪些样本上判断不同」，结合高置信错误案例讨论。
- **定量结论模板**：
  - 参数量：ResNet18 约为自定义 CNN 的 X 倍，存储空间需求更高；
  - 准确率/F1：ResNet18 迁移学习在小样本下通常更优，自定义 CNN 胜在轻量；
  - 推理速度：自定义 CNN 单张更快，适合低算力部署。
  （X 及具体数值待正式评测运行后填入。）

## 7. 环境要求

- Python 3.13.7（Windows）；
- 依赖见根目录 `requirements.txt`（已锁定版本）：torch 2.15.0（CPU）、torchvision 0.29.2、numpy 2.3.4、pandas 2.3.3、matplotlib 3.10.7、scikit-learn 1.6.1、pillow 12.0.0、streamlit 1.68.0；
- 安装：`pip install -r requirements.txt`。
