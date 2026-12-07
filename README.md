# 基于CNN的果蔬识别系统——带双信号拒识与相似图检索

## 1. 项目简介

本项目面向果蔬图像识别场景，构建一个可实际运行的单页式 AI 应用。用户上传一张果蔬图片后，系统完成图像预处理、模型推理、置信度判断与相似图检索，输出类别、置信度、Top-3 概率和相似图结果。

实际使用中，图片可能存在光照不均、背景杂乱、模糊或目标不属于已知类别等情况。传统分类模型会对任意输入强制输出一个已知类别，容易产生误导。本项目引入**置信度 + 特征相似度双信号拒识**：当模型置信度不足，或图片特征与已知类别候选库差异过大时，系统提示"无法确定"，避免高置信度误识。

- 课程：《深度学习应用开发》期末小组综合项目
- 小组名称：复仇者联盟
- 组长 / 成员：
  - 组长：韦圳杰
  - 成员：罗家梁 邓城森 邓沿鑫

## 2. 主要功能

- **图片上传与展示**：支持常见格式果蔬图片上传，显示原图
- **CNN 分类识别**：输出预测类别及最大置信度
- **Top-3 概率展示**：展示概率最高的 3 个类别及对应概率
- **双信号拒识**：结合最大预测概率与候选库特征余弦相似度，低置信或域外图片输出"无法确定"
- **模型对比展示**：并排显示自定义轻量 CNN 与 ResNet18 的预测类别、置信度和 Top-3 概率
- **相似图检索**：CNN 使用 256 维特征、ResNet18 使用 512 维特征，分别进行余弦相似度检索并返回 Top-3
- **阈值调节**：支持手动统一调参，也可使用验证集标定后的双模型独立默认阈值
- **检索开关**：可开启/关闭相似图检索结果
- **类别列表展示**：展示当前模型支持的果蔬类别

## 3. 技术方案

- **数据集**：Kaggle 真实场景果蔬数据集 **Fruits and Vegetables Image Recognition Dataset**（[链接](https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition)，许可证 CC0 1.0，本地目录 `Fruits_Vegetables`），选取 11 类水果与 4 类蔬菜共 15 类；训练/验证/测试均为自然背景照片，更贴近网图与实拍场景
- **模型**：
  - 模型 A：自定义轻量 CNN（3 个卷积块 + 256 维全连接层，取该层输出作为检索特征）
  - 模型 B：ResNet18 迁移学习（PyTorch 官方预训练权重，最后一层改为 15 类，使用 512 维特征检索）
- **开发框架**：PyTorch + Streamlit
- **应用形式**：单页式 Web 应用

## 4. 项目结构

```text
-CNN-/
├── README.md                  # 项目说明，位于仓库根目录
└── fruit_project/
    ├── requirements.txt       # 依赖清单
    ├── app/                   # 应用入口与界面代码
    ├── models/                # 模型定义、权重加载代码与训练产物
    ├── notebooks/             # 数据处理、训练与实验分析
    ├── data/                  # 预处理图片与检索特征入库，原始数据不入库
    │   ├── raw_new/           # 真实场景原始数据（已 gitignore）
    │   ├── train/             # 训练集，按类别分子文件夹
    │   ├── val/               # 验证集（选权重 + 定拒识阈值）
    │   ├── test/              # 测试集（仅最终评价，不参与调参）
    │   └── candidates/        # 相似图检索候选库（取自训练集，不使用测试集）
    ├── outputs/               # 结果图、混淆矩阵、阈值曲线、测试结果
    ├── docs/                  # 报告、流程图、分工表
    └── demo/                  # Demo 视频或视频链接说明
```

数据划分原则：`test/` 只用于最终性能评价，不参与训练、阈值调优和候选库构建。

## 5. 环境配置

- **Python 版本**：3.13.7
- **深度学习框架**：PyTorch 2.15.0+cpu、torchvision 0.29.2+cpu
- **其他主要依赖**：numpy 2.3.4、pandas 2.3.3、matplotlib 3.10.7、scikit-learn 1.6.1、pillow 12.0.0、Streamlit 1.68.0

安装依赖（以下命令均在 `fruit_project/` 目录下执行）：

```bash
cd fruit_project
pip install -r requirements.txt
```

## 6. 数据集准备（成员 A 负责）

> **为什么从白底数据切换到真实场景数据**：早期使用的 Fruits-360 为纯白背景、单目标、构图统一的“证件照”式数据，模型易依赖背景与色调等捷径特征，在网图和手机实拍图上泛化不足。因此切换为 Kaggle 真实场景果蔬数据集，训练/验证/测试均为自然背景照片，更贴近实际使用。详见 `docs/02_数据准备与预处理.md` 第 2.2 节。

### 6.1 原始数据目录

从 Kaggle 下载 **Fruits and Vegetables Image Recognition Dataset**（https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition ，许可证 CC0 1.0），解压到 `data/raw_new/`，保证目录结构为：

```text
data/raw_new/Fruits_Vegetables/
├── train/<类别>/
└── test/<类别>/
```

原始图片不入库；划分后的图片统一压缩为 **224×224、RGB、JPEG quality=90** 后入库共享。预处理图片和检索特征已入库；组员克隆仓库后，放入模型权重即可运行评估和应用。

### 6.2 当前支持的 15 类

苹果、香蕉、橙子、柠檬、葡萄、猕猴桃、芒果、菠萝、石榴、番茄、西瓜、胡萝卜、黄瓜、彩椒、茄子。

类别对照见 `docs/class_map.csv`，标签顺序见 `models/class_names.json`。不要单独增删或重排类别，否则需要重新训练并重建检索特征库。

### 6.3 一键划分与候选库构建

在 `fruit_project/` 目录下运行：

```bash
# 固定随机种子 42，从 train 划 20% 作为 val，test 保持独立
python notebooks/prepare_data_v2.py

# 分别为 CNN / ResNet18 构建余弦相似度检索特征库
python notebooks/build_candidates.py
```

实际规模：**训练 1011 张、验证 255 张、测试 149 张、候选库 225 张，合计 1640 张**（预处理后统一 224×224 JPEG）。各类数量略有差异（训练集每类 54～79 张），精确统计见 `docs/data_split.csv`。测试集只用于最终评价，不参与训练、阈值调优和候选库构建。

## 7. 运行方法

以下命令均在 `fruit_project/` 目录下执行：

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 准备数据与检索特征库（见第 6 节）
python notebooks/prepare_data_v2.py

# 3. 训练两个模型（CPU 可运行）
python notebooks/train.py --model cnn --epochs 40
python notebooks/train.py --model resnet18 --epochs 20

# 4. 重建候选库特征并评估
python notebooks/build_candidates.py
python notebooks/evaluate.py --model cnn
python notebooks/evaluate.py --model resnet18

# 5. 阈值标定（可选，已有默认标定值）
python notebooks/threshold_sweep.py --model cnn
python notebooks/threshold_sweep.py --model resnet18

# 6. 启动应用
streamlit run app/app.py
```

模型权重放置于 `models/`，文件名约定：
- `models/custom_cnn_best.pth`
- `models/resnet18_best.pth`

> 模型权重文件未上传 GitHub。演示或评估前，需将组长提供的两个权重文件放入 `models/` 目录；也可以按照上述训练命令自行重新训练。

## 8. 效果展示

### 8.1 测试集结果

| 模型 | 测试集准确率 | 宏平均 F1 |
|---|---:|---:|
| CNN | 81.21% | 81.33% |
| ResNet18 | 91.95% | 91.89% |

测试集为真实场景图片，共 149 张。详细结果见 `outputs/` 中的混淆矩阵、评估指标和训练日志。

### 8.2 系统截图

#### 应用首页

![果蔬识别系统应用首页](fruit_project/docs/screenshots/app_home.png)

#### 双模型识别结果

![CNN 与 ResNet18 双模型识别结果](fruit_project/docs/screenshots/app_prediction.png)

#### 拒识状态

![双信号拒识状态](fruit_project/docs/screenshots/app_reject.png)

【待补充：相似图检索结果截图】

## 9. 项目成员与分工

| 成员 | 负责内容 | 主要交付物 |
|---|---|---|
| 韦圳杰 | 总体方案与技术路线、CNN 实现与训练、应用集成、代码合并与运行环境、报告统稿、Demo 与 PPT、现场主汇报 | 总体流程图、CNN 代码与权重、应用集成代码、实验结果、报告统稿、Demo 视频、PPT |
| 罗家梁 | 数据构建与预处理 | 15 类均衡数据集、数据划分清单、类别分布图、样本图、候选图库说明 |
| 邓城森 | 迁移学习与模型对比 | ResNet18 微调代码与权重、模型对比表、两组混淆矩阵、分歧样本案例 |
| 邓沿鑫 | 拒识分析、相似检索与测试文档 | 阈值曲线与关键点表、相似检索代码与案例、高置信错误案例、功能测试记录 |

## 10. 参考来源与致谢

- 数据集：Kaggle **Fruits and Vegetables Image Recognition Dataset**
  - 原始数据集页面：[kritikseth/fruit-and-vegetable-image-recognition](https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition)，许可证 **CC0 1.0（Public Domain）**
  - 本项目下载镜像：[tirthdavariya/fruit-and-vegetable-image-dataset-zip-file](https://www.kaggle.com/datasets/tirthdavariya/fruit-and-vegetable-image-dataset-zip-file)，其 License 栏标注为 [MIT License](https://www.mit.edu/~amini/LICENSE.md)
  - 原始图片不入库，仅共享本项目筛选、划分和压缩后的子集
- 预训练模型：PyTorch 官方 torchvision 提供的 ResNet18 预训练权重，许可证见 torchvision 官方说明
- 本组实际完成：真实场景数据筛选与划分、自定义 CNN 设计与训练、ResNet18 微调与对比、双信号拒识阈值实验、双模型相似图检索、Streamlit 应用开发与集成
