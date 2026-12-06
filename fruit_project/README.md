# 基于CNN的果蔬识别系统——带低置信度拒识与相似图检索

## 1. 项目简介

本项目面向果蔬图像识别场景，构建一个可实际运行的单页式 AI 应用。用户上传一张果蔬图片后，系统完成图像预处理、模型推理、置信度判断与相似图检索，输出类别、置信度、Top-3 概率和相似图结果。

实际使用中，图片可能存在光照不均、背景杂乱、模糊或目标不属于已知类别等情况。传统分类模型会对任意输入强制输出一个已知类别，容易产生误导。本项目在标准分类流程上引入**低置信度拒识**：当模型最大预测概率低于设定阈值时，系统不输出具体类别，而是提示"无法确定，请重新拍摄或上传更清晰图片"。

- 课程：《深度学习应用开发》期末小组综合项目
- 小组名称：【待填】
- 组长 / 成员：【待填】

## 2. 主要功能

- **图片上传与展示**：支持常见格式果蔬图片上传，显示原图
- **CNN 分类识别**：输出预测类别及最大置信度
- **Top-3 概率展示**：展示概率最高的 3 个类别及对应概率
- **低置信度拒识**：最大置信度低于阈值时输出"无法确定"，状态显示"低置信度拒识"
- **模型对比展示**：并排显示自定义轻量 CNN 与 ResNet18 的预测类别和置信度
- **相似图检索**：基于 CNN 倒数第二层 256 维特征做余弦相似度计算，返回 Top-3 相似图及分数
- **阈值调节**：0.50～0.95 置信度阈值滑块，默认 0.70
- **检索开关**：可开启/关闭相似图检索结果
- **类别列表展示**：展示当前模型支持的果蔬类别

## 3. 技术方案

- **数据集**：Fruits-360（来源 Kaggle / GitHub，许可证 CC BY-SA 4.0），从中筛选 15 类构建均衡子集，每类上限 600 张，按 8:1:1 划分为训练/验证/测试（每类 480 / 60 / 60）
- **模型**：
  - 模型 A：自定义轻量 CNN（3 个卷积块 + 256 维全连接层，取该层输出作为检索特征）
  - 模型 B：ResNet18 迁移学习（PyTorch 官方预训练权重，最后一层改为 15 类）
- **开发框架**：PyTorch + 【Streamlit / Flask，待定】
- **应用形式**：单页式 Web 应用

## 4. 项目结构

```
fruit_project/
├── README.md              # 本文件
├── requirements.txt       # 依赖清单
├── app/                   # 应用入口与界面代码
├── models/                # 模型定义、权重加载代码与训练产物
├── notebooks/             # 数据探索、训练与实验分析
├── data/                  # 数据目录（原始数据不入库，仅提供获取说明）
│   ├── raw/               # Fruits-360 原始下载包（已 gitignore）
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
- **深度学习框架**：PyTorch 2.15.0（CPU 版）、torchvision 0.29.2（CPU 版）
- **其他主要依赖**：numpy、pandas、matplotlib、scikit-learn、pillow、【Streamlit / Flask 待定】

安装依赖：

```bash
pip install -r requirements.txt
```

## 6. 数据集准备（成员 A 负责）

### 6.1 下载原始数据

从 Fruits-360 的 GitHub 镜像免登录下载，解压后保证目录为 `data/raw/Training/<类别>/` 与 `data/raw/Test/<类别>/` 的标准布局：

- 镜像仓库：https://github.com/Horea94/Fruit-Images-Dataset （数据集许可证 CC BY-SA 4.0，版权归原作者）
- 解压到 `data/raw/`（该目录已被 `.gitignore` 排除，不入库）

> 数据版权归原作者所有，本仓库不包含原始图像，仅提供处理脚本与统计结果。

### 6.2 选定的 15 个类别

类别清单见 `data/classes.txt`（**行号即标签，全队共享契约，勿单独改动**）：

`Apple Granny Smith, Banana, Blueberry, Cherry 1, Grape Blue, Kiwi, Lemon, Mango, Orange, Peach, Pear, Pineapple, Raspberry, Strawberry, Watermelon`

### 6.3 一键筛选、划分与预处理

在 `fruit_project/` 目录下运行：

```bash
# 筛选 15 类 → 每类上限 600 张 → 8:1:1 划分 → resize 224×224 → 构建候选库 → 产出清单
python notebooks/01_data_prepare.py

# 生成类别分布图、样本拼图、统计表（用于报告与汇报）
python notebooks/02_data_viz.py
```

脚本默认参数（均可通过命令行调整）：每类上限 600、划分 8:1:1、随机种子 42、resize 224×224、每类候选库 20 张。预期产出：训练 480/验证 60/测试 60（每类），候选库每类 20 张。

### 6.4 划分产物

| 产物 | 路径 | 说明 |
|---|---|---|
| 划分后的图像 | `data/train/`、`data/val/`、`data/test/` | 每类一个子文件夹，可直接被 `ImageFolder` 读取 |
| 检索候选库 | `data/candidates/` | 取自训练集，不使用测试集 |
| 划分清单 | `outputs/data_split_manifest.json` | 每张图归属哪个 split，可逐张追溯 |
| 统计汇总 | `outputs/data_split_summary.csv` | 每类各 split 数量 |
| 可视化 | `outputs/class_distribution.png`、`outputs/sample_grid.png` | 报告/汇报配图 |

> 若 `data/train` 等目录已存在，`01_data_prepare.py` 会拒绝覆盖以防误删；确认重跑请加 `--overwrite`。详见 `docs/02_数据准备与预处理.md`。

## 7. 运行方法

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 准备数据（见第 6 节）

# 3. 训练模型（脚本/Notebook 待补充）
# python notebooks/...

# 4. 启动应用（命令待补充）
# streamlit run app/app.py
```

模型权重放置于 `models/`，文件名约定：
- `models/custom_cnn_best.pth`
- `models/resnet18_best.pth`

## 8. 效果展示

【待补充：应用界面截图、识别结果截图、拒识状态截图、相似图检索截图】

## 9. 项目成员与分工

| 成员 | 负责内容 | 主要交付物 |
|---|---|---|
| 【队长】 | 总体方案与技术路线、自定义 CNN 实现与训练、消融实验主导、应用集成、代码合并与运行环境、报告统稿、Demo 与 PPT、现场主汇报 | 总体流程图、自定义 CNN 代码与权重、消融实验三组结果、应用集成代码、报告统稿、Demo 视频、PPT |
| 【成员A】 | 数据构建与预处理 | 15 类均衡数据集、数据划分清单、类别分布图、样本图、候选图库说明 |
| 【成员B】 | 迁移学习与模型对比 | ResNet18 微调代码与权重、模型对比表、两组混淆矩阵、分歧样本案例 |
| 【成员C】 | 拒识分析、相似检索与测试文档 | 阈值曲线与关键点表、相似检索代码与案例、高置信错误案例、功能测试记录 |

## 10. 参考来源与致谢

- 数据集：Fruits-360（Kaggle / GitHub），许可证 CC BY-SA 4.0
- 预训练模型：PyTorch 官方 torchvision 提供的 ResNet18 预训练权重，许可证见 torchvision 官方说明
- 本组实际完成：数据筛选与划分、自定义 CNN 设计与训练、消融实验、ResNet18 微调与对比、拒识阈值实验、相似图检索实现、Web 应用开发与集成
