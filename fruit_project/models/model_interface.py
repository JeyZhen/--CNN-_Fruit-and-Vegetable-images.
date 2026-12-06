"""模型接口契约（成员B 评测脚本 ↔ 队长模型实现 之间的共享接口）。

任何模型只要满足以下公共接口，即可被 notebooks/eval_compare.py 评测：

    model = build_model("cnn", num_classes=15)      # 或 "resnet18"
    model.load_weights("models/custom_cnn_best.pth") # 可选，无权重则用随机初始化
    logits = model(x)                                # shape (B, num_classes)
    feats  = model.extract_features(x)               # shape (B, model.feature_dim)
    n_params = count_parameters(model)
    model.feature_dim                                # 检索特征维度（int）

本文件同时提供参考实现（CustomCNN / ResNet18）。队长可替换内部实现细节，
但必须保持上述公共接口不变，否则评测脚本会失效。
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

# Fruits-360 子集类别数（与成员A的数据划分保持一致）
NUM_CLASSES = 15


class CustomCNN(nn.Module):
    """自定义轻量 CNN：3 个卷积块 + 256 维全连接层（该层输出作为检索特征）。

    输入：(B, 3, 224, 224)
    输出 logits：(B, num_classes)
    检索特征：(B, 256)
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.feature_dim = 256
        self.features = nn.Sequential(
            self._conv_block(3, 32),
            self._conv_block(32, 64),
            self._conv_block(64, 128),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, num_classes)

    @staticmethod
    def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.fc1(self.features(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.extract_features(x))


class ResNet18(nn.Module):
    """ResNet18 迁移学习封装（torchvision 官方预训练权重）。

    输入：(B, 3, 224, 224)
    输出 logits：(B, num_classes)
    检索特征：(B, 512)（backbone 最后一层 avgpool 之后的向量）
    """

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True):
        super().__init__()
        self.feature_dim = 512
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        # 去掉原始分类头，输出 512 维特征
        self.backbone.fc = nn.Identity()
        self.classifier = nn.Linear(512, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


def build_model(name: str, num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """按名称构建模型。name: 'cnn' / 'custom_cnn' / 'resnet18'。"""
    name = name.lower()
    if name in ("cnn", "custom_cnn", "customcnn"):
        return CustomCNN(num_classes)
    if name in ("resnet18", "resnet"):
        return ResNet18(num_classes, pretrained=pretrained)
    raise ValueError(f"未知模型名称: {name}（可选: cnn / resnet18）")


def load_weights(model: nn.Module, path: str | Path) -> nn.Module:
    """加载权重并切到 eval 模式。

    兼容三种常见保存格式：
      1. 直接 state_dict（torch.save(model.state_dict(), path)）；
      2. 训练检查点包裹格式 {"state_dict": ..., "epoch": ..., ...}；
      3. 整个模型对象 torch.save(model, path)（不推荐，但兼容）。
    """
    state = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        # 整个模型对象：取其 state_dict
        state = state.state_dict()
    model.load_state_dict(state)
    model.eval()
    return model


def count_parameters(model: nn.Module) -> int:
    """可训练参数量。"""
    return sum(p.numel() for p in model.parameters())
