# -*- coding: utf-8 -*-
"""
模型定义：
- CustomCNN：自定义轻量 CNN（3 个卷积块 + 256 维全连接层，该层输出作为相似图检索特征）
- build_resnet18：ResNet18 迁移学习（torchvision 预训练权重，最后一层改为 15 类）

统一约定：
- 输入：N×3×IMG_SIZE×IMG_SIZE 的 tensor（IMG_SIZE 默认 96，CPU 友好）
- forward 返回 logits；extract_features 返回 256 维（ResNet18 为 512 维）特征向量
"""
import torch
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 15
IMG_SIZE = 96
FEATURE_DIM = 256


class ConvBlock(nn.Module):
    """卷积 + BN + ReLU + 最大池化"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.block(x)


class CustomCNN(nn.Module):
    """3 个卷积块 + 256 维全连接，fc1 输出即为检索特征"""

    def __init__(self, num_classes=NUM_CLASSES, feature_dim=FEATURE_DIM, img_size=IMG_SIZE):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
        )
        flat_dim = 128 * (img_size // 8) ** 2  # 3 次池化，边长缩 8 倍
        self.fc1 = nn.Linear(flat_dim, feature_dim)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(feature_dim, num_classes)

    def extract_features(self, x):
        """返回 256 维特征向量（相似图检索用）"""
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.fc1(x)

    def forward(self, x):
        feat = self.extract_features(x)
        return self.fc2(self.dropout(feat))


def build_resnet18(num_classes=NUM_CLASSES, pretrained=True, freeze_backbone=False):
    """ResNet18 迁移学习，替换最后的全连接层为 num_classes 类。

    freeze_backbone=True 时只训练分类头（CPU 快速验证用）；正式训练建议 False（整体微调）。
    """
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
    in_features = model.fc.in_features  # 512
    model.fc = nn.Linear(in_features, num_classes)
    return model


def resnet18_extract_features(model, x):
    """ResNet18 倒数第二层（512 维）特征，用于相似图检索"""
    modules = nn.Sequential(*list(model.children())[:-1])
    return torch.flatten(modules(x), 1)


if __name__ == "__main__":
    x = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
    cnn = CustomCNN()
    print("CustomCNN logits:", cnn(x).shape, "features:", cnn.extract_features(x).shape)
    n_params = sum(p.numel() for p in cnn.parameters())
    print(f"CustomCNN 参数量: {n_params:,}")

    rn = build_resnet18(pretrained=False)
    print("ResNet18 logits:", rn(x).shape, "features:", resnet18_extract_features(rn, x).shape)
