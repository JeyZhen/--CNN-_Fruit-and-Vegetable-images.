# -*- coding: utf-8 -*-
"""
训练脚本（自定义 CNN / ResNet18 通用）。

用法（在 fruit_project 目录下运行）：
    python notebooks/train.py --model cnn
    python notebooks/train.py --model resnet18

输出：
    models/custom_cnn_best.pth / models/resnet18_best.pth   验证集最优权重
    models/class_names.json                                  类别名列表（推理用）
    outputs/train_log_<model>.csv                            每 epoch 指标记录
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.model import CustomCNN, build_resnet18, IMG_SIZE, NUM_CLASSES

ROOT = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUT_NAME = {"cnn": "custom_cnn_best.pth", "resnet18": "resnet18_best.pth"}


class RandomBackground:
    """把近白色背景随机替换成彩色/噪声背景，削弱模型对白底的依赖（Fruits-360 全是白底图）"""

    def __init__(self, p=0.8, white_thresh=235):
        self.p = p
        self.white_thresh = white_thresh

    def __call__(self, img):
        import random as _random
        import numpy as np
        from PIL import Image
        if _random.random() > self.p:
            return img
        arr = np.array(img.convert("RGB"))
        mask = (arr > self.white_thresh).all(axis=2)  # 近白像素视为背景
        mode = _random.choice(["color", "noise", "gradient", "offwhite", "checker"])
        if mode == "color":
            bg = np.full_like(arr, [_random.randint(0, 255) for _ in range(3)])
        elif mode == "noise":
            bg = np.random.randint(0, 256, arr.shape, dtype=np.uint8)
        elif mode == "offwhite":
            # 近白/浅灰背景（模拟网图的非纯白底），带轻微噪点
            base = _random.randint(225, 252)
            tint = np.array([_random.randint(-8, 8) for _ in range(3)])
            bg = np.clip(base + tint, 0, 255).astype(np.uint8) * np.ones_like(arr)
            bg = np.clip(bg + np.random.randint(-6, 7, arr.shape), 0, 255).astype(np.uint8)
        elif mode == "checker":
            # 棋盘格背景（网上"白底水果图"大量是透明 PNG 截图，背景是棋盘格）
            h, w = mask.shape
            cell = _random.randint(6, 16)
            light, dark = _random.randint(225, 255), _random.randint(170, 215)
            yy, xx = np.mgrid[0:h, 0:w]
            cb = ((yy // cell + xx // cell) % 2).astype(np.uint8)
            bg = (cb[..., None] * light + (1 - cb[..., None]) * dark).astype(np.uint8)
            bg = np.repeat(bg, 3, axis=2) if bg.ndim == 2 else bg
        else:
            h, w = mask.shape
            c1 = np.array([_random.randint(0, 255) for _ in range(3)])
            c2 = np.array([_random.randint(0, 255) for _ in range(3)])
            t = np.linspace(0, 1, h)[:, None, None]
            bg = (c1 * (1 - t) + c2 * t).astype(np.uint8) * np.ones((1, w, 1), dtype=np.uint8)
            bg = bg.astype(np.uint8)
        arr[mask] = bg[mask]
        return Image.fromarray(arr)


def get_loaders(batch_size, img_size, bg_aug_p=0.0):
    train_list = [
        # 随机缩放裁剪：水果在画面中的大小/位置随机变化
        transforms.RandomResizedCrop(img_size, scale=(0.45, 1.0), ratio=(0.85, 1.15)),
    ]
    if bg_aug_p > 0:  # 仅白底数据集（Fruits-360）需要换背景
        train_list.append(RandomBackground(p=bg_aug_p))
    train_list += [
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.RandomApply([transforms.GaussianBlur(3)], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
    train_tf = transforms.Compose(train_list)
    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_ds = datasets.ImageFolder(ROOT / "data" / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(ROOT / "data" / "val", transform=val_tf)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, train_ds.classes


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    criterion = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        loss_sum += criterion(out, y).item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        total += len(y)
    return loss_sum / total, correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "resnet18"], required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img-size", type=int, default=IMG_SIZE)
    args = ap.parse_args()

    train_loader, val_loader, class_names = get_loaders(args.batch_size, args.img_size)
    assert len(class_names) == NUM_CLASSES, f"类别数应为 {NUM_CLASSES}，实际 {len(class_names)}"

    if args.model == "cnn":
        model = CustomCNN(img_size=args.img_size).to(DEVICE)
    else:
        model = build_resnet18(pretrained=True).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    criterion = nn.CrossEntropyLoss()

    best_acc, log_rows = 0.0, []
    print(f"模型={args.model} 设备={DEVICE} 训练集={len(train_loader.dataset)} 验证集={len(val_loader.dataset)}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, loss_sum, total = time.time(), 0.0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            total += len(y)
        train_loss = loss_sum / total
        val_loss, val_acc = evaluate(model, val_loader)
        scheduler.step(val_loss)
        elapsed = time.time() - t0
        log_rows.append((epoch, train_loss, val_loss, val_acc, round(elapsed, 1)))
        print(f"epoch {epoch:02d}/{args.epochs} train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} ({elapsed:.0f}s)")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), ROOT / "models" / OUT_NAME[args.model])

    with open(ROOT / "models" / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)
    (ROOT / "outputs").mkdir(exist_ok=True)
    with open(ROOT / "outputs" / f"train_log_{args.model}.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([("epoch", "train_loss", "val_loss", "val_acc", "seconds")] + log_rows)

    print(f"完成。最优验证准确率 {best_acc:.4f}，权重已保存到 models/{OUT_NAME[args.model]}")


if __name__ == "__main__":
    main()
