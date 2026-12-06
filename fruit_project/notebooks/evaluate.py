# -*- coding: utf-8 -*-
"""
测试集评估脚本：准确率、宏平均 F1、混淆矩阵、分歧样本清单。

用法（在 fruit_project 目录下运行）：
    python notebooks/evaluate.py --model cnn
    python notebooks/evaluate.py --model resnet18

输出：
    outputs/confusion_<model>.png   混淆矩阵图
    outputs/metrics_<model>.csv     各类别 precision/recall/F1
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.infer import IMG_SIZE, Predictor

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "resnet18"], required=True)
    args = ap.parse_args()

    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(ROOT / "data" / "test", transform=tf)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

    predictor = Predictor(args.model)
    model = predictor.model
    y_true, y_pred, confs = [], [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(DEVICE))
            probs = torch.softmax(out, dim=1)
            conf, pred = probs.max(1)
            y_true += y.tolist()
            y_pred += pred.cpu().tolist()
            confs += conf.cpu().tolist()

    acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    print(f"测试集准确率: {acc:.4f}  平均置信度: {np.mean(confs):.4f}")

    report = classification_report(y_true, y_pred, target_names=ds.classes, digits=4, output_dict=True)
    print(f"宏平均 F1: {report['macro avg']['f1-score']:.4f}")

    import csv
    (ROOT / "outputs").mkdir(exist_ok=True)
    with open(ROOT / "outputs" / f"metrics_{args.model}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "f1", "support"])
        for cls in ds.classes:
            r = report[cls]
            w.writerow([cls, round(r["precision"], 4), round(r["recall"], 4), round(r["f1-score"], 4), r["support"]])
        w.writerow(["accuracy", "", "", round(acc, 4), report["macro avg"]["support"]])
        for k in ("macro avg", "weighted avg"):
            w.writerow([k, round(report[k]["precision"], 4), round(report[k]["recall"], 4), round(report[k]["f1-score"], 4), report[k]["support"]])

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(ds.classes)), ds.classes, rotation=45, ha="right")
    ax.set_yticks(range(len(ds.classes)), ds.classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix ({args.model}, test acc={acc:.4f})")
    for i in range(len(ds.classes)):
        for j in range(len(ds.classes)):
            if cm[i, j] > 0:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(ROOT / "outputs" / f"confusion_{args.model}.png", dpi=150)
    print(f"混淆矩阵已保存到 outputs/confusion_{args.model}.png")


if __name__ == "__main__":
    main()
