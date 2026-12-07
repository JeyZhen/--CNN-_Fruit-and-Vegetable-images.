# -*- coding: utf-8 -*-
"""
导出 CNN 与 ResNet18 在测试集上的预测分歧样本。

用法（在 fruit_project 目录下运行，需先准备两个权重）：
    python notebooks/export_disagreement.py \
        --cnn-weights models/custom_cnn_best.pth \
        --resnet-weights models/resnet18_best.pth

输出：
    outputs/test_predictions.csv    全部测试样本的逐张预测（真实类别、两模型预测与置信度）
    outputs/disagreement.csv        仅两模型预测不一致的样本
    outputs/disagreement_samples.png 分歧样本对比图（最多 12 张）
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.infer import Predictor


def parse_args():
    ap = argparse.ArgumentParser(description="导出 CNN 与 ResNet18 的分歧样本")
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "test"))
    ap.add_argument("--cnn-weights", default=str(ROOT / "models" / "custom_cnn_best.pth"))
    ap.add_argument("--resnet-weights", default=str(ROOT / "models" / "resnet18_best.pth"))
    ap.add_argument("--output-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--max-samples", type=int, default=12)
    return ap.parse_args()


def load_predictors(args):
    for p in (args.cnn_weights, args.resnet_weights):
        if not Path(p).exists():
            raise SystemExit(f"权重文件不存在：{p}")
    cnn = Predictor("cnn", weights_path=args.cnn_weights)
    resnet = Predictor("resnet18", weights_path=args.resnet_weights)
    if cnn.classes != resnet.classes:
        raise SystemExit("两个模型的类别列表不一致，请检查 class_names.json")
    return cnn, resnet


def collect_rows(data_dir, cnn, resnet):
    ds = datasets.ImageFolder(data_dir)
    if len(ds.classes) != len(cnn.classes):
        raise SystemExit(f"测试集类别数 {len(ds.classes)} 与模型类别数 {len(cnn.classes)} 不一致")
    if ds.classes != cnn.classes:
        raise SystemExit(f"测试集类别顺序与 class_names.json 不一致：{ds.classes}")

    rows = []
    for path, true_idx in ds.samples:
        img = Image.open(path).convert("RGB")
        # 阈值置 0，仅取预测结果，不受拒识策略影响
        c = cnn.predict(img, threshold=0.0, sim_threshold=0.0)
        r = resnet.predict(img, threshold=0.0, sim_threshold=0.0)
        rows.append({
            "path": str(Path(path).relative_to(ROOT)),
            "true": ds.classes[true_idx],
            "cnn_pred": c["label"],
            "cnn_conf": c["confidence"],
            "resnet_pred": r["label"],
            "resnet_conf": r["confidence"],
            "cnn_correct": c["label"] == ds.classes[true_idx],
            "resnet_correct": r["label"] == ds.classes[true_idx],
        })
    return ds.classes, rows


def summarize(rows):
    total = len(rows)
    cnn_ok = sum(r["cnn_correct"] for r in rows)
    res_ok = sum(r["resnet_correct"] for r in rows)
    disagree = [r for r in rows if r["cnn_pred"] != r["resnet_pred"]]
    only_cnn = sum(1 for r in disagree if r["cnn_correct"] and not r["resnet_correct"])
    only_res = sum(1 for r in disagree if r["resnet_correct"] and not r["cnn_correct"])
    both_wrong = sum(1 for r in disagree if not r["cnn_correct"] and not r["resnet_correct"])
    print(f"测试集: {total} 张")
    print(f"CNN 准确率: {cnn_ok / total:.4f} ({cnn_ok}/{total})")
    print(f"ResNet18 准确率: {res_ok / total:.4f} ({res_ok}/{total})")
    print(f"分歧样本: {len(disagree)} 张 ({len(disagree) / total:.2%})")
    print(f"  仅 CNN 正确: {only_cnn} | 仅 ResNet18 正确: {only_res} | 两者都错: {both_wrong}")
    return disagree


def write_csv(output_dir, rows, disagree):
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = ["path", "true", "cnn_pred", "cnn_conf", "resnet_pred", "resnet_conf",
              "cnn_correct", "resnet_correct"]
    with open(output_dir / "test_predictions.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(output_dir / "disagreement.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(disagree)


def plot_disagreement(output_dir, disagree, max_samples):
    samples = disagree[:max_samples]
    if not samples:
        print("没有分歧样本，跳过出图")
        return
    cols = 3
    n = len(samples)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.2, rows * 4.0))
    axes = axes.flatten() if n > 1 else [axes]
    for ax in axes[n:]:
        ax.axis("off")
    for ax, r in zip(axes, samples):
        ax.imshow(Image.open(ROOT / r["path"]).convert("RGB"))
        ax.set_title(
            f"True: {r['true']}\n"
            f"CNN: {r['cnn_pred']} ({r['cnn_conf']:.2f}) | ResNet: {r['resnet_pred']} ({r['resnet_conf']:.2f})",
            fontsize=8,
        )
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "disagreement_samples.png", dpi=150)
    print(f"分歧样本图已保存到 {output_dir / 'disagreement_samples.png'}")


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    cnn, resnet = load_predictors(args)
    _, rows = collect_rows(args.data_dir, cnn, resnet)
    disagree = summarize(rows)
    write_csv(output_dir, rows, disagree)
    plot_disagreement(output_dir, disagree, args.max_samples)


if __name__ == "__main__":
    main()
