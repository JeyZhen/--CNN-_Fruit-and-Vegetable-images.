#!/usr/bin/env python
"""成员B：CNN vs ResNet18 对比评测脚本。

功能
----
1. 加载自定义 CNN 与 ResNet18 两个模型（及权重），在测试集上推理；
2. 统计：参数量、推理耗时、准确率、宏 F1 / 加权 F1、每类 P/R/F1；
3. 产物：
   - 两模型混淆矩阵图；
   - 两模型分歧样本网格图（预测不一致的样本）；
   - 模型对比表（Markdown + CSV）；
   - 汇总 JSON（含每类指标、混淆矩阵、耗时）。
4. --smoke：无真实数据 / 权重时，用合成图片 + 随机初始化模型跑通整条流水线，
   便于先演示与自检。

用法
----
    # 先跑通闭环（不需要数据和权重）
    python notebooks/eval_compare.py --smoke

    # 正式评测（成员A 准备好 data/test 后，队长训练完权重后）
    python notebooks/eval_compare.py \
        --data-dir data/test \
        --num-classes 15 \
        --cnn-weights models/custom_cnn_best.pth \
        --resnet-weights models/resnet18_best.pth \
        --output-dir outputs/eval

    # 若有训练日志（含训练耗时），可一并传入写入对比表
    python notebooks/eval_compare.py --smoke --train-log outputs/eval/train_log.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无显示环境也能保存图片
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

# 把项目根目录加入 sys.path，保证 `from models.model_interface import ...` 可用
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.model_interface import build_model, count_parameters, load_weights  # noqa: E402

# ImageNet 归一化（ResNet18 预训练权重适用；自定义 CNN 同样使用以保持输入一致）
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224


def get_eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class ImageFolderWithPaths(ImageFolder):
    """ImageFolder，额外返回图片路径，便于绘制分歧样本图。"""

    def __getitem__(self, index: int):
        img, label = super().__getitem__(index)
        path, _ = self.samples[index]
        return img, label, path


# --------------------------------------------------------------------------- #
# 合成数据集（smoke 模式）
# --------------------------------------------------------------------------- #
def make_smoke_dataset(root: Path, num_classes: int = 3, per_class: int = 20) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for c in range(num_classes):
        class_dir = root / f"class_{c}"
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            arr = np.random.randint(0, 255, (96, 96, 3), dtype=np.uint8)
            Image.fromarray(arr).save(class_dir / f"img_{i}.png")
    return root


# --------------------------------------------------------------------------- #
# 推理
# --------------------------------------------------------------------------- #
@torch.no_grad()
def run_inference(model, loader, device: str) -> dict:
    model.eval()
    y_true, y_pred, y_prob, paths = [], [], [], []
    start = time.perf_counter()
    for imgs, labels, ps in loader:
        imgs = imgs.to(device)
        logits = model(imgs)
        probs = torch.softmax(logits, dim=1)
        max_prob, preds = probs.max(dim=1)
        y_true.extend(labels.tolist())
        y_pred.extend(preds.cpu().tolist())
        y_prob.extend(max_prob.cpu().tolist())
        paths.extend(ps)
    elapsed = time.perf_counter() - start
    n = len(y_true)
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "paths": paths,
        "n": n,
        "elapsed_sec": elapsed,
        "avg_ms_per_sample": (elapsed / n * 1000) if n else 0.0,
    }


def compute_metrics(y_true, y_pred, class_names) -> dict:
    labels = list(range(len(class_names)))
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)
    per_class = classification_report(
        y_true, y_pred, target_names=class_names, labels=labels,
        output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(acc),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


# --------------------------------------------------------------------------- #
# 绘图
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(cm: list, class_names, title: str, out_path: Path) -> None:
    cm = np.asarray(cm)
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.6), max(5, n * 0.55)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black", fontsize=7,
            )
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_disagreement(results: dict, class_names, out_path: Path, max_n: int = 12) -> int:
    cnn, res = results["cnn"], results["resnet"]
    idx = [i for i in range(len(cnn["y_pred"])) if cnn["y_pred"][i] != res["y_pred"][i]]
    idx = idx[:max_n]
    if not idx:
        # 无分歧样本，保存一张说明图
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No disagreement samples\n(CNN and ResNet18 agree on all test images)",
                ha="center", va="center", fontsize=12)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return 0

    cols = 4
    rows = math.ceil(len(idx) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.6 * rows))
    axes = np.array(axes).reshape(-1)
    for ax, i in zip(axes, idx):
        path = cnn["paths"][i]
        try:
            img = Image.open(path).convert("RGB").resize((INPUT_SIZE, INPUT_SIZE))
        except Exception:
            img = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE), (200, 200, 200))
        ax.imshow(img)
        ax.axis("off")
        t = cnn["y_true"][i]
        c, cp = cnn["y_pred"][i], cnn["y_prob"][i]
        r, rp = res["y_pred"][i], res["y_prob"][i]
        ax.set_title(
            f"True: {class_names[t]}\n"
            f"CNN: {class_names[c]} ({cp:.2f})\n"
            f"ResNet: {class_names[r]} ({rp:.2f})",
            fontsize=8,
        )
    for ax in axes[len(idx):]:
        ax.axis("off")
    fig.suptitle("Disagreement samples (CNN vs ResNet18)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return len(idx)


# --------------------------------------------------------------------------- #
# 对比表
# --------------------------------------------------------------------------- #
def build_comparison_rows(results: dict, params: dict, train_log: dict | None) -> list[tuple]:
    cnn_m, res_m = results["cnn"]["metrics"], results["resnet"]["metrics"]
    cnn_t, res_t = results["cnn"], results["resnet"]
    train_cnn = (train_log or {}).get("cnn", {})
    train_res = (train_log or {}).get("resnet18", {})

    def fmt_train_time(d):
        v = d.get("train_time_sec")
        if v is None:
            return "N/A"
        return f"{v / 60:.1f} min" if v >= 60 else f"{v:.1f} s"

    def fmt(v):
        return f"{v:.4f}"

    return [
        ("参数量", f"{params['cnn']:,}", f"{params['resnet']:,}"),
        ("训练耗时", fmt_train_time(train_cnn), fmt_train_time(train_res)),
        ("推理总耗时 (s)", f"{cnn_t['elapsed_sec']:.3f}", f"{res_t['elapsed_sec']:.3f}"),
        ("单张平均 (ms)", f"{cnn_t['avg_ms_per_sample']:.3f}", f"{res_t['avg_ms_per_sample']:.3f}"),
        ("准确率 Accuracy", fmt(cnn_m["accuracy"]), fmt(res_m["accuracy"])),
        ("宏 F1 Macro-F1", fmt(cnn_m["f1_macro"]), fmt(res_m["f1_macro"])),
        ("加权 F1 Weighted-F1", fmt(cnn_m["f1_weighted"]), fmt(res_m["f1_weighted"])),
    ]


def write_comparison(rows, out_dir: Path) -> None:
    # Markdown
    md_lines = ["| 指标 | 自定义 CNN | ResNet18 |", "|---|---:|---:|"]
    for name, a, b in rows:
        md_lines.append(f"| {name} | {a} | {b} |")
    (out_dir / "comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    # CSV
    csv_lines = ["metric,CustomCNN,ResNet18"]
    for name, a, b in rows:
        csv_lines.append(f'"{name}",{a},{b}')
    (out_dir / "comparison.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="CNN vs ResNet18 对比评测（成员B）")
    p.add_argument("--data-dir", type=str, default="data/test", help="测试集目录（ImageFolder 结构）")
    p.add_argument("--num-classes", type=int, default=15)
    p.add_argument("--cnn-weights", type=str, default="models/custom_cnn_best.pth")
    p.add_argument("--resnet-weights", type=str, default="models/resnet18_best.pth")
    p.add_argument("--output-dir", type=str, default="outputs/eval")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--train-log", type=str, default=None,
                   help='可选训练日志 JSON，如 {"cnn": {"train_time_sec": 120}, "resnet18": {...}}')
    p.add_argument("--smoke", action="store_true",
                   help="合成数据 + 随机权重跑通闭环，不需要真实数据/权重")
    return p.parse_args()


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def main():
    args = parse_args()
    device = resolve_device(args.device)
    out_dir = (PROJECT_ROOT / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 数据 ----
    if args.smoke:
        num_classes = 3
        data_dir = make_smoke_dataset(PROJECT_ROOT / "data" / "_smoke_test",
                                      num_classes=num_classes, per_class=20)
        print(f"[smoke] 合成测试集已生成: {data_dir}")
    else:
        num_classes = args.num_classes
        data_dir = PROJECT_ROOT / args.data_dir
        if not data_dir.exists():
            raise FileNotFoundError(f"测试集目录不存在: {data_dir}（首次可加 --smoke 跑通闭环）")

    tfm = get_eval_transform()
    dataset = ImageFolderWithPaths(str(data_dir), transform=tfm)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    class_names = dataset.classes
    print(f"测试集: {len(dataset)} 张，{len(class_names)} 类 -> {class_names}")

    # ---- 训练日志（可选） ----
    train_log = None
    if args.train_log:
        with open(args.train_log, encoding="utf-8") as f:
            train_log = json.load(f)

    # ---- 构建并加载模型 ----
    def setup(name: str, weights_path: str) -> tuple:
        wp = PROJECT_ROOT / weights_path
        # 有本地权重时无需下载 ImageNet 预训练权重（加载后会整体覆盖）
        use_pretrained = (not args.smoke) and (not wp.exists())
        model = build_model(name, num_classes=num_classes, pretrained=use_pretrained)
        if args.smoke:
            print(f"[smoke] {name}: 使用随机初始化权重（不加载 {wp.name}）")
        elif wp.exists():
            load_weights(model, wp)
            print(f"{name}: 已加载权重 {wp.name}")
        else:
            print(f"[警告] {name}: 未找到权重 {wp}，使用随机初始化（结果仅供流程验证）")
        model = model.to(device)
        return model, count_parameters(model)

    results, params = {}, {}
    for name, key, wpath in [("cnn", "cnn", args.cnn_weights),
                              ("resnet18", "resnet", args.resnet_weights)]:
        model, n_params = setup(name, wpath)
        params[key] = n_params
        infer = run_inference(model, loader, device)
        metrics = compute_metrics(infer["y_true"], infer["y_pred"], class_names)
        results[key] = {**infer, "metrics": metrics, "params": n_params}
        print(f"{name}: params={n_params:,}  acc={metrics['accuracy']:.4f}  "
              f"macro_f1={metrics['f1_macro']:.4f}  "
              f"耗时={infer['elapsed_sec']:.3f}s")
        # 单模型指标落盘
        (out_dir / f"metrics_{'cnn' if key == 'cnn' else 'resnet'}.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        plot_confusion_matrix(
            metrics["confusion_matrix"], class_names,
            f"Confusion Matrix - {name}",
            out_dir / f"confusion_matrix_{'cnn' if key == 'cnn' else 'resnet'}.png",
        )

    # ---- 分歧样本 ----
    n_disagree = plot_disagreement(results, class_names, out_dir / "disagreement_samples.png")
    print(f"分歧样本数: {n_disagree}")

    # ---- 对比表 + 汇总 ----
    rows = build_comparison_rows(results, params, train_log)
    write_comparison(rows, out_dir)
    print("\n=== 模型对比表 ===")
    for name, a, b in rows:
        print(f"{name:<22} {a:>14} {b:>14}")
    print(f"\n产物目录: {out_dir}")

    # 汇总 JSON
    summary = {
        "num_classes": num_classes,
        "class_names": class_names,
        "device": device,
        "n_test": len(dataset),
        "params": params,
        "cnn": {
            "params": params["cnn"],
            "elapsed_sec": results["cnn"]["elapsed_sec"],
            "avg_ms_per_sample": results["cnn"]["avg_ms_per_sample"],
            **results["cnn"]["metrics"],
        },
        "resnet18": {
            "params": params["resnet"],
            "elapsed_sec": results["resnet"]["elapsed_sec"],
            "avg_ms_per_sample": results["resnet"]["avg_ms_per_sample"],
            **results["resnet"]["metrics"],
        },
        "n_disagreement": n_disagree,
        "comparison_table": [{"metric": r[0], "custom_cnn": r[1], "resnet18": r[2]} for r in rows],
    }
    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
