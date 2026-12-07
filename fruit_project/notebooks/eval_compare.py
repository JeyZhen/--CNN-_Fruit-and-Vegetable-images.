#!/usr/bin/env python
"""成员B：CNN vs ResNet18 对比评测脚本（与正式训练口径一致）。

口径说明
--------
- 模型结构：`models/model.py` 中的 `CustomCNN` / `build_resnet18`；
- 输入尺寸：96×96（与 `notebooks/train.py`、`models/infer.py` 一致）；
- 权重格式：`train.py` 保存的 `state_dict`；
- 类别顺序：`models/class_names.json`；
- 训练耗时：默认从 `outputs/train_log_cnn.csv`、`outputs/train_log_resnet18.csv`
  的 `seconds` 列求和。

产物（默认 outputs/eval/）
--------------------------
comparison.md / comparison.csv   模型对比表
metrics_cnn.json / metrics_resnet.json  单模型指标
confusion_matrix_cnn.png / confusion_matrix_resnet.png  混淆矩阵
disagreement_samples.png         两模型预测不一致样本
eval_summary.json                汇总

用法
----
    # 无权重时自检（合成数据 + 随机初始化，不写正式产物目录）
    python notebooks/eval_compare.py --smoke

    # 正式评测
    python notebooks/eval_compare.py \
        --data-dir data/test \
        --cnn-weights models/custom_cnn_best.pth \
        --resnet-weights models/resnet18_best.pth \
        --output-dir outputs/eval
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.model import CustomCNN, build_resnet18, IMG_SIZE  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_eval_transform() -> transforms.Compose:
    """与 models/infer.py、notebooks/evaluate.py 完全一致。"""
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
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


def make_smoke_dataset(root: Path, class_names, per_class: int = 5) -> Path:
    """按真实类别名生成合成图，保证类别顺序与 class_names.json 一致。"""
    import shutil

    if root.exists():  # 清理上一次 smoke 留下的旧类别目录
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    for c, name in enumerate(class_names):
        class_dir = root / name
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            arr = np.random.randint(0, 255, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            Image.fromarray(arr).save(class_dir / f"img_{i}.png")
    return root


@torch.no_grad()
def run_inference(model, loader, device: str) -> dict:
    model.eval()
    y_true, y_pred, y_prob, paths = [], [], [], []
    start = time.perf_counter()
    for imgs, labels, ps in loader:
        imgs = imgs.to(device)
        probs = torch.softmax(model(imgs), dim=1)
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
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "per_class": classification_report(
            y_true, y_pred, target_names=class_names, labels=labels,
            output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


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
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=7)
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
        try:
            img = Image.open(cnn["paths"][i]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (200, 200, 200))
        ax.imshow(img)
        ax.axis("off")
        t = cnn["y_true"][i]
        ax.set_title(
            f"True: {class_names[t]}\n"
            f"CNN: {class_names[cnn['y_pred'][i]]} ({cnn['y_prob'][i]:.2f})\n"
            f"ResNet: {class_names[res['y_pred'][i]]} ({res['y_prob'][i]:.2f})",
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
# 训练日志（CSV）
# --------------------------------------------------------------------------- #
def read_train_seconds(path: Path) -> float | None:
    """读取 train.py 产出的训练日志，返回总训练秒数。"""
    if not path or not path.exists():
        return None
    try:
        with open(path, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        return round(sum(float(r["seconds"]) for r in rows), 1)
    except (KeyError, ValueError):
        return None


def build_comparison_rows(results: dict, params: dict, train_seconds: dict) -> list[tuple]:
    cnn_m, res_m = results["cnn"]["metrics"], results["resnet"]["metrics"]
    cnn_t, res_t = results["cnn"], results["resnet"]

    def fmt_train_time(v):
        if v is None:
            return "N/A"
        return f"{v / 60:.1f} min" if v >= 60 else f"{v:.1f} s"

    def fmt(v):
        return f"{v:.4f}"

    return [
        ("参数量", f"{params['cnn']:,}", f"{params['resnet']:,}"),
        ("训练耗时", fmt_train_time(train_seconds.get("cnn")), fmt_train_time(train_seconds.get("resnet"))),
        ("推理总耗时 (s)", f"{cnn_t['elapsed_sec']:.3f}", f"{res_t['elapsed_sec']:.3f}"),
        ("单张平均 (ms)", f"{cnn_t['avg_ms_per_sample']:.3f}", f"{res_t['avg_ms_per_sample']:.3f}"),
        ("准确率 Accuracy", fmt(cnn_m["accuracy"]), fmt(res_m["accuracy"])),
        ("宏 F1 Macro-F1", fmt(cnn_m["f1_macro"]), fmt(res_m["f1_macro"])),
        ("加权 F1 Weighted-F1", fmt(cnn_m["f1_weighted"]), fmt(res_m["f1_weighted"])),
    ]


def write_comparison(rows, out_dir: Path) -> None:
    md_lines = ["| 指标 | CNN | ResNet18 |", "|---|---:|---:|"]
    for name, a, b in rows:
        md_lines.append(f"| {name} | {a} | {b} |")
    (out_dir / "comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    csv_lines = ["metric,CNN,ResNet18"]
    for name, a, b in rows:
        csv_lines.append(f'"{name}",{a},{b}')
    (out_dir / "comparison.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description="CNN vs ResNet18 对比评测（成员B，96×96 口径）")
    p.add_argument("--data-dir", type=str, default="data/test")
    p.add_argument("--cnn-weights", type=str, default="models/custom_cnn_best.pth")
    p.add_argument("--resnet-weights", type=str, default="models/resnet18_best.pth")
    p.add_argument("--output-dir", type=str, default="outputs/eval")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--cnn-train-log", type=str, default="outputs/train_log_cnn.csv")
    p.add_argument("--resnet-train-log", type=str, default="outputs/train_log_resnet18.csv")
    p.add_argument("--smoke", action="store_true",
                   help="合成数据 + 随机初始化跑通闭环（产物写到 outputs/_smoke，不覆盖正式结果）")
    return p.parse_args()


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def main():
    args = parse_args()
    device = resolve_device(args.device)
    class_names = json.loads((PROJECT_ROOT / "models" / "class_names.json").read_text(encoding="utf-8"))

    out_dir = PROJECT_ROOT / ("outputs/_smoke" if args.smoke else args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 数据 ----
    if args.smoke:
        data_dir = make_smoke_dataset(PROJECT_ROOT / "data" / "_smoke_test", class_names)
        print(f"[smoke] 合成测试集: {data_dir}")
    else:
        data_dir = PROJECT_ROOT / args.data_dir
        if not data_dir.exists():
            raise SystemExit(f"测试集目录不存在: {data_dir}（首次可加 --smoke 自检）")

    dataset = ImageFolderWithPaths(str(data_dir), transform=get_eval_transform())
    if len(dataset.classes) != len(class_names) or dataset.classes != class_names:
        raise SystemExit(
            f"测试集类别与 models/class_names.json 不一致：\n"
            f"  test: {dataset.classes}\n  json: {class_names}"
        )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"测试集: {len(dataset)} 张，{len(class_names)} 类，输入 {IMG_SIZE}×{IMG_SIZE}")

    # ---- 模型 ----
    def build(name: str, weights_path: str):
        model = CustomCNN() if name == "cnn" else build_resnet18(pretrained=False)
        wp = PROJECT_ROOT / weights_path
        if args.smoke:
            print(f"[smoke] {name}: 随机初始化")
        elif wp.exists():
            model.load_state_dict(torch.load(wp, map_location="cpu", weights_only=True))
            print(f"{name}: 已加载 {wp.name}")
        else:
            raise SystemExit(f"{name}: 权重不存在 {wp}（可先加 --smoke 自检）")
        return model.to(device)

    results, params = {}, {}
    for name, key, wpath in [("cnn", "cnn", args.cnn_weights),
                             ("resnet18", "resnet", args.resnet_weights)]:
        model = build(name, wpath)
        params[key] = sum(p.numel() for p in model.parameters())
        infer = run_inference(model, loader, device)
        metrics = compute_metrics(infer["y_true"], infer["y_pred"], class_names)
        results[key] = {**infer, "metrics": metrics, "params": params[key]}
        print(f"{name}: params={params[key]:,}  acc={metrics['accuracy']:.4f}  "
              f"macro_f1={metrics['f1_macro']:.4f}  耗时={infer['elapsed_sec']:.3f}s")
        (out_dir / f"metrics_{key}.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        plot_confusion_matrix(
            metrics["confusion_matrix"], class_names,
            f"Confusion Matrix - {name} (test acc={metrics['accuracy']:.4f})",
            out_dir / f"confusion_matrix_{key}.png",
        )

    # ---- 分歧样本 ----
    n_disagree = plot_disagreement(results, class_names, out_dir / "disagreement_samples.png")
    print(f"分歧样本数: {n_disagree}")

    # ---- 训练耗时（CSV） ----
    train_seconds = {
        "cnn": read_train_seconds(PROJECT_ROOT / args.cnn_train_log),
        "resnet": read_train_seconds(PROJECT_ROOT / args.resnet_train_log),
    }

    # ---- 对比表 + 汇总 ----
    rows = build_comparison_rows(results, params, train_seconds)
    write_comparison(rows, out_dir)
    print("\n=== 模型对比表 ===")
    for name, a, b in rows:
        print(f"{name:<22} {a:>14} {b:>14}")
    print(f"\n产物目录: {out_dir}")

    summary = {
        "class_names": class_names,
        "device": device,
        "input_size": IMG_SIZE,
        "n_test": len(dataset),
        "params": params,
        "train_time_sec": train_seconds,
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
        "comparison_table": [{"metric": r[0], "cnn": r[1], "resnet18": r[2]} for r in rows],
    }
    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
