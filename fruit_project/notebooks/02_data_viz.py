"""
02_data_viz.py —— 成员 A 数据可视化脚本

依赖 01_data_prepare.py 的产出，生成汇报/报告用图：
  outputs/class_distribution.png   各类别 train/val/test 数量分组柱状图
  outputs/sample_grid.png          每类一张样本拼图（3x5）
  outputs/data_split_summary.csv   （若不存在则按目录重新统计）

用法（在 fruit_project 目录下，先跑过 01）：
  python notebooks/02_data_viz.py

依赖：matplotlib、pandas、pillow（均在 requirements.txt）。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 无界面后端，服务器/CI 也能跑
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

# Windows 中文字体，避免图中中文变方框
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="生成数据分布图与样本拼图")
    p.add_argument("--data-dir", default="data", help="数据根目录（含 train/val/test）")
    p.add_argument("--classes-file", default="data/classes.txt")
    p.add_argument("--summary-csv", default="outputs/data_split_summary.csv")
    p.add_argument("--outputs-dir", default="outputs")
    return p.parse_args()


def load_classes(classes_file: Path) -> list[str]:
    classes = []
    for line in classes_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            classes.append(line)
    return classes


def count_from_dirs(data_dir: Path, classes: list[str]) -> pd.DataFrame:
    """从目录结构统计每类各 split 的图片数（CSV 缺失时的兜底）。"""
    rows = []
    for ci, cls in enumerate(classes):
        row = {"class": cls, "label": ci, "raw": 0, "candidates": 0}
        for split in ("train", "val", "test"):
            d = data_dir / split / cls
            row[split] = len([p for p in d.glob("*") if p.suffix.lower() in IMG_EXTS]) if d.exists() else 0
        rows.append(row)
    return pd.DataFrame(rows)


def plot_distribution(df: pd.DataFrame, out_path: Path) -> None:
    classes = df["class"].tolist()
    x = np.arange(len(classes))
    width = 0.25
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - width, df["train"], width, label="训练集", color="#4C72B0")
    ax.bar(x, df["val"], width, label="验证集", color="#55A868")
    ax.bar(x + width, df["test"], width, label="测试集", color="#C44E52")
    ax.set_ylabel("图片数量")
    ax.set_title("各类别数据分布（训练/验证/测试）")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=35, ha="right")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    # 在柱顶标数值
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", fontsize=8, padding=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"已生成：{out_path}")


def plot_sample_grid(data_dir: Path, classes: list[str], out_path: Path, cols: int = 5) -> None:
    n = len(classes)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.6))
    axes = np.array(axes).reshape(rows, cols)
    for i, cls in enumerate(classes):
        r, c = divmod(i, cols)
        ax = axes[r, c]
        img = None
        d = data_dir / "train" / cls
        if d.exists():
            for p in sorted(d.glob("*")):
                if p.suffix.lower() in IMG_EXTS:
                    img = p
                    break
        if img is not None:
            try:
                with Image.open(img) as im:
                    ax.imshow(im.convert("RGB"))
            except Exception as e:  # noqa: BLE001
                ax.text(0.5, 0.5, f"读取失败\n{e}", ha="center", va="center", fontsize=8)
        else:
            ax.text(0.5, 0.5, "无样本", ha="center", va="center", fontsize=10, color="gray")
        ax.set_title(f"{cls}\n(label={i})", fontsize=9)
        ax.axis("off")
    # 隐藏多余子图
    for j in range(n, rows * cols):
        r, c = divmod(j, cols)
        axes[r, c].axis("off")
    fig.suptitle("各类别样本示意图（每类一张，取自训练集）", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"已生成：{out_path}")


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    outputs_dir = Path(args.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    classes = load_classes(Path(args.classes_file))

    summary_csv = Path(args.summary_csv)
    if summary_csv.exists():
        df = pd.read_csv(summary_csv, encoding="utf-8-sig")
        # 保证顺序与 classes.txt 一致
        df = df.set_index("class").loc[classes].reset_index()
    else:
        print(f"[提示] 未找到 {summary_csv}，改为从目录统计。")
        df = count_from_dirs(data_dir, classes)
        df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
        print(f"已生成：{summary_csv}")

    plot_distribution(df, outputs_dir / "class_distribution.png")
    plot_sample_grid(data_dir, classes, outputs_dir / "sample_grid.png")

    # 控制台打印汇总
    print("\n===== 数据划分汇总 =====")
    print(df[["class", "train", "val", "test"]].to_string(index=False))
    print(f"\n合计  训练={df['train'].sum()}  验证={df['val'].sum()}  测试={df['test'].sum()}")


if __name__ == "__main__":
    main()
