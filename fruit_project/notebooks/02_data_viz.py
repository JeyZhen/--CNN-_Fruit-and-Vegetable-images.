# -*- coding: utf-8 -*-
"""
02_data_viz.py —— 成员 A 数据可视化脚本（真实场景果蔬数据集）

读取已划分好的 data/{train,val,test,candidates}/<类别>/，生成报告/汇报用图与统计表：
  outputs/class_distribution.png   各类别 train/val/test 数量分组柱状图
  outputs/sample_grid.png          每类一张样本拼图（3×5）
  outputs/data_split_summary.csv   每类各 split 数量与合计

用法（在 fruit_project 目录下，先跑过 prepare_data_v2.py）：
  python notebooks/02_data_viz.py

依赖：matplotlib、pandas、pillow（均在 requirements.txt）。
"""
from __future__ import annotations

import csv
import json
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

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
CLASS_NAMES = ROOT / "models" / "class_names.json"
CLASS_MAP = ROOT / "docs" / "class_map.csv"

SPLITS = ("train", "val", "test", "candidates")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_classes() -> list[str]:
    """类别顺序以 models/class_names.json 为准（与 ImageFolder 字母升序一致）。"""
    return json.loads(CLASS_NAMES.read_text(encoding="utf-8"))


def load_chinese() -> dict[str, str]:
    """读取 docs/class_map.csv 的 文件夹名 -> 中文名 映射。"""
    mapping: dict[str, str] = {}
    if CLASS_MAP.exists():
        with open(CLASS_MAP, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                mapping[row["folder"]] = row["chinese"]
    return mapping


def count_from_dirs(classes: list[str]) -> pd.DataFrame:
    rows = []
    for ci, cls in enumerate(classes):
        row = {"class": cls, "label": ci}
        for split in SPLITS:
            d = DATA_DIR / split / cls
            row[split] = len([p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS]) if d.exists() else 0
        row["total"] = row["train"] + row["val"] + row["test"]
        rows.append(row)
    return pd.DataFrame(rows)


def plot_distribution(df: pd.DataFrame, chinese: dict[str, str], out_path: Path) -> None:
    labels = [f"{chinese.get(c, c)}\n{c}" for c in df["class"]]
    x = np.arange(len(df))
    width = 0.26
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.bar(x - width, df["train"], width, label="训练集", color="#4C72B0")
    ax.bar(x, df["val"], width, label="验证集", color="#55A868")
    ax.bar(x + width, df["test"], width, label="测试集", color="#C44E52")
    ax.set_ylabel("图片数量")
    ax.set_title(f"各类别数据分布（训练/验证/测试），共 {len(df)} 类")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, fontsize=8)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", fontsize=7, padding=1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"已生成：{out_path}")


def plot_sample_grid(classes: list[str], chinese: dict[str, str], out_path: Path, cols: int = 5) -> None:
    n = len(classes)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.7))
    axes = np.array(axes).reshape(rows, cols)
    for i, cls in enumerate(classes):
        r, c = divmod(i, cols)
        ax = axes[r, c]
        img = None
        d = DATA_DIR / "train" / cls
        if d.exists():
            files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)
            if files:
                img = files[int(len(files) * 2 / 3)]  # 取固定位置样本做代表，避免只取排序首图
        if img is not None:
            try:
                with Image.open(img) as im:
                    ax.imshow(im.convert("RGB"))
            except Exception as e:  # noqa: BLE001
                ax.text(0.5, 0.5, f"读取失败\n{e}", ha="center", va="center", fontsize=8)
        else:
            ax.text(0.5, 0.5, "无样本", ha="center", va="center", fontsize=10, color="gray")
        ax.set_title(f"{chinese.get(cls, cls)}（{cls}）", fontsize=9)
        ax.axis("off")
    for j in range(n, rows * cols):
        r, c = divmod(j, cols)
        axes[r, c].axis("off")
    fig.suptitle("各类别样本示意图（每类一张，取自训练集，均为真实场景背景）", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"已生成：{out_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    classes = load_classes()
    chinese = load_chinese()

    df = count_from_dirs(classes)
    df["chinese"] = df["class"].map(lambda c: chinese.get(c, ""))
    df = df[["class", "chinese", "label", "train", "val", "test", "candidates", "total"]]
    df.to_csv(OUT_DIR / "data_split_summary.csv", index=False, encoding="utf-8-sig")
    print(f"已生成：{OUT_DIR / 'data_split_summary.csv'}")

    plot_distribution(df, chinese, OUT_DIR / "class_distribution.png")
    plot_sample_grid(classes, chinese, OUT_DIR / "sample_grid.png")

    print("\n===== 数据划分汇总 =====")
    print(df[["class", "chinese", "train", "val", "test", "candidates"]].to_string(index=False))
    print(
        f"\n合计  训练={df['train'].sum()}  验证={df['val'].sum()}  "
        f"测试={df['test'].sum()}  候选库={df['candidates'].sum()}"
    )


if __name__ == "__main__":
    main()
