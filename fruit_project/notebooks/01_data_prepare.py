"""
01_data_prepare.py —— 成员 A 数据准备与划分脚本（全队可复现）

功能：
  1. 读取 data/classes.txt 中的 15 个类别（行号 = 标签，字母升序）。
  2. 从 Fruits-360 原始数据（data/raw）中收集每类图片，均衡采样到每类上限。
  3. 按 8:1:1 随机划分到 data/train、data/val、data/test（固定种子，可复现）。
  4. 统一 resize 到 224x224，转 RGB，存为 JPEG。
  5. 从训练集抽样构建相似图检索候选库 data/candidates。
  6. 产出可追溯清单：outputs/data_split_manifest.json + outputs/data_split_summary.csv。

用法（在 fruit_project 目录下）：
  python notebooks/01_data_prepare.py
  python notebooks/01_data_prepare.py --per-class 600 --image-size 224 --seed 42
  python notebooks/01_data_prepare.py --overwrite        # 目标目录已存在时强制覆盖

依赖：pillow（已在 requirements.txt）。其余均为标准库。
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

from PIL import Image

# 支持的图片扩展名
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fruits-360 子集筛选、均衡采样与 8:1:1 划分")
    p.add_argument("--raw-dir", default="data/raw", help="Fruits-360 原始数据根目录")
    p.add_argument("--out-dir", default="data", help="输出根目录（含 train/val/test/candidates）")
    p.add_argument("--classes-file", default="data/classes.txt", help="类别清单，行号=标签")
    p.add_argument("--per-class", type=int, default=600, help="每类采样上限（张）")
    p.add_argument("--train", type=float, default=0.8, help="训练集比例")
    p.add_argument("--val", type=float, default=0.1, help="验证集比例")
    p.add_argument("--test", type=float, default=0.1, help="测试集比例")
    p.add_argument("--image-size", type=int, default=224, help="统一 resize 边长")
    p.add_argument("--seed", type=int, default=42, help="随机种子（保证可复现）")
    p.add_argument("--candidates-per-class", type=int, default=20, help="每类候选库采样数")
    p.add_argument("--overwrite", action="store_true", help="目标目录已存在时清空后重写")
    p.add_argument("--outputs-dir", default="outputs", help="manifest/统计表输出目录")
    return p.parse_args()


def load_classes(classes_file: Path) -> list[str]:
    """读取 classes.txt，忽略空行和 # 注释，保持文件中的顺序（应为字母升序）。"""
    if not classes_file.exists():
        sys.exit(f"[错误] 找不到类别清单：{classes_file}")
    classes = []
    for line in classes_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        classes.append(line)
    if not classes:
        sys.exit("[错误] classes.txt 为空")
    return classes


def collect_class_images(raw_dir: Path, class_name: str) -> list[Path]:
    """在 raw_dir 下递归收集某一类的所有图片（兼容 Fruits-360 的 Training/Test 布局）。"""
    found: list[Path] = []
    for p in raw_dir.rglob(f"{class_name}/*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            found.append(p)
    return found


def split_indices(n: int, ratios: tuple[float, float, float], rng: random.Random) -> tuple[list[int], list[int], list[int]]:
    """给定数量与比例，返回打乱后的 train/val/test 索引列表。"""
    idx = list(range(n))
    rng.shuffle(idx)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    # test 取剩余，避免四舍五入导致丢样本
    train = idx[:n_train]
    val = idx[n_train:n_train + n_val]
    test = idx[n_train + n_val:]
    return train, val, test


def resize_and_save(src: Path, dst: Path, size: int) -> None:
    """打开图片 → 转 RGB → resize → 存 JPEG。失败则抛出，由上层记录。"""
    with Image.open(src) as im:
        im = im.convert("RGB").resize((size, size), Image.BICUBIC)
        im.save(dst, "JPEG", quality=95)


def ensure_clean_dir(path: Path, overwrite: bool) -> None:
    """清理输出目录，但保留 .gitkeep（仓库已跟踪的占位文件，删除会造成无关 diff）。"""
    if path.exists():
        contents = [p for p in path.iterdir() if p.name != ".gitkeep"]
        if contents:
            if not overwrite:
                sys.exit(
                    f"[错误] 目标目录非空：{path}\n"
                    f"       为避免覆盖已有数据，请加 --overwrite 确认重跑，或先手动清理。"
                )
            for p in contents:
                if p.is_dir():
                    shutil.rmtree(p)
                else:
                    p.unlink()
    path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    outputs_dir = Path(args.outputs_dir)
    classes = load_classes(Path(args.classes_file))

    ratios = (args.train, args.val, args.test)
    if abs(sum(ratios) - 1.0) > 1e-6:
        sys.exit(f"[错误] 划分比例之和必须为 1，当前为 {sum(ratios):.4f}")

    if not raw_dir.exists():
        sys.exit(
            f"[错误] 原始数据目录不存在：{raw_dir}\n"
            f"       请先按 README 第 6 节下载 Fruits-360 并解压到该目录。"
        )

    # 准备输出目录
    for split in ("train", "val", "test"):
        ensure_clean_dir(out_dir / split, args.overwrite)
    ensure_clean_dir(out_dir / "candidates", args.overwrite)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    manifest: dict = {
        "classes": classes,
        "seed": args.seed,
        "split_ratios": {"train": ratios[0], "val": ratios[1], "test": ratios[2]},
        "per_class_cap": args.per_class,
        "image_size": args.image_size,
        "splits": {"train": {}, "val": {}, "test": {}},
        "candidates": {},
        "missing_classes": [],
    }
    summary_rows: list[dict] = []

    found_any = False
    for ci, cls in enumerate(classes):
        imgs = collect_class_images(raw_dir, cls)
        if not imgs:
            print(f"[警告] 未找到类别 [{cls}] 的图片，已跳过（请检查 raw_dir 下是否存在该文件夹）")
            manifest["missing_classes"].append(cls)
            summary_rows.append({"class": cls, "label": ci,
                                 "raw": 0, "train": 0, "val": 0, "test": 0, "candidates": 0})
            continue
        found_any = True

        # 排序后再采样，保证可复现
        imgs = sorted(imgs, key=lambda x: str(x))
        if len(imgs) > args.per_class:
            imgs = rng.sample(imgs, args.per_class)

        n = len(imgs)
        train_i, val_i, test_i = split_indices(n, ratios, rng)

        counts = {"train": 0, "val": 0, "test": 0}
        for split_name, idx_list in (("train", train_i), ("val", val_i), ("test", test_i)):
            dst_dir = out_dir / split_name / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            saved = []
            for j, i in enumerate(idx_list, 1):
                dst = dst_dir / f"{ci:02d}_{split_name}_{j:04d}.jpg"
                try:
                    resize_and_save(imgs[i], dst, args.image_size)
                    saved.append(dst.name)
                    counts[split_name] += 1
                except Exception as e:  # noqa: BLE001
                    print(f"[警告] 跳过损坏图片 {imgs[i]}：{e}")
            manifest["splits"][split_name][cls] = saved

        # 候选库：从训练集里抽 candidates-per-class 张（不占测试集）
        train_saved = manifest["splits"]["train"].get(cls, [])
        cand_dir = out_dir / "candidates" / cls
        cand_dir.mkdir(parents=True, exist_ok=True)
        k = min(args.candidates_per_class, len(train_saved))
        chosen = rng.sample(train_saved, k) if k else []
        for fname in chosen:
            shutil.copy2(out_dir / "train" / cls / fname, cand_dir / fname)
        manifest["candidates"][cls] = chosen

        summary_rows.append({
            "class": cls, "label": ci, "raw": len(imgs),
            "train": counts["train"], "val": counts["val"], "test": counts["test"],
            "candidates": len(chosen),
        })
        print(f"[{cls:>22}] raw={len(imgs):>4} -> "
              f"train={counts['train']:>3} val={counts['val']:>3} test={counts['test']:>3} "
              f"candidates={len(chosen):>2}")

    if not found_any:
        sys.exit("[错误] 没有任何类别找到图片，请检查 raw_dir 路径与类别名拼写。")

    # 写 manifest
    (outputs_dir / "data_split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 写 summary CSV
    import csv
    csv_path = outputs_dir / "data_split_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "label", "raw", "train", "val", "test", "candidates"])
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    # 汇总
    total_train = sum(r["train"] for r in summary_rows)
    total_val = sum(r["val"] for r in summary_rows)
    total_test = sum(r["test"] for r in summary_rows)
    total_cand = sum(r["candidates"] for r in summary_rows)
    n_found = sum(1 for r in summary_rows if r["raw"] > 0)
    print("\n===== 划分完成 =====")
    print(f"类别数：{n_found}/{len(classes)}（缺失 {len(manifest['missing_classes'])} 类）")
    print(f"训练集：{total_train}  验证集：{total_val}  测试集：{total_test}  候选库：{total_cand}")
    print(f"清单：{outputs_dir / 'data_split_manifest.json'}")
    print(f"统计：{csv_path}")
    if manifest["missing_classes"]:
        print(f"[注意] 缺失类别：{manifest['missing_classes']}")


if __name__ == "__main__":
    main()
