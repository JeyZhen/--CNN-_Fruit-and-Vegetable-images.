# -*- coding: utf-8 -*-
"""
数据准备脚本：从 Fruits-360 原始数据中筛选 15 类，均衡抽样并划分数据集。

用法（在 fruit_project 目录下运行）：
    python notebooks/prepare_data.py

输入：data/raw/新建文件夹/fruits-360/（Training、Test 两个官方目录）
输出：
    data/train/  每类 320 张（来自官方 Training）
    data/val/    每类 80 张（来自官方 Training）
    data/test/   每类 80 张（来自官方 Test）
    data/candidates/ 每类 25 张（从 train 中抽取，相似图检索候选库）
    docs/data_split.csv   划分清单（报告第 2 章用）
    docs/class_map.csv    类别名对照（源类别名/文件夹名/中文名）
"""
import csv
import random
import shutil
from pathlib import Path

random.seed(42)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "新建文件夹" / "fruits-360"

# 15 类：输出文件夹名 → (中文名, [源类别品种列表])
# 每类混合多个品种，保证类别内多样性（修复单品种导致的泛化失败问题）
CLASSES = {
    "apple": ("苹果", ["Apple Braeburn", "Apple Red 1", "Apple Red 2", "Apple Red Delicious", "Apple Golden 1", "Apple Granny Smith"]),
    "banana": ("香蕉", ["Banana", "Banana Red"]),
    "orange": ("橙子", ["Orange"]),
    "lemon": ("柠檬", ["Lemon", "Lemon Meyer"]),
    "strawberry": ("草莓", ["Strawberry", "Strawberry Wedge"]),
    "grape": ("葡萄", ["Grape Pink", "Grape White"]),
    "kiwi": ("猕猴桃", ["Kiwi"]),
    "mango": ("芒果", ["Mango"]),
    "peach": ("桃子", ["Peach", "Peach Flat", "Nectarine"]),
    "pineapple": ("菠萝", ["Pineapple", "Pineapple Mini"]),
    "cherry": ("樱桃", ["Cherry 1", "Cherry 2", "Cherry Rainier"]),
    "cantaloupe": ("哈密瓜", ["Cantaloupe 1", "Cantaloupe 2"]),
    "tomato": ("番茄", ["Tomato 1", "Tomato 2", "Tomato 3", "Tomato 4"]),
    "avocado": ("牛油果", ["Avocado", "Avocado ripe"]),
    "pomegranate": ("石榴", ["Pomegranate"]),
}

N_TRAIN, N_VAL, N_TEST, N_CAND = 320, 80, 80, 25


def list_images(folder: Path):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def copy_files(files, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for i, src in enumerate(files):
        shutil.copy2(src, dst / f"{i:04d}{src.suffix.lower()}")


def main():
    train_src = RAW / "Training"
    test_src = RAW / "Test"
    if not train_src.is_dir() or not test_src.is_dir():
        raise SystemExit(f"找不到原始数据目录：{RAW}，请先解压数据集")

    manifest = []
    mapping = []
    for out_name, (zh, varieties) in CLASSES.items():
        train_imgs, test_imgs = [], []
        for v in varieties:
            tr_dir, te_dir = train_src / v, test_src / v
            if not tr_dir.is_dir() or not te_dir.is_dir():
                raise SystemExit(f"品种不存在：{v}，请检查源数据集类别名")
            train_imgs += list_images(tr_dir)
            test_imgs += list_images(te_dir)

        if len(train_imgs) < N_TRAIN + N_VAL:
            raise SystemExit(f"{out_name} 训练图片不足 {N_TRAIN + N_VAL} 张（只有 {len(train_imgs)}）")
        if len(test_imgs) < N_TEST:
            raise SystemExit(f"{out_name} 测试图片不足 {N_TEST} 张（只有 {len(test_imgs)}）")

        random.shuffle(train_imgs)
        random.shuffle(test_imgs)
        train_files = train_imgs[:N_TRAIN]
        val_files = train_imgs[N_TRAIN:N_TRAIN + N_VAL]
        test_files = test_imgs[:N_TEST]

        copy_files(train_files, ROOT / "data" / "train" / out_name)
        copy_files(val_files, ROOT / "data" / "val" / out_name)
        copy_files(test_files, ROOT / "data" / "test" / out_name)
        copy_files(random.sample(train_files, N_CAND), ROOT / "data" / "candidates" / out_name)

        mapping.append((out_name, "|".join(varieties), zh))
        manifest.append((out_name, zh, len(train_files), len(val_files), len(test_files), N_CAND))
        print(f"{out_name:12s} ({len(varieties)}个品种) train={len(train_files)} val={len(val_files)} test={len(test_files)}")

    (ROOT / "docs").mkdir(exist_ok=True)
    with open(ROOT / "docs" / "class_map.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([("folder", "source_class", "chinese")] + mapping)
    with open(ROOT / "docs" / "data_split.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([("class", "chinese", "train", "val", "test", "candidates")] + manifest)

    total = sum(r[2] + r[3] + r[4] for r in manifest)
    print(f"\n完成：{len(manifest)} 类，共 {total} 张图片，划分清单已存 docs/data_split.csv")


if __name__ == "__main__":
    main()
