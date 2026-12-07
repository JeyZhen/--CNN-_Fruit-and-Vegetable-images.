# 从真实场景果蔬数据集（Kaggle Fruits_Vegetables）构建 15 类数据集
#
# 数据源：data/raw_new/Fruits_Vegetables/{train,test}/<class>/（真实场景图片）
#   - 每类 train 仅 70~100 张、test 仅 10 张 → val 从 train 中划分，test 保持不变
#   - 类别文件夹名统一为小写无空格（bell pepper → bellpepper 等）
#
# 输出：
#   data/train|val|test|candidates/<15类>/
#   docs/class_map.csv、docs/data_split.csv
import csv
import random
import shutil
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "raw_new" / "Fruits_Vegetables"

# 目标 15 类：(输出文件夹名, 源文件夹名, 中文名)
CLASSES = [
    ("apple", "apple", "苹果"),
    ("banana", "banana", "香蕉"),
    ("orange", "orange", "橙子"),
    ("lemon", "lemon", "柠檬"),
    ("grape", "grapes", "葡萄"),
    ("kiwi", "kiwi", "猕猴桃"),
    ("mango", "mango", "芒果"),
    ("pineapple", "pineapple", "菠萝"),
    ("pomegranate", "pomegranate", "石榴"),
    ("tomato", "tomato", "番茄"),
    ("watermelon", "watermelon", "西瓜"),
    ("carrot", "carrot", "胡萝卜"),
    ("cucumber", "cucumber", "黄瓜"),
    ("bellpepper", "bell pepper", "彩椒"),
    ("eggplant", "eggplant", "茄子"),
]

VAL_RATIO = 0.2       # 从 train 划 20% 作验证集
CAND_PER_CLASS = 15   # 候选库每类 15 张（数据少，少抽点）
SEED = 42
IMAGE_SIZE = 224
JPEG_QUALITY = 90

EXTS = {".jpg", ".jpeg", ".png"}


def list_imgs(d: Path):
    return [p for p in d.iterdir() if p.suffix.lower() in EXTS]


def main():
    if not SRC.exists():
        sys.exit(f"源数据不存在: {SRC}（先解压 archive.zip 到 data/raw_new/）")

    # 清空旧数据集（Fruits-360 版）
    for split in ("train", "val", "test", "candidates"):
        d = ROOT / "data" / split
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    rng = random.Random(SEED)
    split_rows = []

    for out_name, src_name, zh in CLASSES:
        train_imgs = list_imgs(SRC / "train" / src_name)
        test_imgs = list_imgs(SRC / "test" / src_name)
        rng.shuffle(train_imgs)

        n_val = max(1, round(len(train_imgs) * VAL_RATIO))
        val, train = train_imgs[:n_val], train_imgs[n_val:]
        cand = train[:CAND_PER_CLASS]  # 候选库从训练集抽

        for split, imgs in (("train", train), ("val", val), ("test", test_imgs), ("candidates", cand)):
            dst = ROOT / "data" / split / out_name
            dst.mkdir(parents=True, exist_ok=True)
            for i, p in enumerate(imgs):
                # 统一压缩为 224×224 JPEG，便于在 GitHub 共享预处理数据集
                with Image.open(p) as im:
                    im.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC).save(
                        dst / f"{i:04d}.jpg", "JPEG", quality=JPEG_QUALITY
                    )

        split_rows.append({"folder": out_name, "chinese": zh, "train": len(train),
                           "val": len(val), "test": len(test_imgs), "candidates": len(cand)})
        print(f"{out_name:12s} train={len(train)} val={len(val)} test={len(test_imgs)} cand={len(cand)}")

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    with open(docs / "class_map.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["folder", "source_class", "chinese"])
        for out_name, src_name, zh in CLASSES:
            w.writerow([out_name, src_name, zh])
    with open(docs / "data_split.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["folder", "chinese", "train", "val", "test", "candidates"])
        w.writeheader()
        w.writerows(split_rows)

    # 更新 models/class_names.json（必须与 ImageFolder 的字母升序一致，否则推理标签错位）
    import json
    with open(ROOT / "models" / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(sorted(c[0] for c in CLASSES), f, ensure_ascii=False, indent=1)

    total = sum(r["train"] + r["val"] + r["test"] + r["candidates"] for r in split_rows)
    print(f"\n完成，共 {total} 张。类别清单 -> docs/class_map.csv，划分清单 -> docs/data_split.csv")


if __name__ == "__main__":
    main()
