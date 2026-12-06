# -*- coding: utf-8 -*-
"""
生成相似图检索候选库特征：对 data/candidates/ 下每张图提取特征向量，
保存为 data/candidates/features_<model>.pkl（每个模型各自的特征空间）。

用法（在 fruit_project 目录下运行，需先训练好对应模型）：
    python notebooks/build_candidates.py            # 两个模型都生成
    python notebooks/build_candidates.py --model cnn
"""
import argparse
import pickle
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.infer import Predictor

CAND_DIR = ROOT / "data" / "candidates"


def build(model_name):
    predictor = Predictor(model_name)
    items = []
    exts = {".jpg", ".jpeg", ".png"}
    for class_dir in sorted(CAND_DIR.iterdir()):
        if not class_dir.is_dir():
            continue
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() not in exts:
                continue
            feature = predictor.predict(Image.open(img_path))["feature"]
            items.append((str(img_path), feature))
    out = CAND_DIR / f"features_{model_name}.pkl"
    with open(out, "wb") as f:
        pickle.dump(items, f)
    print(f"[{model_name}] 候选库特征已生成：{len(items)} 张图 → {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "resnet18"], default=None)
    args = ap.parse_args()
    for name in ([args.model] if args.model else ["cnn", "resnet18"]):
        build(name)


if __name__ == "__main__":
    main()
