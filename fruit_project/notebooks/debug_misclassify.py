# -*- coding: utf-8 -*-
"""排查：用 Predictor（与网页同一路径）抽样预测测试集，打印真实标签 vs 预测"""
import random
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.infer import Predictor

random.seed(0)
p = Predictor("cnn")

samples = []
for class_dir in sorted((ROOT / "data" / "test").iterdir()):
    if class_dir.is_dir():
        imgs = sorted(class_dir.glob("*.jpg"))
        samples.append((class_dir.name, random.choice(imgs)))

wrong = 0
for true_label, img_path in samples:
    r = p.predict(Image.open(img_path))
    mark = "" if r["label"] == true_label else "  <<< 错误"
    if r["label"] != true_label:
        wrong += 1
    print(f"真实={true_label:12s} 预测={r['label']:12s} 置信度={r['confidence']:.4f} 相似度={r['max_sim']}{mark}")

print(f"\n共 {len(samples)} 张，错 {wrong} 张")
