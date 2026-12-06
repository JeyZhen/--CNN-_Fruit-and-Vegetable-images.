# -*- coding: utf-8 -*-
"""验证特征相似度能否区分正常图和域外图（噪声/纯白/模糊）"""
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.infer import Predictor

p = Predictor("cnn")
with open(ROOT / "data" / "candidates" / "features.pkl", "rb") as f:
    candidates = pickle.load(f)
feats = np.stack([c[1] for c in candidates])
feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)


def max_sim(img):
    feat = p.predict(img)["feature"]
    feat = feat / (np.linalg.norm(feat) + 1e-8)
    return float((feats @ feat).max())


cases = {"随机噪声图": Image.fromarray((np.random.rand(256, 256, 3) * 255).astype("uint8")),
         "纯白图": Image.new("RGB", (256, 256), (255, 255, 255))}
sample = next((ROOT / "data" / "test").rglob("*.jpg"))
fruit = Image.open(sample).convert("RGB")
cases[f"模糊水果图({sample.parent.name})"] = fruit.filter(ImageFilter.GaussianBlur(15))
cases[f"正常水果图({sample.parent.name})"] = fruit

for name, img in cases.items():
    print(f"{name}: 与候选库最大余弦相似度 = {max_sim(img):.4f}")
