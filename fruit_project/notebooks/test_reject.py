# -*- coding: utf-8 -*-
"""双信号拒识验证：随机噪声图、纯色图、模糊水果图在不同阈值下是否被正确拒识"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.infer import Predictor

p = Predictor("cnn")

cases = {
    "随机噪声图": Image.fromarray((np.random.rand(256, 256, 3) * 255).astype("uint8")),
    "纯白图": Image.new("RGB", (256, 256), (255, 255, 255)),
}

# 找一张测试集水果图，强模糊后模拟"拍糊了"
sample = next((ROOT / "data" / "test").rglob("*.jpg"))
fruit = Image.open(sample).convert("RGB")
cases[f"模糊水果图({sample.parent.name})"] = fruit.filter(ImageFilter.GaussianBlur(15))
cases[f"正常水果图({sample.parent.name})"] = fruit

for name, img in cases.items():
    r = p.predict(img, threshold=0.70, sim_threshold=0.95)
    status = "通过" if r["accepted"] else f"拒识({r['reject_reason']})"
    print(f"{name}: {status}  预测={r['label']}  置信度={r['confidence']:.4f}  相似度={r['max_sim']}")
