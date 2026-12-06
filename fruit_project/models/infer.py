# -*- coding: utf-8 -*-
"""
统一推理接口：加载训练好的模型，对单张图片做预测。

对外接口（app、评测脚本、拒识实验都用这个）：
    predictor = Predictor("cnn")            # 或 "resnet18"
    result = predictor.predict(pil_image, threshold=0.7, sim_threshold=0.95)
    # result = {
    #   "accepted": True/False,      # 是否通过双信号拒识（False 即拒识）
    #   "reject_reason": str,        # 拒识原因："low_confidence" / "low_similarity" / ""
    #   "label": "apple",            # 预测类别（拒识时仍给出，由上层决定不显示）
    #   "confidence": 0.93,          # 最大 softmax 概率
    #   "max_sim": 0.97,             # 与候选库最大余弦相似度（无候选库时为 None）
    #   "top3": [("apple", 0.93), ("peach", 0.04), ("lemon", 0.01)],
    #   "feature": np.ndarray(256 或 512,),  # 倒数第二层特征，相似图检索用
    # }

双信号拒识（实验发现 softmax 置信度存在过度自信，噪声图置信度也为 1.0）：
- 置信度 < threshold → 拒识（low_confidence）
- 特征相似度 < sim_threshold → 拒识（low_similarity）
"""
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from models.model import (CustomCNN, build_resnet18, resnet18_extract_features,
                          IMG_SIZE, NUM_CLASSES)

ROOT = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WEIGHTS = {"cnn": "custom_cnn_best.pth", "resnet18": "resnet18_best.pth"}


class Predictor:
    def __init__(self, model_name: str, weights_path: str | None = None,
                 candidates_path: str | None = None):
        assert model_name in WEIGHTS, f"model_name 只能是 {list(WEIGHTS)}"
        self.model_name = model_name
        self.classes = json.loads((ROOT / "models" / "class_names.json").read_text(encoding="utf-8"))
        assert len(self.classes) == NUM_CLASSES

        if model_name == "cnn":
            self.model = CustomCNN()
        else:
            self.model = build_resnet18(pretrained=False)
        path = Path(weights_path) if weights_path else ROOT / "models" / WEIGHTS[model_name]
        self.model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        self.model.to(DEVICE).eval()

        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        # 候选库特征（相似图检索 + 特征相似度拒识），优先用本模型特征空间的库
        if candidates_path:
            cand = Path(candidates_path)
        else:
            cand = ROOT / "data" / "candidates" / f"features_{model_name}.pkl"
            if not cand.exists():
                cand = ROOT / "data" / "candidates" / "features.pkl"  # 兼容旧文件
        self.candidates = None
        self._cand_feats = None
        if cand.exists():
            with open(cand, "rb") as f:
                self.candidates = pickle.load(f)
            feats = np.stack([c[1] for c in self.candidates])
            self._cand_feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)

    def max_similarity(self, feature: np.ndarray) -> float | None:
        """特征向量与候选库的最大余弦相似度（特征维度不匹配时返回 None）"""
        if self._cand_feats is None or feature.shape[0] != self._cand_feats.shape[1]:
            return None
        f = feature / (np.linalg.norm(feature) + 1e-8)
        return float((self._cand_feats @ f).max())

    @torch.no_grad()
    def predict(self, pil_image, threshold: float = 0.7, sim_threshold: float = 0.95) -> dict:
        x = self.transform(pil_image.convert("RGB")).unsqueeze(0).to(DEVICE)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)[0]
        conf, idx = probs.max(0)
        top3 = probs.topk(3)
        top3_list = [(self.classes[i], round(p, 4))
                     for p, i in zip(top3.values.tolist(), top3.indices.tolist())]

        if self.model_name == "cnn":
            feature = self.model.extract_features(x)
        else:
            feature = resnet18_extract_features(self.model, x)
        feature = feature[0].cpu().numpy()

        max_sim = self.max_similarity(feature)
        reject_reason = ""
        if conf.item() < threshold:
            reject_reason = "low_confidence"
        elif max_sim is not None and max_sim < sim_threshold:
            reject_reason = "low_similarity"

        return {
            "accepted": reject_reason == "",
            "reject_reason": reject_reason,
            "label": self.classes[idx.item()],
            "confidence": round(conf.item(), 4),
            "max_sim": round(max_sim, 4) if max_sim is not None else None,
            "top3": top3_list,
            "feature": feature,
        }


def cosine_topk(feature: np.ndarray, candidates: list, k: int = 3):
    """相似图检索：feature 与候选库特征做余弦相似度，返回 Top-k。

    candidates: [(图片路径, 特征向量), ...]，由 build_candidates.py 预生成。
    """
    feats = np.stack([c[1] for c in candidates])
    a = feature / (np.linalg.norm(feature) + 1e-8)
    b = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
    sims = b @ a
    topk = sims.argsort()[::-1][:k]
    return [(candidates[i][0], round(float(sims[i]), 4)) for i in topk]
