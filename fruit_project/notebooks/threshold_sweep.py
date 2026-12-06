# 阈值标定实验：扫描置信度阈值和特征相似度阈值，找最佳拒识工作点
#
# 方法：
#   - 验证集（应当放行）：计算不同阈值下"接受且正确"的比例
#   - 随机噪声图（应当拒识）：计算不同阈值下"正确拒识"的比例
#   - 输出两组曲线 + 推荐阈值（验证集准确率与噪声拒识率之和最大处）
#
# 运行（在 fruit_project/ 目录下）：
#   python notebooks\threshold_sweep.py --model cnn
#   python notebooks\threshold_sweep.py --model resnet18
import argparse
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.infer import Predictor


def collect_val_stats(pred: Predictor, val_dir: Path, max_per_class: int = 20):
    """验证集每类抽样，返回 (confs, sims, corrects)"""
    confs, sims, corrects = [], [], []
    for cls_dir in sorted(val_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        imgs = sorted(cls_dir.glob("*.jpg"))[:max_per_class]
        for p in imgs:
            r = pred.predict(Image.open(p), threshold=0.0, sim_threshold=0.0)  # 不拒识，拿原始信号
            confs.append(r["confidence"])
            sims.append(r["max_sim"] if r["max_sim"] is not None else 1.0)
            corrects.append(r["label"] == cls_dir.name)
    return np.array(confs), np.array(sims), np.array(corrects)


def collect_ood_stats(pred: Predictor, n: int = 100):
    """随机噪声图作为 OOD 样本，返回 (confs, sims)"""
    confs, sims = [], []
    rng = np.random.default_rng(42)
    for _ in range(n):
        noise = Image.fromarray(rng.integers(0, 256, (96, 96, 3), dtype=np.uint8))
        r = pred.predict(noise, threshold=0.0, sim_threshold=0.0)
        confs.append(r["confidence"])
        sims.append(r["max_sim"] if r["max_sim"] is not None else 1.0)
    return np.array(confs), np.array(sims)


def sweep(val_confs, val_sims, val_correct, ood_confs, ood_sims):
    """扫描阈值组合，返回最佳 (conf_t, sim_t, 综合分, 各组合记录)"""
    records = []
    for ct in np.arange(0.3, 0.91, 0.05):
        for st in np.arange(0.6, 0.96, 0.05):
            val_accept = (val_confs >= ct) & (val_sims >= st)
            val_acc = (val_correct & val_accept).sum() / len(val_correct)  # 接受且正确率
            ood_reject = 1 - ((ood_confs >= ct) & (ood_sims >= st)).mean()  # 噪声拒识率
            records.append((round(ct, 2), round(st, 2), round(val_acc, 4), round(ood_reject, 4),
                            round(val_acc + ood_reject, 4)))
    records.sort(key=lambda x: -x[4])
    return records


def plot_curves(val_confs, val_sims, val_correct, ood_confs, ood_sims, model: str, out: Path):
    """分别画置信度、相似度单阈值曲线（另一个信号不启用）"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (name, val_sig, ood_sig) in zip(axes, [
        ("confidence", val_confs, ood_confs),
        ("similarity", val_sims, ood_sims),
    ]):
        ts = np.arange(0.3, 0.99, 0.02)
        val_acc = [((val_sig >= t) & val_correct).sum() / len(val_correct) for t in ts]
        ood_rej = [1 - (ood_sig >= t).mean() for t in ts]
        ax.plot(ts, val_acc, label="val accept&correct")
        ax.plot(ts, ood_rej, label="OOD reject rate")
        ax.set_xlabel(f"{name} threshold")
        ax.set_ylabel("rate")
        ax.set_title(f"{model} - {name}")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"曲线图已保存: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "resnet18"], required=True)
    args = ap.parse_args()

    weights = ROOT / "models" / f"{'custom_cnn' if args.model == 'cnn' else 'resnet18'}_best.pth"
    cand = ROOT / "data" / "candidates" / f"features_{args.model}.pkl"
    pred = Predictor(args.model, weights, cand)

    print("收集验证集信号...")
    vc, vs, vok = collect_val_stats(pred, ROOT / "data" / "val")
    print("收集噪声图信号...")
    oc, os_ = collect_ood_stats(pred)

    print("扫描阈值组合...")
    records = sweep(vc, vs, vok, oc, os_)
    best = records[0]
    print(f"\n推荐阈值: 置信度={best[0]} 相似度={best[1]}")
    print(f"  该阈值下: 验证集接受且正确率={best[2]}  噪声拒识率={best[3]}")
    print("\n综合分 Top5 组合 (conf_t, sim_t, val_acc, ood_reject, score):")
    for r in records[:5]:
        print(" ", r)

    plot_curves(vc, vs, vok, oc, os_, args.model, ROOT / "outputs" / f"threshold_curve_{args.model}.png")


if __name__ == "__main__":
    main()
