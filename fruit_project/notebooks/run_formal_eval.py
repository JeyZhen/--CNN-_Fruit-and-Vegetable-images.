#!/usr/bin/env python
"""成员B：正式评测一键脚本（数据 / 权重到位后直接运行）。

与 eval_compare.py 的区别：
- 启动前做前置检查：测试集、类别数、各模型权重、训练日志，缺失直接报错退出，
  避免"权重缺失时悄悄用随机初始化跑出无效结果"；
- 自动发现 outputs/eval/train_log.json（存在则填入训练耗时）；
- 评测结束后校验 8 个产物是否齐全，并打印核心指标。

用法
----
    # 1) 先检查数据与权重是否就绪（不实际评测）
    python notebooks/run_formal_eval.py --dry-run

    # 2) 正式评测（默认 data/test、models/*.pth、outputs/eval）
    python notebooks/run_formal_eval.py

    # 3) 自定义路径
    python notebooks/run_formal_eval.py \
        --data-dir data/test --num-classes 15 \
        --cnn-weights models/custom_cnn_best.pth \
        --resnet-weights models/resnet18_best.pth \
        --output-dir outputs/eval
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_SCRIPT = PROJECT_ROOT / "notebooks" / "eval_compare.py"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

ARTIFACTS = [
    "comparison.md",
    "comparison.csv",
    "confusion_matrix_cnn.png",
    "confusion_matrix_resnet.png",
    "disagreement_samples.png",
    "metrics_cnn.json",
    "metrics_resnet.json",
    "eval_summary.json",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CNN vs ResNet18 正式评测（前置检查 + 一键运行）")
    p.add_argument("--data-dir", type=str, default="data/test", help="测试集目录（ImageFolder 结构）")
    p.add_argument("--num-classes", type=int, default=15, help="期望类别数")
    p.add_argument("--cnn-weights", type=str, default="models/custom_cnn_best.pth")
    p.add_argument("--resnet-weights", type=str, default="models/resnet18_best.pth")
    p.add_argument("--output-dir", type=str, default="outputs/eval")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--train-log", type=str, default=None,
                   help="训练日志 JSON；缺省时自动使用 <output-dir>/train_log.json（若存在）")
    p.add_argument("--dry-run", action="store_true", help="只做前置检查，不运行评测")
    return p.parse_args()


def count_images(class_dir: Path) -> int:
    return sum(1 for f in class_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)


def preflight(args: argparse.Namespace) -> dict | None:
    """返回检查通过后的配置；有错误则打印并返回 None。"""
    errors: list[str] = []
    warnings: list[str] = []

    # ---- 测试集 ----
    data_dir = (PROJECT_ROOT / args.data_dir).resolve()
    class_dirs: list[Path] = []
    if not data_dir.exists():
        errors.append(f"测试集目录不存在: {data_dir}")
    else:
        class_dirs = sorted(d for d in data_dir.iterdir() if d.is_dir() and not d.name.startswith("."))
        if not class_dirs:
            errors.append(f"测试集目录下没有类别子目录: {data_dir}（应为 {args.data_dir}/<类别>/xxx.jpg）")

    class_counts = {d.name: count_images(d) for d in class_dirs}
    if class_dirs and len(class_dirs) != args.num_classes:
        errors.append(
            f"类别数不一致: 目录中有 {len(class_dirs)} 类，脚本期望 {args.num_classes} 类。"
            f"实际类别: {[d.name for d in class_dirs]}"
        )
    empty = [name for name, n in class_counts.items() if n == 0]
    if empty:
        errors.append(f"以下类别没有任何图片: {empty}")

    # ---- 权重 ----
    cnn_wp = (PROJECT_ROOT / args.cnn_weights).resolve()
    res_wp = (PROJECT_ROOT / args.resnet_weights).resolve()
    for tag, wp in [("CNN", cnn_wp), ("ResNet18", res_wp)]:
        if not wp.exists():
            errors.append(f"{tag} 权重不存在: {wp}")
        elif wp.stat().st_size == 0:
            errors.append(f"{tag} 权重为空文件: {wp}")

    # ---- 训练日志（可选，不阻塞） ----
    train_log = None
    if args.train_log:
        tl = (PROJECT_ROOT / args.train_log).resolve()
        if tl.exists():
            train_log = tl
        else:
            errors.append(f"指定的训练日志不存在: {tl}")
    else:
        auto_tl = (PROJECT_ROOT / args.output_dir / "train_log.json").resolve()
        if auto_tl.exists():
            train_log = auto_tl

    # ---- 产物目录 ----
    out_dir = (PROJECT_ROOT / args.output_dir).resolve()
    if (out_dir / "eval_summary.json").exists():
        warnings.append(f"产物目录已有上次评测结果，将被覆盖: {out_dir}")

    # ---- 输出检查结果 ----
    print("=" * 60)
    print("前置检查")
    print("=" * 60)
    if class_counts:
        print(f"测试集: {data_dir}")
        print(f"  类别数: {len(class_counts)} / 期望 {args.num_classes}")
        for name, n in class_counts.items():
            print(f"  - {name}: {n} 张")
        print(f"  合计: {sum(class_counts.values())} 张")
    print(f"CNN 权重:      {cnn_wp}  {'OK' if cnn_wp.exists() else '缺失'}")
    print(f"ResNet18 权重: {res_wp}  {'OK' if res_wp.exists() else '缺失'}")
    print(f"训练日志:      {train_log if train_log else '未提供（训练耗时将显示 N/A）'}")
    print(f"输出目录:      {out_dir}")
    for w in warnings:
        print(f"[警告] {w}")
    if errors:
        print("\n[错误] 正式评测未启动，请先修复：")
        for e in errors:
            print(f"  - {e}")
        return None

    return {
        "data_dir": args.data_dir,
        "num_classes": args.num_classes,
        "cnn_weights": args.cnn_weights,
        "resnet_weights": args.resnet_weights,
        "output_dir": args.output_dir,
        "batch_size": args.batch_size,
        "device": args.device,
        "train_log": train_log,
    }


def run_eval(cfg: dict) -> int:
    cmd = [
        sys.executable,
        str(EVAL_SCRIPT),
        "--data-dir", cfg["data_dir"],
        "--num-classes", str(cfg["num_classes"]),
        "--cnn-weights", cfg["cnn_weights"],
        "--resnet-weights", cfg["resnet_weights"],
        "--output-dir", cfg["output_dir"],
        "--batch-size", str(cfg["batch_size"]),
        "--device", cfg["device"],
    ]
    if cfg["train_log"]:
        cmd += ["--train-log", str(cfg["train_log"])]

    print("\n" + "=" * 60)
    print("开始正式评测")
    print("=" * 60)
    print(" ".join(cmd))
    print()
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT)
    return proc.returncode


def report(cfg: dict) -> int:
    out_dir = (PROJECT_ROOT / cfg["output_dir"]).resolve()
    missing = [name for name in ARTIFACTS if not (out_dir / name).exists()]
    if missing:
        print(f"\n[错误] 评测结束但产物缺失: {missing}")
        return 1

    summary = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    cnn, res = summary["cnn"], summary["resnet18"]
    print("\n" + "=" * 60)
    print("评测结果摘要")
    print("=" * 60)
    print(f"测试集: {summary['n_test']} 张 / {summary['num_classes']} 类 / 设备 {summary['device']}")
    print(f"CNN      : 参数量 {cnn['params']:,}  Acc {cnn['accuracy']:.4f}  "
          f"Macro-F1 {cnn['f1_macro']:.4f}  单张 {cnn['avg_ms_per_sample']:.2f} ms")
    print(f"ResNet18 : 参数量 {res['params']:,}  Acc {res['accuracy']:.4f}  "
          f"Macro-F1 {res['f1_macro']:.4f}  单张 {res['avg_ms_per_sample']:.2f} ms")
    print(f"分歧样本: {summary['n_disagreement']}")
    print(f"\n产物已全部生成于: {out_dir}")
    for name in ARTIFACTS:
        print(f"  - {name}")
    return 0


def main() -> int:
    args = parse_args()
    cfg = preflight(args)
    if cfg is None:
        return 2
    if args.dry_run:
        print("\n[dry-run] 前置检查通过，未运行评测。去掉 --dry-run 即可正式运行。")
        return 0
    code = run_eval(cfg)
    if code != 0:
        print(f"\n[错误] 评测脚本退出码 {code}，请查看上方日志。")
        return code
    return report(cfg)


if __name__ == "__main__":
    sys.exit(main())
