# -*- coding: utf-8 -*-
"""
果蔬识别系统 —— Streamlit 单页应用。

启动（在 fruit_project 目录下运行）：
    streamlit run app/app.py

功能：图片上传、双模型对比（CNN / ResNet18）、Top-3 概率、
     低置信度拒识（阈值滑块）、相似图检索（可开关）、类别列表展示。
"""
import pickle
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="果蔬识别系统", page_icon="🍎", layout="wide")
st.title("基于 CNN 的果蔬识别系统")
st.caption("CNN / ResNet18 对比 · 低置信度拒识 · 相似图检索")

# ---------- 侧边栏：参数 ----------
# 各模型标定阈值（由 notebooks/threshold_sweep.py 实验得出，特征空间尺度不同需分开标定）
CALIBRATED = {
    "cnn": {"conf": 0.50, "sim": 0.80},
    "resnet18": {"conf": 0.70, "sim": 0.95},
}
with st.sidebar:
    st.header("拒识参数（双信号）")
    use_calibrated = st.checkbox("使用标定阈值（每模型独立，推荐）", value=True)
    threshold = st.slider("置信度阈值（统一）", 0.50, 0.95, 0.70, 0.05, disabled=use_calibrated)
    sim_threshold = st.slider("特征相似度阈值（统一）", 0.60, 1.00, 0.95, 0.01, disabled=use_calibrated)
    show_retrieval = st.toggle("显示相似图检索", value=True)
    st.divider()
    st.header("支持的类别")
    class_map_path = ROOT / "docs" / "class_map.csv"
    zh_names = {}
    if class_map_path.exists():
        import csv
        with open(class_map_path, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        zh_names = {r["folder"]: r["chinese"] for r in rows}
        st.write("、".join(r["chinese"] for r in rows))
    else:
        st.info("类别清单待数据准备完成后生成")


# ---------- 加载模型（缓存，避免每次交互重载）----------
@st.cache_resource
def load_models():
    from models.infer import Predictor
    models_dict = {}
    for name in ("cnn", "resnet18"):
        weight = ROOT / "models" / ("custom_cnn_best.pth" if name == "cnn" else "resnet18_best.pth")
        if weight.exists():
            models_dict[name] = Predictor(name)
    return models_dict


@st.cache_resource
def load_candidates():
    """相似图检索候选库特征（CNN 特征空间），由 notebooks/build_candidates.py 预生成。

    特征文件中的图片路径可能是其他机器上的绝对路径（如 D:\\...\\data\\candidates\\...），
    本机不存在时按 data/candidates/ 之后的部分重新定位到当前项目。
    """
    path = ROOT / "data" / "candidates" / "features_cnn.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        raw = pickle.load(f)

    cand_dir = (ROOT / "data" / "candidates").resolve()
    fixed = []
    for item in raw:
        img_path, feat = item[0], item[1]
        p = Path(str(img_path))
        if not p.exists():
            parts = p.parts
            rel = Path(*parts[parts.index("candidates") + 1:]) if "candidates" in parts else Path(p.name)
            p = cand_dir / rel
        fixed.append((p, feat))
    return fixed


predictors = load_models()
candidates = load_candidates() if show_retrieval else None

if not predictors:
    st.warning("还没有训练好的模型权重。请先运行 `python notebooks/train.py --model cnn` 训练模型。")

# ---------- 主界面：上传与识别 ----------
uploaded = st.file_uploader("上传一张果蔬图片", type=["jpg", "jpeg", "png"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    col_img, col_result = st.columns([1, 2])
    with col_img:
        st.image(image, caption="上传的图片", width='stretch')

    with col_result:
        if predictors:
            cols = st.columns(len(predictors))
            for col, (name, predictor) in zip(cols, predictors.items()):
                if use_calibrated:
                    ct, st_ = CALIBRATED[name]["conf"], CALIBRATED[name]["sim"]
                else:
                    ct, st_ = threshold, sim_threshold
                result = predictor.predict(image, threshold=ct, sim_threshold=st_)
                title = "CNN" if name == "cnn" else "ResNet18"
                with col:
                    st.subheader(title)
                    if result["accepted"]:
                        st.success(f"识别结果：{zh_names.get(result['label'], result['label'])}（置信度 {result['confidence']:.2%}）")
                    else:
                        reason = "置信度过低" if result["reject_reason"] == "low_confidence" else "与已知类别差异过大"
                        st.warning(f"无法确定（{reason}），请重新拍摄或上传更清晰图片")
                    st.caption(f"置信度 {result['confidence']:.2%} · 特征相似度 "
                               + (f"{result['max_sim']:.3f}" if result["max_sim"] is not None else "N/A"))
                    st.write("Top-3 概率：")
                    for label, prob in result["top3"]:
                        st.progress(prob, text=f"{zh_names.get(label, label)}  {prob:.2%}")

            if show_retrieval and candidates:
                from models.infer import cosine_topk
                main_result = predictors["cnn"].predict(image, threshold=threshold, sim_threshold=sim_threshold)
                similar = cosine_topk(main_result["feature"], candidates, k=3)
                st.subheader("相似图检索 Top-3")
                sim_cols = st.columns(3)
                for col, (path, score) in zip(sim_cols, similar):
                    with col:
                        st.image(str(path), caption=f"相似度 {score:.3f}", width='stretch')
        else:
            st.info("模型权重就绪后，这里会显示识别结果。")

