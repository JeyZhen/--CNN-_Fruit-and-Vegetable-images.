# -*- coding: utf-8 -*-
"""
果蔬识别系统 —— Streamlit 单页应用。

启动（在 fruit_project 目录下运行）：
    streamlit run app/app.py

功能：图片上传、双模型对比（自定义 CNN / ResNet18）、Top-3 概率、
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
st.caption("自定义 CNN / ResNet18 对比 · 低置信度拒识 · 相似图检索")

# ---------- 侧边栏：参数 ----------
with st.sidebar:
    st.header("拒识参数（双信号）")
    threshold = st.slider("置信度阈值", 0.50, 0.95, 0.70, 0.05)
    sim_threshold = st.slider("特征相似度阈值", 0.80, 1.00, 0.95, 0.01)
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
    """相似图检索候选库特征（CNN 特征空间），由 notebooks/build_candidates.py 预生成"""
    path = ROOT / "data" / "candidates" / "features_cnn.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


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
                result = predictor.predict(image, threshold=threshold, sim_threshold=sim_threshold)
                title = "自定义 CNN" if name == "cnn" else "ResNet18"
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

