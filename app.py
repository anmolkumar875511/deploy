import json

import numpy as np
import onnxruntime as ort
import streamlit as st
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "shaharwal/defectlens-models"
MEAN, STD = 0.449, 0.226
NAMES = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = [(255, 0, 0), (0, 255, 0), (51, 102, 255), (255, 255, 0)]
FLIPS = [(), (3,), (2,), (2, 3)]  # normal, left-right, up-down, both

st.set_page_config(page_title="DefectLens", layout="wide")
st.title("DefectLens: Surface Defect Inspection")
st.caption("Pixel-level defect segmentation on steel surface images (U-Net ensemble, ONNX).")


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    config_path = hf_hub_download(REPO, "final_config.json")
    with open(config_path) as f:
        cfg = json.load(f)
    sessions = []
    for name in cfg["names"]:
        model_path = hf_hub_download(REPO, name + ".onnx")
        sessions.append(ort.InferenceSession(model_path, providers=["CPUExecutionProvider"]))
    return cfg, sessions


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def predict(sessions, gray):
    # gray: uint8 array of shape (128, 800). Returns probability maps (4,128,800) and present scores (4,).
    x = ((gray.astype(np.float32) / 255.0 - MEAN) / STD)[None, None]
    prob_sum, present_sum, views = 0, 0, 0
    for session in sessions:
        for dims in FLIPS:
            xi = np.flip(x, axis=dims) if dims else x
            xi = np.ascontiguousarray(xi, dtype=np.float32)
            mask_logits, present_logits = session.run(None, {"image": xi})
            p = sigmoid(mask_logits)
            if dims:
                p = np.flip(p, axis=dims)
            prob_sum = prob_sum + p
            present_sum = present_sum + sigmoid(present_logits)
            views += 1
    return (prob_sum / views)[0], (present_sum / views)[0]


cfg, sessions = load_models()

file = st.file_uploader("Upload a steel surface image (grey, 128x800)", type=["png", "jpg", "jpeg"])

if file is not None:
    gray = np.array(Image.open(file).convert("L").resize((800, 128)))

    with st.spinner("Inspecting..."):
        prob, present = predict(sessions, gray)

    overlay = np.stack([gray] * 3, axis=-1).astype(np.float32)
    found = []
    for d in range(4):
        rule = cfg["rules"][d]
        mask = prob[d] > rule["threshold"]
        big_enough = mask.sum() >= max(rule["min_area"], 1)
        present_enough = present[d] >= rule["present_gate"]
        peak_enough = prob[d].max() >= rule["peak_gate"]
        if big_enough and present_enough and peak_enough:
            found.append(NAMES[d])
            overlay[mask] = 0.5 * overlay[mask] + 0.5 * np.array(COLORS[d], dtype=np.float32)

    left, right = st.columns(2)
    left.image(gray, caption="Input", use_container_width=True)
    right.image(overlay.astype(np.uint8), caption="Predicted defects", use_container_width=True)

    if found:
        st.success("Detected: " + ", ".join(found))
    else:
        st.info("No defect detected")

    st.caption("Mask colours: red = defect_a, green = defect_b, blue = defect_c, yellow = defect_d")
