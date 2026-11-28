import json
import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image
from huggingface_hub import hf_hub_download

REPO = "shaharwal/defectlens-models"
MEAN, STD = 0.449, 0.226
NAMES = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = [(255, 0, 0), (0, 255, 0), (51, 102, 255), (255, 255, 0)]
FLIPS = [(), (3,), (2,), (2, 3)]

st.set_page_config(page_title="DefectLens", layout="wide")
st.title("DefectLens: Surface Defect Inspection")

@st.cache_resource
def load():
    cfg = json.load(open(hf_hub_download(REPO, "final_config.json")))
    sess = [ort.InferenceSession(hf_hub_download(REPO, n + ".onnx"),
                                 providers=["CPUExecutionProvider"]) for n in cfg["names"]]
    return cfg, sess

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def predict(sessions, gray):
    x = ((gray.astype(np.float32) / 255.0 - MEAN) / STD)[None, None]
    prob, pres, n = 0, 0, 0
    for s in sessions:
        for dims in FLIPS:
            xi = np.ascontiguousarray(np.flip(x, axis=dims) if dims else x)
            mask, present = s.run(None, {"image": xi})
            p = sigmoid(mask)
            if dims:
                p = np.flip(p, axis=dims)
            prob, pres, n = prob + p, pres + sigmoid(present), n + 1
    return (prob / n)[0], (pres / n)[0]

cfg, sessions = load()
file = st.file_uploader("Upload a steel surface image (grey, 128x800)", type=["png", "jpg", "jpeg"])

if file:
    gray = np.array(Image.open(file).convert("L").resize((800, 128)))
    with st.spinner("Inspecting..."):
        prob, pres = predict(sessions, gray)

    overlay = np.stack([gray] * 3, axis=-1).astype(np.float32)
    found = []
    for d in range(4):
        r = cfg["rules"][d]
        m = prob[d] > r["threshold"]
        ok = (m.sum() >= max(r["min_area"], 1) and pres[d] >= r["present_gate"]
              and prob[d].max() >= r["peak_gate"])
        if ok:
            found.append(NAMES[d])
            overlay[m] = 0.5 * overlay[m] + 0.5 * np.array(COLORS[d])

    c1, c2 = st.columns(2)
    c1.image(gray, caption="Input", use_container_width=True)
    c2.image(overlay.astype(np.uint8), caption="Predicted defects", use_container_width=True)
    st.success("Detected: " + ", ".join(found)) if found else st.info("No defect detected")
    st.caption("Colours: red = a, green = b, blue = c, yellow = d")
