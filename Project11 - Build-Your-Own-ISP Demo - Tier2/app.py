from pathlib import Path

import cv2 as cv
import numpy as np
import streamlit as st
from isp import stages

st.set_page_config(page_title="Sensor lab", layout="wide")
st.caption("CSE381   /   PROJECT 11")
st.title("From mosaic to photograph")
st.write(
    "Move through the sensor pipeline or adjust a gain to see how it changes the rendered photo."
)
with st.sidebar:
    st.header("Sensor controls")
    sample = st.selectbox(
        "Simulated RGGB",
        sorted(Path("images").glob("*.png")),
        format_func=lambda p: p.stem.title(),
    )
    upload = st.file_uploader("Or load a single-channel RGGB PNG", type="png")
    black = st.slider("Black level (%)", 0.0, 25.0, 6.25, 0.25)
    red = st.slider("Red gain", 0.2, 3.0, 1.54, 0.01)
    blue = st.slider("Blue gain", 0.2, 3.0, 1.82, 0.01)
    gamma = st.slider("Gamma", 1.0, 3.0, 2.2, 0.1)
raw = cv.imdecode(
    np.frombuffer(upload.getvalue() if upload else sample.read_bytes(), np.uint8),
    cv.IMREAD_UNCHANGED,
)
try:
    images = stages(raw, black / 100, red, blue, gamma)
except ValueError as error:
    st.error(str(error))
    st.stop()
choice = st.select_slider("Pipeline stage", options=list(images), value="Gamma")
left, right = st.columns(2)
left.image(images["Sensor mosaic"], caption="Input mosaic", width="stretch")
right.image(images[choice], caption=choice, width="stretch")
final = cv.cvtColor(images["Gamma"], cv.COLOR_RGB2BGR)
st.download_button(
    "Download rendered PNG",
    cv.imencode(".png", final)[1].tobytes(),
    "render.png",
    "image/png",
)
