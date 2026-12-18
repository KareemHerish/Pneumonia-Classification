from pathlib import Path
 
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

MODEL_PATH = Path(__file__).parent / "cnn_model.keras"
IMG_SIZE = 128

st.set_page_config(page_title="Pneumonia Check", page_icon="🩻", layout="centered")

st.markdown("""
<style>
#MainMenu, footer, header {visibility: hidden;}
.block-container {max-width: 640px; padding-top: 4rem;}
h1 {font-family: Georgia, serif; font-weight: 400 !important; text-align: center;}
[data-testid="stFileUploader"] section {border: 1px solid #e3e0d5; border-radius: 16px; background: #fff;}
.result {background: #fff; border: 1px solid #e3e0d5; border-radius: 16px; padding: 1.25rem; text-align: center;}
.result b {font: 400 1.8rem Georgia, serif; display: block;}
.note {color: #87867f; font-size: .8rem; text-align: center; margin-top: 2rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def preprocess(data):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None
    x = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return img, x.astype("float32")[None, ..., None]


st.title("Pneumonia Check")

if not MODEL_PATH.exists():
    st.error("Add cnn_model.keras next to main.py")
    st.stop()

file = st.file_uploader("Chest X-ray", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

if file:
    img, x = preprocess(file.getvalue())
    if img is None:
        st.error("Invalid image")
        st.stop()

    prob = float(load_model().predict(x, verbose=0)[0, 0])
    label, score, color = (
        ("Pneumonia", prob, "#c4553a") if prob >= 0.5 else ("Normal", 1 - prob, "#4d7c4f")
    )

    st.image(img, use_container_width=True)
    st.markdown(
        f'<div class="result"><b style="color:{color}">{label}</b>{score:.1%}</div>',
        unsafe_allow_html=True,
    )

st.markdown('<div class="note">Educational use only, not a medical diagnosis.</div>', unsafe_allow_html=True)
