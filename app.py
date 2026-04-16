import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
import base64

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Heart Disease Prediction", layout="centered")

# ---------------- LOAD MODEL ----------------
model = load_model("model.h5")

categories = [
    "Abnormal Heartbeat",
    "Myocardial Infarction (MI)",
    "Normal",
    "History of MI"
]

# ---------------- LOAD BACKGROUND IMAGE ----------------
def get_base64_image(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode()

bg_image = get_base64_image("background.jpg")   # ✅ your image name

# ---------------- CSS ----------------
st.markdown(f"""
<style>

/* Background */
[data-testid="stAppViewContainer"] {{
    background: url("data:image/jpeg;base64,{bg_image}") no-repeat center;
    background-size: cover;
}}

/* Light overlay */
[data-testid="stAppViewContainer"]::before {{
    content: "";
    position: fixed;
    width: 100%;
    height: 100%;
    background: rgba(255,255,255,0.85);
    z-index: -1;
}}

/* Title */
.big-title {{
    text-align: center;
    font-size: 48px;
    font-weight: 800;
    color: #111827;
    margin-bottom: 10px;
}}

/* Subtitle */
.subtitle {{
    text-align: center;
    font-size: 18px;
    color: #374151;
    margin-bottom: 30px;
}}

/* Card */
.card {{
    background: rgba(255,255,255,0.92);
    padding: 25px;
    border-radius: 16px;
    border: 1px solid rgba(0,0,0,0.05);
}}

/* Force black text everywhere */
label, .stMarkdown, .stText, .stFileUploader, .stTextInput {{
    color: #111827 !important;
}}

/* Button */
.stButton>button {{
    width: 100%;
    height: 45px;
    font-size: 18px;
    font-weight: 600;
    border-radius: 10px;
    background: #2563eb;
    color: white;
    border: none;
}}

.stButton>button:hover {{
    background: #1d4ed8;
}}

/* Result */
.result-box {{
    background: #10b981;
    padding: 18px;
    border-radius: 12px;
    text-align: center;
    color: white;
    font-size: 20px;
    font-weight: bold;
    margin-top: 20px;
}}

/* Confidence */
.confidence {{
    text-align: center;
    color: #111827;
    margin-top: 8px;
}}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown('<div class="big-title">🩺 Heart Disease Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload ECG image to detect heart condition using AI</div>', unsafe_allow_html=True)

# ---------------- CARD ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload ECG Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    try:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)

        st.image(img, caption="Uploaded ECG", use_column_width=True)

        if st.button("🚀 Predict"):
            with st.spinner("Analyzing ECG..."):

                img_resized = cv2.resize(img, (224, 224)) / 255.0
                img_resized = np.reshape(img_resized, (1, 224, 224, 3))

                prediction = model.predict(img_resized)
                result = categories[np.argmax(prediction)]
                confidence = np.max(prediction) * 100

                st.markdown(
                    f'<div class="result-box">{result}</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<div class="confidence">Confidence: {confidence:.2f}%</div>',
                    unsafe_allow_html=True
                )

    except:
        st.error("Invalid image. Please upload a valid ECG image.")

st.markdown('</div>', unsafe_allow_html=True)