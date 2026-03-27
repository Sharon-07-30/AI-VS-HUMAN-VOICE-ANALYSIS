import streamlit as st
import joblib
import librosa
import numpy as np
import tempfile
from pydub import AudioSegment
import os

# Page config
st.set_page_config(page_title="Voice Guard", layout="centered")

# Custom styling
st.markdown("""
    <style>
    .main {
        background-color: #0f172a;
    }
    .title {
        text-align: center;
        color: #22c55e;
        font-size: 42px;
        font-weight: bold;
    }
    .subtitle {
        text-align: center;
        color: #94a3b8;
        margin-bottom: 30px;
        font-size: 18px;
    }
    </style>
""", unsafe_allow_html=True)

# Load model
model = joblib.load("model.pkl")

# Feature extraction
def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    return np.mean(mfcc.T, axis=0)

# Title
st.markdown('<div class="title">Voice Guard</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Detect Human vs Machine Voice</div>', unsafe_allow_html=True)

# Upload file (MULTI-FORMAT)
uploaded_file = st.file_uploader("📂 Upload your audio file", type=["wav", "mp3", "m4a", "aac"])

if uploaded_file is not None:
    st.audio(uploaded_file)

    if st.button("🔍 Predict"):
        with st.spinner("Analyzing audio... ⏳"):

            # Save uploaded file
            file_ext = uploaded_file.name.split('.')[-1]
            temp_input = f"temp_input.{file_ext}"

            with open(temp_input, "wb") as f:
                f.write(uploaded_file.read())

            # Convert to WAV
            audio = AudioSegment.from_file(temp_input)
            temp_wav = "converted.wav"
            audio.export(temp_wav, format="wav")

            # Extract features
            features = extract_features(temp_wav)

            # Prediction
            prediction = model.predict([features])[0]
            confidence = max(model.predict_proba([features])[0])

            label = "🎤 Human Voice" if prediction == 0 else "🤖 Machine Voice"

            # Decision logic
            if confidence >= 0.85:
                decision = "✅ High Confidence"
                color = "#22c55e"
            elif confidence >= 0.65:
                decision = "❓ Needs Review"
                color = "#f59e0b"
            else:
                decision = "⚠️ Uncertain"
                color = "#ef4444"

            # Output
            st.subheader("Result")
            st.success(f"Prediction: {label}")
            st.info(f"Confidence Score: {round(confidence, 2)}")

            st.markdown(f"""
                <div style='text-align:center; padding:15px; border-radius:10px; background-color:{color}; color:white; font-size:20px;'>
                    {decision}
                </div>
            """, unsafe_allow_html=True)

            # Cleanup temp files
            os.remove(temp_input)
            os.remove(temp_wav)