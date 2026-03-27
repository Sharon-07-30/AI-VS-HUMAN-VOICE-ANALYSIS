import joblib
import librosa
import numpy as np

def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    return np.mean(mfcc.T, axis=0)

# Load model
model = joblib.load("model.pkl")

# Input audio
file_path = input("Enter audio file path: ")

features = extract_features(file_path)

prediction = model.predict([features])[0]
confidence = max(model.predict_proba([features])[0])

label = "Human Voice" if prediction == 0 else "Machine Voice"

# Decision logic
if confidence >= 0.85:
    decision = "High Confidence ✅"
elif confidence >= 0.65:
    decision = "Needs Review ❓"
else:
    decision = "Uncertain ⚠️"

print("\nResult:")
print("Prediction:", label)
print("Confidence:", round(confidence, 2))
print("Decision:", decision)