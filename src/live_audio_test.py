import os
import numpy as np
import pandas as pd
import librosa
import joblib
import sounddevice as sd
import soundfile as sf

# ============================================================
# PATHS
# ============================================================

MODEL_PATH = r"C:\Neurishift-FYP\models\audio_model.joblib"
TEMP_AUDIO = r"C:\Neurishift-FYP\data\live_test_audio.wav"

# ============================================================
# SETTINGS
# ============================================================

DURATION = 5
SAMPLE_RATE = 16000

# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("LOADING AUDIO MODEL")
print("=" * 60)

if not os.path.exists(MODEL_PATH):
    print("ERROR: Audio model not found!")
    print(MODEL_PATH)
    raise SystemExit

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
feature_columns = bundle["feature_columns"]

print("Audio model loaded successfully.")
print("Expected features:", len(feature_columns))


# ============================================================
# RECORD AUDIO
# ============================================================

print("\n" + "=" * 60)
print("LIVE AUDIO RECORDING")
print("=" * 60)

print(f"\nYou will have {DURATION} seconds to speak.")
print("Speak naturally into your laptop microphone.")
print("\nPress ENTER when you are ready...")

input()

print("\nRecording started...")
print("Speak now!")

try:

    recording = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    sd.wait()

except Exception as e:

    print("\nERROR while recording:")
    print(e)
    raise SystemExit

print("Recording finished.")

# Save temporary WAV
sf.write(
    TEMP_AUDIO,
    recording,
    SAMPLE_RATE
)

print("Audio saved temporarily.")


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_audio_features(audio_path):

    y, sr = librosa.load(
        audio_path,
        sr=None,
        mono=True
    )

    features = {}

    # --------------------------------------------------------
    # MFCC 1-13
    # --------------------------------------------------------

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=13
    )

    for i in range(13):

        features[f"mfcc_{i+1}_mean"] = np.mean(mfcc[i])
        features[f"mfcc_{i+1}_std"] = np.std(mfcc[i])

    # --------------------------------------------------------
    # Zero Crossing Rate
    # --------------------------------------------------------

    zcr = librosa.feature.zero_crossing_rate(y)

    features["zcr_mean"] = np.mean(zcr)
    features["zcr_std"] = np.std(zcr)

    # --------------------------------------------------------
    # Spectral Centroid
    # --------------------------------------------------------

    spectral_centroid = librosa.feature.spectral_centroid(
        y=y,
        sr=sr
    )

    features["spectral_centroid_mean"] = np.mean(spectral_centroid)
    features["spectral_centroid_std"] = np.std(spectral_centroid)

    # --------------------------------------------------------
    # Spectral Bandwidth
    # --------------------------------------------------------

    spectral_bandwidth = librosa.feature.spectral_bandwidth(
        y=y,
        sr=sr
    )

    features["spectral_bandwidth_mean"] = np.mean(spectral_bandwidth)
    features["spectral_bandwidth_std"] = np.std(spectral_bandwidth)

    # --------------------------------------------------------
    # Spectral Rolloff
    # --------------------------------------------------------

    spectral_rolloff = librosa.feature.spectral_rolloff(
        y=y,
        sr=sr
    )

    features["spectral_rolloff_mean"] = np.mean(spectral_rolloff)
    features["spectral_rolloff_std"] = np.std(spectral_rolloff)

    # --------------------------------------------------------
    # Chroma 1-12
    # --------------------------------------------------------

    chroma = librosa.feature.chroma_stft(
        y=y,
        sr=sr
    )

    for i in range(12):

        features[f"chroma_{i+1}_mean"] = np.mean(chroma[i])
        features[f"chroma_{i+1}_std"] = np.std(chroma[i])

    # --------------------------------------------------------
    # RMS Energy
    # --------------------------------------------------------

    rms = librosa.feature.rms(y=y)

    features["rms_mean"] = np.mean(rms)
    features["rms_std"] = np.std(rms)

    return pd.DataFrame([features])


# ============================================================
# EXTRACT FEATURES
# ============================================================

print("\nExtracting audio features...")

try:

    X_new = extract_audio_features(TEMP_AUDIO)

except Exception as e:

    print("\nERROR during feature extraction:")
    print(e)
    raise SystemExit

print("Features extracted:", X_new.shape)


# ============================================================
# MATCH TRAINING FEATURES
# ============================================================

missing_features = [
    col for col in feature_columns
    if col not in X_new.columns
]

if missing_features:

    print("\nERROR: Missing features:")
    print(missing_features)
    raise SystemExit

# Keep exactly the same feature order
X_new = X_new[feature_columns]

print("Features matched with trained model.")
print("Final feature shape:", X_new.shape)


# ============================================================
# PREDICTION
# ============================================================

print("\n" + "=" * 60)
print("LIVE AUDIO MODEL PREDICTION")
print("=" * 60)

prediction = model.predict(X_new)[0]

probabilities = model.predict_proba(X_new)[0]

class_1_index = list(model.classes_).index(1)

P_audio = probabilities[class_1_index]


# ============================================================
# DISPLAY RESULT
# ============================================================

print("\nModel probabilities:")

for class_value, probability in zip(
    model.classes_,
    probabilities
):

    print(
        f"Class {class_value}: "
        f"{probability:.4f}"
    )

print("\n" + "-" * 60)

print(f"P_audio = {P_audio:.4f}")
print(f"P_audio = {P_audio * 100:.2f}%")

print("-" * 60)

if prediction == 1:

    print("Model prediction: Depression class")

else:

    print("Model prediction: Non-depression class")

print("\nNote: P_audio is the model's output probability,")
print("not a clinical diagnosis.")

print("\nLive audio testing completed successfully.")