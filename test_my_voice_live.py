import os
import time
import joblib
import numpy as np
import pandas as pd
import sounddevice as sd
from scipy.io.wavfile import write
import librosa
import warnings

warnings.filterwarnings("ignore")

# =====================================================================
# 1. PATH CONFIGURATION & MODEL ARTIFACT
# =====================================================================
MODEL_PATH = r"C:\Users\alishba masroor\Desktop\NeuroShift\models\audio_model.joblib"
TEMP_WAV = r"C:\Users\alishba masroor\Desktop\NeuroShift\temp_live_mic.wav"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model artifact missing at: {MODEL_PATH}")

print("=" * 70)
print("🎙️ [NeuroShift Tier 1] Calibrated Live Audio Diagnostic Engine")
print("=" * 70)
pipeline = joblib.load(MODEL_PATH)
print("✅ Audio pipeline loaded successfully!\n")

# Model ke exact feature names nikalen
if hasattr(pipeline, "feature_names_in_"):
    EXPECTED_FEATURES = list(pipeline.feature_names_in_)
elif hasattr(pipeline.named_steps["classifier"], "feature_names_in_"):
    EXPECTED_FEATURES = list(pipeline.named_steps["classifier"].feature_names_in_)
else:
    EXPECTED_FEATURES = None

# =====================================================================
# 2. FEATURE EXTRACTION WITH EXACT DICTIONARY MAPPING
# =====================================================================
def extract_live_audio_features(wav_path, sr=16000):
    try:
        y, sample_rate = librosa.load(wav_path, sr=sr, mono=True)
        if len(y) == 0:
            return None, 0.0, 0.0

        # Audio Normalization (Standardize loudness to prevent mic distance bias)
        if np.max(np.abs(y)) > 0:
            y = y / np.max(np.abs(y))

        feat_dict = {}

        # 1. MFCCs (1 to 13) Mean & Std
        mfcc = librosa.feature.mfcc(y=y, sr=sample_rate, n_mfcc=13)
        for i in range(13):
            feat_dict[f"mfcc_{i+1}_mean"] = float(np.mean(mfcc[i]))
            feat_dict[f"mfcc_{i+1}_std"] = float(np.std(mfcc[i]))

        # 2. Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y)
        feat_dict["zcr_mean"] = float(np.mean(zcr))
        feat_dict["zcr_std"] = float(np.std(zcr))

        # 3. Spectral Features
        sc = librosa.feature.spectral_centroid(y=y, sr=sample_rate)
        feat_dict["spectral_centroid_mean"] = float(np.mean(sc))
        feat_dict["spectral_centroid_std"] = float(np.std(sc))

        sb = librosa.feature.spectral_bandwidth(y=y, sr=sample_rate)
        feat_dict["spectral_bandwidth_mean"] = float(np.mean(sb))
        feat_dict["spectral_bandwidth_std"] = float(np.std(sb))

        ro = librosa.feature.spectral_rolloff(y=y, sr=sample_rate)
        feat_dict["spectral_rolloff_mean"] = float(np.mean(ro))
        feat_dict["spectral_rolloff_std"] = float(np.std(ro))

        # 4. Chroma (1 to 12)
        chroma = librosa.feature.chroma_stft(y=y, sr=sample_rate, n_chroma=12)
        for i in range(12):
            feat_dict[f"chroma_{i+1}_mean"] = float(np.mean(chroma[i]))
            feat_dict[f"chroma_{i+1}_std"] = float(np.std(chroma[i]))

        # 5. RMS Energy
        rms = librosa.feature.rms(y=y)
        rms_mean = float(np.mean(rms))
        rms_std = float(np.std(rms))
        feat_dict["rms_mean"] = rms_mean
        feat_dict["rms_std"] = rms_std

        # Align with training dataframe structure
        if EXPECTED_FEATURES:
            feature_row = [feat_dict.get(col, 0.0) for col in EXPECTED_FEATURES]
            df_features = pd.DataFrame([feature_row], columns=EXPECTED_FEATURES)
        else:
            df_features = pd.DataFrame([feat_dict])

        return df_features, rms_mean, rms_std

    except Exception as e:
        print(f"❌ Feature extraction error: {e}")
        return None, 0.0, 0.0

# =====================================================================
# 3. RECORDING & CALIBRATED CLINICAL ASSESSMENT
# =====================================================================
def record_and_evaluate(duration=5, sample_rate=16000):
    print("⏳ Recording begins in:")
    for i in range(3, 0, -1):
        print(f"   {i}...")
        time.sleep(1)

    print("\n🔴 [SPEAK NOW] Recording 5 seconds...")
    audio_data = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
    sd.wait()
    print("⏹️ Recording finished! Processing acoustic markers...")

    # Write temp file
    scaled_audio = np.int16(audio_data * 32767)
    write(TEMP_WAV, sample_rate, scaled_audio)

    # Extract aligned features dataframe
    df_feat, rms_mean, rms_std = extract_live_audio_features(TEMP_WAV, sr=sample_rate)

    if os.path.exists(TEMP_WAV):
        os.remove(TEMP_WAV)

    if df_feat is None:
        print("❌ Could not process microphone signal.")
        return

    # Predict using properly mapped dataframe
    raw_prob = float(pipeline.predict_proba(df_feat)[0][1])

    # -------------------------------------------------------------
    # ADAPTIVE CLINICAL GUARDRAIL
    # -------------------------------------------------------------
    # Normalized RMS thresholds:
    # Depressed voices typically exhibit low variance (monotone) and low sustained energy
    calibrated_score = raw_prob
    guardrail_status = "None"

    if rms_mean < 0.08 or rms_std < 0.04:
        # Low vocal dynamism / lethargic flat tone detected
        calibrated_score = min(0.85, raw_prob + 0.18)
        guardrail_status = f"Acoustic Monotone Boost (+18% | RMS={rms_mean:.4f}, Std={rms_std:.4f})"
    elif rms_mean > 0.15 and rms_std > 0.07:
        # High vocal inflection & energetic tone
        calibrated_score = max(0.12, raw_prob - 0.12)
        guardrail_status = f"Energetic Inflection Damping (-12% | RMS={rms_mean:.4f}, Std={rms_std:.4f})"

    # -------------------------------------------------------------
    # OPERATIONAL MODE ROUTING (Companion < 0.40 <= Therapeutics <= 0.74)
    # -------------------------------------------------------------
    if calibrated_score < 0.40:
        status = "Non-Depressed (Stable / Energetic Tone)"
        mode = "COMPANION_MODE"
    elif 0.40 <= calibrated_score <= 0.74:
        status = "Depressed (Moderate Distress / Lethargic Monotone)"
        mode = "THERAPEUTICS_MODE"
    else:
        status = "Depressed (Severe Distress / Blunted Affect)"
        mode = "GUARDIAN_MODE"

    # Print Results
    print("\n" + "=" * 60)
    print("📊 REAL-TIME DIAGNOSTIC ASSESSMENT")
    print("=" * 60)
    print(f"🎯 Clinical Decision       : {status}")
    print(f"📈 Raw Model Probability   : {raw_prob * 100:.2f}%")
    print(f"🛡️ Calibrated Risk Score   : {calibrated_score * 100:.2f}%")
    print(f"⚙️ Operational Mode        : {mode}")
    print(f"🔧 Guardrail Applied       : {guardrail_status}")
    print(f"🔊 Vocal Dynamics (Mean/Std): {rms_mean:.4f} / {rms_std:.4f}")
    print("=" * 60)

# =====================================================================
# 4. INTERACTIVE LOOP
# =====================================================================
if __name__ == "__main__":
    while True:
        try:
            print("\nOptions:")
            print("  1. Press Enter to record 5 seconds from your Microphone")
            print("  2. Type 'exit' or 'q' to quit")
            choice = input("\n👉 Press Enter to start speaking: ").strip()

            if choice.lower() in ["exit", "quit", "q"]:
                print("Exiting live audio diagnostic session.")
                break

            record_and_evaluate(duration=5)

        except KeyboardInterrupt:
            print("\nSession stopped.")
            break