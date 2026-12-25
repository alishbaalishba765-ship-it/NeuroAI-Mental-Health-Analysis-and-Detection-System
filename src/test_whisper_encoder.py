import os
import warnings
import numpy as np
import pandas as pd
import torch
import librosa
from transformers import WhisperProcessor, WhisperModel
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, recall_score, precision_score

warnings.filterwarnings("ignore")

# =====================================================================
# 1. CONFIGURATION & PATHS
# =====================================================================
AUDIO_DIR = r"C:\Users\alishba masroor\Downloads\fyp dataset\only_wav_audio"
MASTER_CSV = "dataset/extracted_features/master_training_set.csv"
SAVE_EMB_CSV = "dataset/extracted_features/audio_whisper_encoder_embeddings.csv"

MODEL_NAME = "openai/whisper-base"  # Fast testing ke liye base (ya 'openai/whisper-small')
SAMPLE_RATE = 16000                 # Whisper strictly 16kHz audio expect karta hai
CHUNK_SEC = 30                      # Whisper encoder ka max window 30 seconds hai
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =====================================================================
# 2. LOAD FROZEN WHISPER ENCODER
# =====================================================================
print(f"🔄 Loading Frozen Whisper Encoder ({MODEL_NAME}) on {DEVICE}...")
processor = WhisperProcessor.from_pretrained(MODEL_NAME)
full_model = WhisperModel.from_pretrained(MODEL_NAME).to(DEVICE)

# Freeze encoder weights
encoder = full_model.encoder
encoder.eval()
for param in encoder.parameters():
    param.requires_grad = False

# =====================================================================
# 3. CHUNKING & EMBEDDING EXTRACTION (MEAN POOLING)
# =====================================================================
def extract_whisper_embedding(wav_path):
    """Extracts mean-pooled Whisper encoder embedding from a full .wav file."""
    try:
        y, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
        if len(y) == 0:
            return None

        chunk_samples = CHUNK_SEC * SAMPLE_RATE
        chunk_vectors = []

        for start in range(0, len(y), chunk_samples):
            chunk = y[start:start + chunk_samples]
            if len(chunk) < SAMPLE_RATE:  # Skip chunks shorter than 1 second
                continue

            inputs = processor(chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            input_features = inputs.input_features.to(DEVICE)

            with torch.no_grad():
                outputs = encoder(input_features=input_features)
                chunk_emb = outputs.last_hidden_state.mean(dim=1).cpu().numpy().squeeze()
                chunk_vectors.append(chunk_emb)

        if not chunk_vectors:
            return None

        # Participant-level mean pooling across all 30s chunks
        return np.mean(np.vstack(chunk_vectors), axis=0)

    except Exception as e:
        print(f"   ⚠️ Error processing {wav_path}: {e}")
        return None

def find_all_wav_files(root_dir):
    """Maps Participant IDs to their .wav file paths."""
    wav_map = {}
    if not os.path.exists(root_dir):
        print(f"❌ Directory does not exist: {root_dir}")
        return wav_map

    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if fname.lower().endswith(".wav"):
                # e.g., 303_AUDIO.wav -> 303
                first_part = fname.split("_")[0]
                digits = "".join(ch for ch in first_part if ch.isdigit())
                if digits:
                    wav_map[int(digits)] = os.path.join(dirpath, fname)
    return wav_map

def build_or_load_embeddings():
    """Loads cached embeddings if valid; otherwise extracts from AUDIO_DIR."""
    if os.path.exists(SAVE_EMB_CSV) and os.path.getsize(SAVE_EMB_CSV) > 10:
        df_cached = pd.read_csv(SAVE_EMB_CSV)
        if len(df_cached) > 0:
            print(f"📂 Loading cached embeddings from {SAVE_EMB_CSV}...")
            return df_cached

    print(f"🔍 Scanning for .wav files in: {AUDIO_DIR}")
    wav_map = find_all_wav_files(AUDIO_DIR)
    print(f"✅ Total .wav files found: {len(wav_map)}")

    master_df = pd.read_csv(MASTER_CSV)
    rows = []

    print(f"🎙️ Extracting Whisper Encoder embeddings for {len(master_df)} participants...")
    for idx, row in master_df.iterrows():
        pid = int(row["Participant_ID"])
        label = int(row["PHQ8_Binary"])

        wav_path = wav_map.get(pid)
        if not wav_path:
            print(f"   Skipping Participant {pid}: Audio file not found.")
            continue

        emb = extract_whisper_embedding(wav_path)
        if emb is not None:
            record = {"Participant_ID": pid, "PHQ8_Binary": label}
            for i, val in enumerate(emb):
                record[f"w_emb_{i}"] = val
            rows.append(record)

        if (idx + 1) % 10 == 0 or (idx + 1) == len(master_df):
            print(f"   Processed {idx + 1}/{len(master_df)} participants...")

    emb_df = pd.DataFrame(rows)
    if len(emb_df) > 0:
        os.makedirs(os.path.dirname(SAVE_EMB_CSV), exist_ok=True)
        emb_df.to_csv(SAVE_EMB_CSV, index=False)
        print(f"✅ Embeddings saved to {SAVE_EMB_CSV} (Shape: {emb_df.shape})")
    return emb_df

# =====================================================================
# 4. 5-FOLD STRATIFIED CV EVALUATION (OVERFITTING CHECK)
# =====================================================================
def evaluate_classifiers(emb_df):
    feature_cols = [c for c in emb_df.columns if c.startswith("w_emb_")]
    X = emb_df[feature_cols].values
    y = emb_df["PHQ8_Binary"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "LogisticRegression (L2, Balanced)": LogisticRegression(
            C=0.1, class_weight="balanced", max_iter=1000, random_state=42
        ),
        "RandomForest (Balanced)": RandomForestClassifier(
            n_estimators=300, max_depth=6, class_weight="balanced", random_state=42
        ),
    }

    for name, clf in models.items():
        print(f"\n=========================================")
        print(f"📊 Evaluating: {name}")
        print(f"=========================================")

        oof_preds = np.zeros(len(y))
        oof_probs = np.zeros(len(y))
        train_aucs = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            X_train, y_train = X[train_idx], y[train_idx]
            X_val, y_val = X[val_idx], y[val_idx]

            clf.fit(X_train, y_train)

            train_prob = clf.predict_proba(X_train)[:, 1]
            train_aucs.append(roc_auc_score(y_train, train_prob))

            val_prob = clf.predict_proba(X_val)[:, 1]
            oof_probs[val_idx] = val_prob
            oof_preds[val_idx] = (val_prob >= 0.5).astype(int)

        val_auc = roc_auc_score(y, oof_probs)
        val_f1 = f1_score(y, oof_preds, zero_division=0)
        val_rec = recall_score(y, oof_preds, zero_division=0)
        val_prec = precision_score(y, oof_preds, zero_division=0)

        print(f"Mean Train ROC-AUC : {np.mean(train_aucs):.4f}")
        print(f"OOF Val ROC-AUC    : {val_auc:.4f}")
        print(f"OOF F1-Score       : {val_f1:.4f}")
        print(f"OOF Recall         : {val_rec:.4f}")
        print(f"OOF Precision      : {val_prec:.4f}")
        print(f"Overfitting Gap    : {np.mean(train_aucs) - val_auc:.4f}")

if __name__ == "__main__":
    df = build_or_load_embeddings()
    if len(df) > 0:
        evaluate_classifiers(df)
    else:
        print("❌ No audio embeddings extracted. Please check AUDIO_DIR path.")