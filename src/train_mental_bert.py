"""
NeuroShift - train_mental_bert.py (Full 107 Participants Pipeline)
==================================================================
1. Dataset: Complete DAIC-WOZ (Train + Dev Splits = 107 participants).
2. Backbone: MentalBERT ('mental/mental-bert-base-uncased') feature extractor.
3. Transcript Handling: 128-word overlapping chunks with participant-level Mean Pooling.
4. Evaluation: Stratified 5-Fold Cross Validation with Confusion Matrix, F1 & FNR.
5. Storage: Saves final mental_bert_linear_head.joblib and tokenizer.
"""

import os
import glob
import joblib
import warnings
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")

print("=" * 80)
print("🚀 [NeuroShift] Full 107-Participant MentalBERT Chunked Training Pipeline")
print("=" * 80)

# =====================================================================
# 1. PATH RESOLUTION & SETUP
# =====================================================================
HF_TOKEN = __import__("os").getenv("HF_TOKEN")
MODEL_NAME = "mental/mental-bert-base-uncased"
SEED = 42

np.random.seed(SEED)
torch.manual_seed(SEED)

SRC_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in locals() else os.getcwd()
PROJECT_ROOT = os.path.dirname(SRC_DIR) if os.path.basename(SRC_DIR) == "src" else SRC_DIR
DATA_DIR = os.path.join(PROJECT_ROOT, "dataset", "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "dataset", "extracted_features")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "mental_bert_linear_head.joblib")
TOKENIZER_SAVE_DIR = os.path.join(OUTPUT_DIR, "mental_bert_tokenizer")
EMBEDDINGS_CACHE_PATH = os.path.join(OUTPUT_DIR, "mental_bert_107_embeddings.npz")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHUNK_SIZE = 128
CHUNK_OVERLAP = 32

# =====================================================================
# 2. LOAD ALL 107 LABELS (TRAIN + DEV SPLITS)
# =====================================================================
def load_all_107_labels():
    possible_paths = [
        DATA_DIR,
        os.path.join(PROJECT_ROOT, "dataset"),
        PROJECT_ROOT
    ]
    train_df, dev_df = None, None

    for p in possible_paths:
        t_path = os.path.join(p, "train_split_Depression_AVEC2017.csv")
        d_path = os.path.join(p, "dev_split_Depression_AVEC2017.csv")
        if os.path.exists(t_path) and train_df is None:
            train_df = pd.read_csv(t_path)
        if os.path.exists(d_path) and dev_df is None:
            dev_df = pd.read_csv(d_path)

    if train_df is None or dev_df is None:
        labeled_csv = os.path.join(OUTPUT_DIR, "text_features_labeled.csv")
        if os.path.exists(labeled_csv):
            print(f"⚠️ Split CSVs not found in default paths. Falling back to: {labeled_csv}")
            return pd.read_csv(labeled_csv)
        raise FileNotFoundError("Could not find train_split_Depression_AVEC2017.csv and dev_split_Depression_AVEC2017.csv")

    full_labels = pd.concat([train_df, dev_df], ignore_index=True)
    full_labels.rename(columns={
        "Participant_ID": "participant_id",
        "PHQ8_Binary": "label"
    }, inplace=True)
    return full_labels[["participant_id", "label"]].drop_duplicates()

# =====================================================================
# 3. TRANSCRIPT EXTRACTOR & TOKEN CHUNKER
# =====================================================================
def get_clean_transcript_text(file_path):
    try:
        df = pd.read_csv(file_path, sep="\t")
        if "speaker" not in df.columns or "value" not in df.columns:
            df = pd.read_csv(file_path)
        
        p_df = df[df["speaker"].astype(str).str.lower() == "participant"]
        text = " ".join(p_df["value"].dropna().astype(str).tolist())
        return text.strip()
    except Exception:
        return ""

def chunk_text(text, max_len=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    if not words:
        return [""]
    chunks = []
    step = max_len - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + max_len])
        chunks.append(chunk)
    return chunks

# =====================================================================
# 4. MENTALBERT EMBEDDING EXTRACTION (MEAN POOLING)
# =====================================================================
def extract_pooled_embeddings(participant_texts, tokenizer, encoder):
    encoder.eval()
    participant_vectors = []
    
    print(f"📦 Extracting pooled embeddings across participants on {DEVICE}...")
    with torch.no_grad():
        for idx, text in enumerate(participant_texts):
            chunks = chunk_text(text)
            chunk_vectors = []
            
            for c in chunks:
                enc = tokenizer(
                    c,
                    max_length=CHUNK_SIZE,
                    padding=True,
                    truncation=True,
                    return_tensors="pt"
                )
                input_ids = enc["input_ids"].to(DEVICE)
                attention_mask = enc["attention_mask"].to(DEVICE)

                out = encoder(input_ids=input_ids, attention_mask=attention_mask)
                cls_repr = out.last_hidden_state[:, 0, :].cpu().numpy()
                chunk_vectors.append(cls_repr)

            participant_mean = np.mean(np.vstack(chunk_vectors), axis=0)
            participant_vectors.append(participant_mean)
            
            if (idx + 1) % 15 == 0 or (idx + 1) == len(participant_texts):
                print(f"   Processed {idx + 1}/{len(participant_texts)} participants...")

    return np.vstack(participant_vectors)

# =====================================================================
# 5. EXECUTION PIPELINE
# =====================================================================
def main():
    labels_df = load_all_107_labels()
    
    all_files = glob.glob(os.path.join(DATA_DIR, "*_TRANSCRIPT.csv"))
    if not all_files:
        all_files = glob.glob(os.path.join(DATA_DIR, "**", "*_TRANSCRIPT.csv"), recursive=True)

    file_map = {}
    for f in all_files:
        b = os.path.basename(f)
        pid = b.split("_")[0]
        if pid.isdigit():
            file_map[int(pid)] = f

    matched_ids, matched_texts, matched_labels = [], [], []
    for _, row in labels_df.iterrows():
        pid = int(row["participant_id"])
        if pid in file_map:
            t = get_clean_transcript_text(file_map[pid])
            if t:
                matched_ids.append(pid)
                matched_texts.append(t)
                matched_labels.append(int(row["label"]))

    targets = np.array(matched_labels)
    print(f"\nSuccessfully matched {len(matched_ids)} participants!")
    print(f"Class Distribution: {np.bincount(targets)} (0: Non-Depressed, 1: Depressed)")

    if os.path.exists(EMBEDDINGS_CACHE_PATH):
        print(f"\n⚡ Found cached embeddings: {EMBEDDINGS_CACHE_PATH}. Loading directly...")
        cache = np.load(EMBEDDINGS_CACHE_PATH)
        X = cache["embeddings"]
        targets = cache["targets"]
    else:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
        encoder = AutoModel.from_pretrained(MODEL_NAME, token=HF_TOKEN).to(DEVICE)
        
        X = extract_pooled_embeddings(matched_texts, tokenizer, encoder)
        np.savez_compressed(EMBEDDINGS_CACHE_PATH, embeddings=X, targets=targets)
        tokenizer.save_pretrained(TOKENIZER_SAVE_DIR)
        print(f"✅ Embeddings saved to cache: {EMBEDDINGS_CACHE_PATH}")

    # Stratified 5-Fold Evaluation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_accuracies, fold_precisions, fold_recalls, fold_f1s, fold_aucs, fold_fnrs = [], [], [], [], [], []
    
    # Out-of-fold predictions store karne ke liye (Overall Confusion Matrix ke liye)
    oof_preds = np.zeros_like(targets)
    best_auc = -1.0
    best_clf = None

    print("\n--- 5-Fold Stratified Cross-Validation ---")
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, targets), 1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = targets[train_idx], targets[val_idx]

        clf = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=1e-3,
            class_weight="balanced",
            max_iter=1500,
            random_state=SEED
        )
        clf.fit(X_train, y_train)

        probs = clf.predict_proba(X_val)[:, 1]
        preds = clf.predict(X_val)
        oof_preds[val_idx] = preds

        acc = accuracy_score(y_val, preds)
        prec = precision_score(y_val, preds, pos_label=1, zero_division=0)
        rec = recall_score(y_val, preds, pos_label=1, zero_division=0)
        f1 = f1_score(y_val, preds, pos_label=1, zero_division=0)
        
        # Confusion Matrix & False Negative Rate (FNR = FN / (FN + TP))
        tn, fp, fn, tp = confusion_matrix(y_val, preds, labels=[0, 1]).ravel()
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        try:
            auc = roc_auc_score(y_val, probs)
        except Exception:
            auc = 0.50

        fold_accuracies.append(acc)
        fold_precisions.append(prec)
        fold_recalls.append(rec)
        fold_f1s.append(f1)
        fold_aucs.append(auc)
        fold_fnrs.append(fnr)

        print(f"Fold {fold} | Acc: {acc*100:.1f}% | F1: {f1*100:.1f}% | Recall: {rec*100:.1f}% | FNR: {fnr*100:.1f}% | AUC: {auc*100:.1f}% | CM: [[{tn},{fp}],[{fn},{tp}]]")

        if auc > best_auc:
            best_auc = auc
            best_clf = clf

    # Overall Out-of-Fold Confusion Matrix & FNR
    overall_cm = confusion_matrix(targets, oof_preds, labels=[0, 1])
    tn_all, fp_all, fn_all, tp_all = overall_cm.ravel()
    overall_fnr = fn_all / (fn_all + tp_all) if (fn_all + tp_all) > 0 else 0.0
    overall_f1 = f1_score(targets, oof_preds, pos_label=1, zero_division=0)

    print("\n" + "=" * 80)
    print("📊 FINAL 107-PARTICIPANT MENTALBERT RESULTS")
    print("=" * 80)
    print(f"Mean Accuracy:               {np.mean(fold_accuracies) * 100:.2f}%")
    print(f"Mean Precision:              {np.mean(fold_precisions) * 100:.2f}%")
    print(f"Mean Recall (Sensitivity):   {np.mean(fold_recalls) * 100:.2f}%")
    print(f"Mean F1-Score:               {np.mean(fold_f1s) * 100:.2f}%  (Overall OOF F1: {overall_f1 * 100:.2f}%)")
    print(f"Mean False Negative Rate:    {np.mean(fold_fnrs) * 100:.2f}%  (Overall OOF FNR: {overall_fnr * 100:.2f}%)")
    print(f"Mean ROC-AUC:                {np.mean(fold_aucs) * 100:.2f}%")
    print(f"Peak Fold ROC-AUC:           {best_auc * 100:.2f}%")
    print("-" * 80)
    print("🧩 OVERALL CONFUSION MATRIX (All 107 Participants):")
    print(f"                 Predicted: 0 (Healthy)   Predicted: 1 (Depressed)")
    print(f"Actual: 0        TN = {tn_all:<18}  FP = {fp_all}")
    print(f"Actual: 1        FN = {fn_all:<18}  TP = {tp_all}")
    print("-" * 80)
    print("📋 CLASSIFICATION REPORT (Out-of-Fold):")
    print(classification_report(targets, oof_preds, target_names=["Non-Depressed (0)", "Depressed (1)"]))
    print("=" * 80)

    # Save final artifact
    artifacts = {
        "classifier": best_clf,
        "model_name": MODEL_NAME,
        "n_participants": len(matched_ids)
    }
    joblib.dump(artifacts, MODEL_SAVE_PATH)
    print(f"✅ Final trained classifier saved safely to: {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    main()