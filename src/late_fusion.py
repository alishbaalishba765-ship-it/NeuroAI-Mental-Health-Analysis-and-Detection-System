import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
    roc_auc_score
)
import warnings
warnings.filterwarnings("ignore")

# 1. Paths Setup
PROJECT_ROOT = r"C:\Users\alishba masroor\Desktop\NeuroShift"
FEAT_DIR = os.path.join(PROJECT_ROOT, "dataset", "extracted_features")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# 2. Files Load Karein
print("⏳ Loading Modality Datasets...")
labels_df = pd.read_csv(os.path.join(FEAT_DIR, "master_training_set.csv"))
text_emb_df = pd.read_csv(os.path.join(FEAT_DIR, "participant_bert_embeddings.csv"))
audio_df = pd.read_csv(os.path.join(FEAT_DIR, "audio_final.csv"))
visual_df = pd.read_csv(os.path.join(FEAT_DIR, "visual_final.csv"))

# Column names standard karein
for df in [labels_df, text_emb_df, audio_df, visual_df]:
    id_col = [c for c in df.columns if "id" in c.lower() or "participant" in c.lower()][0]
    df.rename(columns={id_col: "Participant_ID"}, inplace=True)
    df["Participant_ID"] = df["Participant_ID"].astype(int)

# 3. Intersection / Common Participants
common_ids = sorted(list(
    set(labels_df["Participant_ID"]) & 
    set(text_emb_df["Participant_ID"]) & 
    set(audio_df["Participant_ID"]) & 
    set(visual_df["Participant_ID"])
))
print(f"✅ Tri-modal Overlapping Participants: {len(common_ids)}")

df_labels_matched = labels_df[labels_df["Participant_ID"].isin(common_ids)].sort_values("Participant_ID").reset_index(drop=True)
y = df_labels_matched["PHQ8_Binary"].values.astype(int)

non_feats = ["Participant_ID", "PHQ8_Binary", "PHQ8_Score", "Gender", "Raw_Text", "Clean_Text"]

X_text = text_emb_df[text_emb_df["Participant_ID"].isin(common_ids)].sort_values("Participant_ID")
X_text = X_text[[c for c in X_text.columns if c not in non_feats]].values

X_audio = audio_df[audio_df["Participant_ID"].isin(common_ids)].sort_values("Participant_ID")
X_audio = X_audio[[c for c in X_audio.columns if c not in non_feats]].values

X_visual = visual_df[visual_df["Participant_ID"].isin(common_ids)].sort_values("Participant_ID")
X_visual = X_visual[[c for c in X_visual.columns if c not in non_feats]].values

# 4. Out-of-Fold (OOF) Probabilities Containers
oof_text = np.zeros(len(common_ids))
oof_audio = np.zeros(len(common_ids))
oof_visual = np.zeros(len(common_ids))

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("⚙️ Generating Out-of-Fold Probabilities (5-Fold CV)...")
for train_idx, val_idx in skf.split(X_text, y):
    # Text Stream (MentalBERT Embeddings + Linear SVM)
    s_t = StandardScaler()
    clf_t = SVC(kernel="linear", probability=True, class_weight="balanced", random_state=42)
    clf_t.fit(s_t.fit_transform(X_text[train_idx]), y[train_idx])
    oof_text[val_idx] = clf_t.predict_proba(s_t.transform(X_text[val_idx]))[:, 1]

    # Audio Stream (Random Forest 300 Trees)
    s_a = StandardScaler()
    clf_a = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=42)
    clf_a.fit(s_a.fit_transform(X_audio[train_idx]), y[train_idx])
    oof_audio[val_idx] = clf_a.predict_proba(s_a.transform(X_audio[val_idx]))[:, 1]

    # Visual Stream (Standalone Balanced RF)
    s_v = RobustScaler()
    clf_v = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", random_state=42)
    clf_v.fit(s_v.fit_transform(X_visual[train_idx]), y[train_idx])
    oof_visual[val_idx] = clf_v.predict_proba(s_v.transform(X_visual[val_idx]))[:, 1]

# 5. Fusion Table Save Karein
fusion_table = pd.DataFrame({
    "Participant_ID": common_ids,
    "Text_Prob": oof_text,
    "Audio_Prob": oof_audio,
    "Visual_Prob": oof_visual,
    "PHQ8_Binary": y
})
fusion_path = os.path.join(FEAT_DIR, "fusion_table.csv")
fusion_table.to_csv(fusion_path, index=False)
print(f"📁 Fusion Table saved to: {fusion_path}")

# 6. Evaluation Function
def evaluate_stream(probs, y_true, name):
    preds = (probs >= 0.50).astype(int)
    acc = accuracy_score(y_true, preds)
    bacc = balanced_accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, zero_division=0)
    rec = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)
    auc = roc_auc_score(y_true, probs) if len(np.unique(y_true)) > 1 else 0.5
    return {
        "Modality / Fusion": name,
        "Accuracy": round(acc, 4),
        "Balanced_Acc": round(bacc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1_Score": round(f1, 4),
        "ROC_AUC": round(auc, 4)
    }

# 7. Ablation Benchmark Comparisons
results = []
results.append(evaluate_stream(oof_text, y, "Text-only (MentalBERT)"))
results.append(evaluate_stream(oof_audio, y, "Audio-only (RF)"))
results.append(evaluate_stream(oof_visual, y, "Visual-only (High Recall)"))
results.append(evaluate_stream((oof_text + oof_audio) / 2, y, "Text + Audio"))
results.append(evaluate_stream((oof_text + oof_visual) / 2, y, "Text + Visual"))
results.append(evaluate_stream((oof_audio + oof_visual) / 2, y, "Audio + Visual"))

# Meta-Classifier (Late Fusion Gatekeeper)
X_meta = fusion_table[["Text_Prob", "Audio_Prob", "Visual_Prob"]].values
meta_clf = LogisticRegression(class_weight="balanced", random_state=42)
meta_clf.fit(X_meta, y)
meta_probs = meta_clf.predict_proba(X_meta)[:, 1]

results.append(evaluate_stream(meta_probs, y, "Gatekeeper (Text + Audio + Visual)"))

# Save Model Artifact
gatekeeper_model_path = os.path.join(MODELS_DIR, "gatekeeper_late_fusion.joblib")
joblib.dump(meta_clf, gatekeeper_model_path)

# Results Display
res_df = pd.DataFrame(results)
summary_path = os.path.join(RESULTS_DIR, "multimodal_ablation_benchmark.csv")
res_df.to_csv(summary_path, index=False)

print("\n" + "=" * 85)
print("📊 MULTIMODAL ABLATION BENCHMARK RESULTS")
print("=" * 85)
print(res_df.to_string(index=False))
print("=" * 85)
print(f"🏆 Gatekeeper model saved at: {gatekeeper_model_path}")
print(f"📊 Full benchmark CSV saved at: {summary_path}")