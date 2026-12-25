import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, recall_score, f1_score, roc_auc_score, classification_report
from imblearn.over_sampling import SMOTE

# ============================================================================
# 1. SETUP & PATHS
# ============================================================================
SEED = 42
np.random.seed(SEED)

PROJECT_ROOT = os.getcwd()

# Candidate paths for visual features
FEATURES_PATHS = [
    os.path.join(PROJECT_ROOT, "dataset", "extracted_features", "all_visual_features .csv"),
    os.path.join(PROJECT_ROOT, "dataset", "extracted_features", "visual_final.csv"),
    os.path.join(PROJECT_ROOT, "all_visual_features .csv"),
    r"C:\Users\alishba masroor\Desktop\NeuroShift\dataset\extracted_features\all_visual_features .csv"
]
FEATURES_PATH = next((p for p in FEATURES_PATHS if os.path.exists(p)), None)

# Candidate paths for labels
LABELS_PATHS = [
    os.path.join(PROJECT_ROOT, "dataset", "extracted_features", "master_training_set.csv"),
    os.path.join(PROJECT_ROOT, "dataset", "master_training_set.csv"),
    os.path.join(PROJECT_ROOT, "master_training_set.csv"),
    r"C:\Users\alishba masroor\Desktop\NeuroShift\dataset\extracted_features\master_training_set.csv"
]
LABELS_PATH = next((p for p in LABELS_PATHS if os.path.exists(p)), None)

MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "models", "visual_model_standalone_best.joblib")

# ============================================================================
# 2. LOAD DATA & CLEAN NOISY COLUMNS
# ============================================================================
def prepare_visual_data():
    if not FEATURES_PATH:
        raise FileNotFoundError("Visual features CSV file nahi mili!")
    
    print(f"📂 Loading Visual Features from: {FEATURES_PATH}")
    df_vis = pd.read_csv(FEATURES_PATH)

    id_col = [c for c in df_vis.columns if 'id' in c.lower() or 'participant' in c.lower()][0]
    df_vis.rename(columns={id_col: "Participant_ID"}, inplace=True)
    df_vis["Participant_ID"] = pd.to_numeric(df_vis["Participant_ID"], errors='coerce')
    df_vis = df_vis.dropna(subset=["Participant_ID"])
    df_vis["Participant_ID"] = df_vis["Participant_ID"].astype(int)

    if "PHQ8_Binary" not in df_vis.columns:
        if not LABELS_PATH or not os.path.exists(LABELS_PATH):
            raise FileNotFoundError(f"Labels file nahi mili: {LABELS_PATH}")
        print(f"📂 Merging ground truth labels from: {LABELS_PATH}")
        df_labels = pd.read_csv(LABELS_PATH)
        lbl_id = [c for c in df_labels.columns if 'id' in c.lower() or 'participant' in c.lower()][0]
        df_labels.rename(columns={lbl_id: "Participant_ID"}, inplace=True)
        df_labels["Participant_ID"] = df_labels["Participant_ID"].astype(int)
        df = pd.merge(df_labels[["Participant_ID", "PHQ8_Binary"]], df_vis, on="Participant_ID", how="inner")
    else:
        df = df_vis.copy()

    # Drop non-feature and constant zero (_min) columns
    feature_cols = [c for c in df.columns if c not in ["Participant_ID", "PHQ8_Binary"] and not c.endswith("_min")]

    X = df[feature_cols].values
    y = df["PHQ8_Binary"].astype(int).values
    return X, y, feature_cols

# ============================================================================
# 3. 5-FOLD STRATIFIED TRAINING WITH SMOTE & CLINICAL THRESHOLD
# ============================================================================
def train_visual_model():
    X, y, feature_cols = prepare_visual_data()
    print(f"✅ Samples: {X.shape[0]} participants, Features: {X.shape[1]}")
    print(f"⚖️ Class Balance: Non-Depressed (0): {sum(y == 0)} | Depressed (1): {sum(y == 1)}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    bacc_list, rec_list, f1_list, auc_list = [], [], [], []

    # Clinical probability threshold for minority class detection
    DECISION_THRESHOLD = 0.35

    print("\n🚀 Starting 5-Fold Stratified Cross-Validation...")
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        # Impute missing values & Robust Scaling
        imputer = SimpleImputer(strategy="median")
        scaler = RobustScaler()
        X_train_proc = scaler.fit_transform(imputer.fit_transform(X_train))
        X_val_proc = scaler.transform(imputer.transform(X_val))

        # Inner-fold SMOTE (sirf training data par lagana hai, validation par nahi)
        min_samples = np.bincount(y_train).min()
        k_neigh = max(1, min(3, min_samples - 1))
        smote = SMOTE(k_neighbors=k_neigh, random_state=SEED)
        X_train_bal, y_train_bal = smote.fit_resample(X_train_proc, y_train)

        # Regularized Ensemble Classifier
        clf = RandomForestClassifier(
            n_estimators=120,
            max_depth=5,
            min_samples_split=4,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=SEED
        )
        clf.fit(X_train_bal, y_train_bal)

        # Inference with clinical threshold
        val_probs = clf.predict_proba(X_val_proc)[:, 1]
        val_preds = (val_probs >= DECISION_THRESHOLD).astype(int)

        bacc = balanced_accuracy_score(y_val, val_preds)
        rec = recall_score(y_val, val_preds, zero_division=0)
        f1 = f1_score(y_val, val_preds, zero_division=0)
        auc = roc_auc_score(y_val, val_probs) if len(np.unique(y_val)) > 1 else 0.5

        bacc_list.append(bacc)
        rec_list.append(rec)
        f1_list.append(f1)
        auc_list.append(auc)

        print(f"Fold {fold} -> Balanced Acc: {bacc:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")

    print("\n" + "=" * 60)
    print(f"📊 Mean Balanced Accuracy : {np.mean(bacc_list):.4f}")
    print(f"📊 Mean Recall (Depressed): {np.mean(rec_list):.4f}")
    print(f"📊 Mean F1 Score (Dep)    : {np.mean(f1_list):.4f}")
    print(f"📊 Mean ROC-AUC           : {np.mean(auc_list):.4f}")
    print("=" * 60)

    # Full data fit & save artifact
    imputer = SimpleImputer(strategy="median")
    scaler = RobustScaler()
    X_full_proc = scaler.fit_transform(imputer.fit_transform(X))
    
    k_neigh_full = max(1, min(3, np.bincount(y).min() - 1))
    smote_full = SMOTE(k_neighbors=k_neigh_full, random_state=SEED)
    X_full_bal, y_full_bal = smote_full.fit_resample(X_full_proc, y)

    final_clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=5,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=SEED
    )
    final_clf.fit(X_full_bal, y_full_bal)

    artifact = {
        "imputer": imputer,
        "scaler": scaler,
        "model": final_clf,
        "feature_columns": feature_cols,
        "threshold": DECISION_THRESHOLD
    }

    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    joblib.dump(artifact, MODEL_SAVE_PATH)
    print(f"💾 Visual Model successfully saved to: {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_visual_model()