import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. PATH RESOLUTION (Exact NeuroShift Layout)
# ============================================================
SRC_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in locals() else os.getcwd()
PROJECT_ROOT = os.path.dirname(SRC_DIR) if os.path.basename(SRC_DIR) == "src" else SRC_DIR

DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
FEATURES_DIR = os.path.join(DATASET_DIR, "extracted_features")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "results", "text_classifier_comparison")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Candidate input files in order of preference
POSSIBLE_INPUTS = [
    os.path.join(FEATURES_DIR, "participant_bert_embeddings.csv"),
    os.path.join(PROJECT_ROOT, "participant_bert_embeddings.csv"),
    os.path.join(FEATURES_DIR, "text_features_labeled.csv"),
    os.path.join(FEATURES_DIR, "text_training_clean.csv")
]

MASTER_LABELS_PATH = os.path.join(FEATURES_DIR, "master_training_set.csv")
DEV_SPLIT_PATH = os.path.join(DATASET_DIR, "data", "dev_split_Depression_AVEC2017.csv")
TRAIN_SPLIT_PATH = os.path.join(DATASET_DIR, "data", "train_split_Depression_AVEC2017.csv")

SEED = 42
np.random.seed(SEED)

# ============================================================
# 2. ROBUST DATA LOADER & MERGER
# ============================================================
def load_and_prepare_data():
    input_csv = None
    for p in POSSIBLE_INPUTS:
        if os.path.exists(p):
            input_csv = p
            break

    if input_csv is None:
        raise FileNotFoundError(f"Embeddings CSV not found in checked locations:\n{POSSIBLE_INPUTS}")

    print(f"Loading participant data from: {input_csv}")
    df = pd.read_csv(input_csv)

    # Standardize Participant ID column
    pid_col = None
    for c in ["Participant_ID", "participant_id", "ID", "participant"]:
        if c in df.columns:
            pid_col = c
            break

    if pid_col is None:
        pid_col = df.columns[0]
    df[pid_col] = df[pid_col].astype(str)

    # Attach labels if not directly in the embedding file
    target_col = None
    for c in ["PHQ8_Binary", "label", "target_numeric", "target", "PHQ_Binary"]:
        if c in df.columns:
            target_col = c
            break

    if target_col is None:
        print("Target column missing in embedding file. Merging from split labels...")
        labels_map = {}
        for sp in [MASTER_LABELS_PATH, TRAIN_SPLIT_PATH, DEV_SPLIT_PATH]:
            if os.path.exists(sp):
                ldf = pd.read_csv(sp)
                id_col = "Participant_ID" if "Participant_ID" in ldf.columns else ldf.columns[0]
                t_col = "PHQ8_Binary" if "PHQ8_Binary" in ldf.columns else "label"
                for _, r in ldf.dropna(subset=[t_col]).iterrows():
                    labels_map[str(r[id_col])] = int(r[t_col])
        
        df["PHQ8_Binary"] = df[pid_col].map(labels_map)
        target_col = "PHQ8_Binary"

    # Drop unlabelled participants (leaves exact 107 participants)
    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    df[target_col] = df[target_col].astype(int)

    # Detect 768 BERT feature columns
    embedding_cols = [
        c for c in df.columns
        if c.startswith("bert_") or c.startswith("emb_") or c.startswith("bert_dim_") or str(c).isdigit()
    ]

    if len(embedding_cols) >= 768:
        feature_cols = embedding_cols[:768]
    else:
        # Exclude metadata columns
        excluded = [pid_col, target_col, "PHQ8_Score", "Gender", "Raw_Text", "Clean_Text", "text", "value"]
        feature_cols = [c for c in df.columns if c not in excluded]

    # Participant-level averaging if multiple chunks exist per ID
    grouped_df = df.groupby(pid_col)[feature_cols].mean()
    grouped_labels = df.groupby(pid_col)[target_col].first()

    X = grouped_df.values
    y = grouped_labels.values
    participant_ids = grouped_df.index.values

    print(f"Prepared Feature Matrix X: {X.shape} (Participants x Dimensions)")
    print(f"Target Distribution: Non-Depressed (0): {np.sum(y == 0)}, Depressed (1): {np.sum(y == 1)}")

    return X, y, participant_ids, feature_cols, pid_col, target_col

# ============================================================
# 3. THRESHOLD OPTIMIZATION (TRAIN FOLD ONLY - NO LEAKAGE)
# ============================================================
def optimize_threshold_train_only(y_train, train_probs):
    thresholds = np.linspace(0.05, 0.95, 181)
    best_thresh = 0.50
    best_bacc = -1.0

    for t in thresholds:
        preds = (train_probs >= t).astype(int)
        score = balanced_accuracy_score(y_train, preds)
        if score > best_bacc:
            best_bacc = score
            best_thresh = t

    return best_thresh

# ============================================================
# 4. 5-FOLD CV PIPELINE
# ============================================================
def run_benchmark():
    X, y, participant_ids, feature_cols, pid_col, target_col = load_and_prepare_data()

    classifiers = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED))
        ]),
        "LinearSVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="linear", probability=True, class_weight="balanced", random_state=SEED))
        ]),
        "RBFSVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=SEED))
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=500, max_depth=10, class_weight="balanced", random_state=SEED, n_jobs=-1
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=500, max_depth=10, class_weight="balanced", random_state=SEED, n_jobs=-1
        )
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    all_fold_records = []
    oof_predictions = {name: np.zeros(len(y)) for name in classifiers}
    oof_thresholds = {name: np.zeros(len(y)) for name in classifiers}

    print("\n" + "=" * 75)
    print("STARTING 5-FOLD PARTICIPANT-LEVEL CV")
    print("=" * 75)

    for name, pipeline in classifiers.items():
        print(f"\nEvaluating Classifier: {name}")

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model = clone(pipeline)
            model.fit(X_train, y_train)

            # Predict train probabilities for inner-threshold selection
            train_probs = model.predict_proba(X_train)[:, 1]
            opt_thresh = optimize_threshold_train_only(y_train, train_probs)

            # Inference on unseen validation fold
            val_probs = model.predict_proba(X_val)[:, 1]
            val_preds = (val_probs >= opt_thresh).astype(int)

            oof_predictions[name][val_idx] = val_probs
            oof_thresholds[name][val_idx] = opt_thresh

            all_fold_records.append({
                "model": name,
                "fold": fold,
                "accuracy": accuracy_score(y_val, val_preds),
                "balanced_accuracy": balanced_accuracy_score(y_val, val_preds),
                "f1": f1_score(y_val, val_preds, pos_label=1, zero_division=0),
                "precision": precision_score(y_val, val_preds, pos_label=1, zero_division=0),
                "recall": recall_score(y_val, val_preds, pos_label=1, zero_division=0),
                "roc_auc": roc_auc_score(y_val, val_probs) if len(np.unique(y_val)) == 2 else np.nan,
                "threshold": opt_thresh
            })

    # Summary aggregations
    results_df = pd.DataFrame(all_fold_records)
    results_df.to_csv(os.path.join(OUTPUT_DIR, "text_classifier_fold_results.csv"), index=False)

    summary_df = results_df.groupby("model").agg({
        "balanced_accuracy": ["mean", "std"],
        "f1": ["mean", "std"],
        "roc_auc": ["mean", "std"],
        "accuracy": ["mean", "std"],
        "precision": ["mean", "std"],
        "recall": ["mean", "std"],
        "threshold": ["mean"]
    })

    summary_df.columns = [f"{col[0]}_{col[1]}" for col in summary_df.columns]
    summary_df = summary_df.sort_values(by="balanced_accuracy_mean", ascending=False).reset_index()
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "text_classifier_model_comparison.csv"), index=False)

    print("\n" + "=" * 75)
    print("FINAL BENCHMARK COMPARISON (Sorted by Balanced Accuracy)")
    print("=" * 75)
    print(summary_df[["model", "balanced_accuracy_mean", "f1_mean", "roc_auc_mean", "accuracy_mean"]].to_string(index=False))

    # Save Top Model
    best_name = summary_df.iloc[0]["model"]
    best_row = summary_df.iloc[0]
    best_pipeline = clone(classifiers[best_name])
    best_pipeline.fit(X, y)

    final_train_probs = best_pipeline.predict_proba(X)[:, 1]
    final_thresh = optimize_threshold_train_only(y, final_train_probs)

    best_model_path = os.path.join(MODELS_DIR, "best_text_classifier.joblib")
    joblib.dump(best_pipeline, best_model_path)

    metadata = {
        "best_classifier": best_name,
        "final_decision_threshold": float(final_thresh),
        "cv_balanced_accuracy": f"{best_row['balanced_accuracy_mean']:.4f} ± {best_row['balanced_accuracy_std']:.4f}",
        "cv_f1_score": f"{best_row['f1_mean']:.4f} ± {best_row['f1_std']:.4f}",
        "cv_roc_auc": f"{best_row['roc_auc_mean']:.4f} ± {best_row['roc_auc_std']:.4f}",
        "total_participants": len(y)
    }

    with open(os.path.join(OUTPUT_DIR, "best_text_classifier_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=4)

    print("\n" + "=" * 75)
    print(f"WINNING MODEL: {best_name}")
    print(f"BALANCED ACCURACY: {metadata['cv_balanced_accuracy']}")
    print(f"F1 SCORE:         {metadata['cv_f1_score']}")
    print(f"ROC-AUC:          {metadata['cv_roc_auc']}")
    print(f"Exported artifact: {best_model_path}")
    print("=" * 75)

if __name__ == "__main__":
    run_benchmark()