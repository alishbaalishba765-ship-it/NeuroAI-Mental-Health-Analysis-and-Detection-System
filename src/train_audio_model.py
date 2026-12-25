import pandas as pd
import numpy as np
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# ============================================================
# DYNAMIC PATH RESOLUTION (AUTO-SEARCH PROJECT DIRECTORY)
# ============================================================

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent if CURRENT_DIR.name == "src" else CURRENT_DIR

def find_matching_file(patterns, description):
    """Recursively searches the project directory for matching file patterns."""
    for pattern in patterns:
        matches = list(PROJECT_ROOT.rglob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"Could not locate {description} inside '{PROJECT_ROOT}'. "
        f"Searched patterns: {patterns}"
    )

# Locate the master labels file and audio features file automatically
MASTER_PATH = find_matching_file(
    ["master_training_set.csv", "*train_split*.csv"],
    "Master Labels CSV"
)

AUDIO_PATH = find_matching_file(
    ["audio_final.csv", "audio_features.csv", "*audio*features*.csv"],
    "Audio Features CSV"
)

# Set up output directory for saving the trained model
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "audio_model.joblib"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("LOADING DATA")
print("=" * 60)
print(f"Master Labels Path : {MASTER_PATH}")
print(f"Audio Features Path: {AUDIO_PATH}")

master = pd.read_csv(MASTER_PATH)
audio = pd.read_csv(AUDIO_PATH)

print("Master rows:", len(master))
print("Audio rows:", len(audio))


# ============================================================
# MERGE MASTER LABELS WITH AUDIO FEATURES
# ============================================================

print("\n" + "=" * 60)
print("MATCHING PARTICIPANTS")
print("=" * 60)

# Dynamically identify the Participant ID column name in both dataframes
master_id_col = [c for c in master.columns if "participant" in c.lower() or "id" in c.lower()][0]
audio_id_col = [c for c in audio.columns if "participant" in c.lower() or "id" in c.lower()][0]

# Ensure IDs have consistent integer data types before merging
master[master_id_col] = pd.to_numeric(master[master_id_col], errors="coerce").dropna().astype(int)
audio[audio_id_col] = pd.to_numeric(audio[audio_id_col], errors="coerce").dropna().astype(int)

data = master.merge(
    audio,
    left_on=master_id_col,
    right_on=audio_id_col,
    how="inner"
)

print("Matched participants:", len(data))


# ============================================================
# CHECK LABELS
# ============================================================

target_column = "PHQ8_Binary"

print(f"\n{target_column} distribution:")
print(data[target_column].value_counts().sort_index())


# ============================================================
# SELECT AUDIO FEATURES
# ============================================================

# Exclude ID and target label columns to isolate acoustic features
exclude_cols = {
    "participant_id", "Participant_ID", "PHQ8_Binary", 
    "PHQ8_Score", "Gender", "PHQ8_Binary_x", "PHQ8_Binary_y"
}

feature_columns = [
    column for column in audio.columns
    if column not in exclude_cols
]

X = data[feature_columns].copy()
y = data[target_column].copy()

print("\nNumber of audio features:", X.shape[1])
print("Number of participants:", X.shape[0])


# ============================================================
# CONVERT FEATURES TO NUMERIC
# ============================================================

# Coerce any non-numeric strings to NaN and replace infinite values
X = X.apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

print("\n" + "=" * 60)
print("TRAIN / TEST SPLIT")
print("=" * 60)

# Perform an 80/20 stratified split to preserve class ratios
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining label distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting label distribution:")
print(y_test.value_counts().sort_index())


# ============================================================
# TRAIN AUDIO MODEL
# ============================================================

print("\n" + "=" * 60)
print("TRAINING AUDIO MODEL")
print("=" * 60)

# Build a scikit-learn pipeline with median imputation and a balanced Random Forest
model = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_split=4,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

model.fit(X_train, y_train)
print("Training completed.")


# ============================================================
# PREDICTIONS & EVALUATION
# ============================================================

y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

print("\n" + "=" * 60)
print("AUDIO MODEL RESULTS")
print("=" * 60)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        digits=4,
        zero_division=0
    )
)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Compute ROC-AUC only if both binary classes are present in the test split
if len(np.unique(y_test)) == 2:
    auc = roc_auc_score(y_test, y_probability)
    print(f"\nROC-AUC: {auc:.4f}")


# ============================================================
# SAVE MODEL ARTIFACT
# ============================================================

joblib.dump(
    {
        "model": model,
        "feature_columns": feature_columns,
        "target_column": target_column
    },
    MODEL_PATH
)

print("\n" + "=" * 60)
print("MODEL SAVED")
print("=" * 60)
print(f"Artifact path: {MODEL_PATH}")
print("\nAudio model training finished successfully.")