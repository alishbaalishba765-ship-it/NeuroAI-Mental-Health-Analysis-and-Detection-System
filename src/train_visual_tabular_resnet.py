import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, recall_score, precision_score

# ============================================================================
# 1. SETUP & REPRODUCIBILITY
# ============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Candidate paths for visual features
FEATURES_PATHS = [
    os.path.join(PROJECT_ROOT, "dataset", "extracted_features", "all_visual_features .csv"),
    os.path.join(PROJECT_ROOT, "dataset", "extracted_features", "visual_final.csv"),
    os.path.join(PROJECT_ROOT, "all_visual_features .csv"),
    r"C:\Users\alishba masroor\Desktop\NeuroShift\dataset\extracted_features\all_visual_features .csv"
]
FEATURES_PATH = next((p for p in FEATURES_PATHS if os.path.exists(p)), None)

# Candidate paths for ground truth labels
LABELS_PATHS = [
    os.path.join(PROJECT_ROOT, "dataset", "extracted_features", "master_training_set.csv"),
    os.path.join(PROJECT_ROOT, "dataset", "master_training_set.csv"),
    os.path.join(PROJECT_ROOT, "master_training_set.csv"),
    r"C:\Users\alishba masroor\Desktop\NeuroShift\dataset\extracted_features\master_training_set.csv"
]
LABELS_PATH = next((p for p in LABELS_PATHS if os.path.exists(p)), None)

MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "models", "visual_resnet_best.pt")

# ============================================================================
# 2. DATA LOADING & 42 CLINICAL FEATURES EXTRACTION
# ============================================================================
def load_and_preprocess():
    if not FEATURES_PATH:
        raise FileNotFoundError("Visual features CSV file nahi mili!")

    print(f"📥 Loading visual features from: {FEATURES_PATH}")
    df_vis = pd.read_csv(FEATURES_PATH)
    
    # Standardize Participant_ID column
    id_col = [c for c in df_vis.columns if 'id' in c.lower() or 'participant' in c.lower()][0]
    df_vis.rename(columns={id_col: "Participant_ID"}, inplace=True)
    df_vis["Participant_ID"] = pd.to_numeric(df_vis["Participant_ID"], errors='coerce')
    df_vis = df_vis.dropna(subset=["Participant_ID"])
    df_vis["Participant_ID"] = df_vis["Participant_ID"].astype(int)

    # Merge labels if PHQ8_Binary is missing
    if "PHQ8_Binary" not in df_vis.columns:
        if not LABELS_PATH or not os.path.exists(LABELS_PATH):
            raise FileNotFoundError(f"Master labels file nahi mili: {LABELS_PATH}")
        print(f"📥 Merging labels from: {LABELS_PATH}")
        df_labels = pd.read_csv(LABELS_PATH)
        lbl_id = [c for c in df_labels.columns if 'id' in c.lower() or 'participant' in c.lower()][0]
        df_labels.rename(columns={lbl_id: "Participant_ID"}, inplace=True)
        df_labels["Participant_ID"] = df_labels["Participant_ID"].astype(int)
        df = pd.merge(df_vis, df_labels[["Participant_ID", "PHQ8_Binary"]], on="Participant_ID", how="inner")
    else:
        df = df_vis.copy()

    # Drop non-feature and zero-variance constant _min columns (Leaves 42 active features)
    feature_cols = [c for c in df.columns if c not in ["Participant_ID", "PHQ8_Binary"] and not c.endswith("_min")]
    
    X = df[feature_cols].values
    y = df["PHQ8_Binary"].astype(int).values
    return X, y, feature_cols

# ============================================================================
# 3. PYTORCH DATASET & LAYER-NORM TABULAR RESNET
# ============================================================================
class TabularDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class TabularResBlock(nn.Module):
    def __init__(self, dim, dropout=0.3):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        out = F.relu(self.norm1(self.fc1(x)))
        out = self.dropout(out)
        out = self.norm2(self.fc2(out))
        return F.relu(out + residual)

class TabularVisualResNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_classes=2):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        self.block1 = TabularResBlock(hidden_dim, dropout=0.3)
        self.block2 = TabularResBlock(hidden_dim, dropout=0.3)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x = self.input_layer(x)
        x = self.block1(x)
        x = self.block2(x)
        return self.head(x)

# ============================================================================
# 4. TRAINING WITH STRATIFIED 5-FOLD CV & THRESHOLD CALIBRATION
# ============================================================================
def train_model():
    X, y, feat_cols = load_and_preprocess()
    print(f"📊 Training Tabular ResNet on {X.shape[0]} samples with {X.shape[1]} clinical visual features.")
    print(f"⚖️ Class distribution: Non-Depressed (0): {sum(y == 0)}, Depressed (1): {sum(y == 1)}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_baccs, cv_f1s, cv_recalls = [], [], []

    # Clinical probability threshold for minority class detection
    DECISION_THRESHOLD = 0.35

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        # Impute missing values and robust scale
        imputer = SimpleImputer(strategy="median")
        scaler = RobustScaler()
        X_train = scaler.fit_transform(imputer.fit_transform(X_train))
        X_val = scaler.transform(imputer.transform(X_val))

        # Balanced class loss weighting
        n_samples = len(y_train)
        n_pos = sum(y_train == 1)
        n_neg = sum(y_train == 0)
        # Boost depressed class weight to prevent all-zero predictions
        pos_weight = (n_samples / (2.0 * max(1, n_pos))) * 1.2
        neg_weight = n_samples / (2.0 * max(1, n_neg))
        weight = torch.tensor([neg_weight, pos_weight], dtype=torch.float32).to(DEVICE)

        train_loader = DataLoader(TabularDataset(X_train, y_train), batch_size=16, shuffle=True, drop_last=True)
        val_loader = DataLoader(TabularDataset(X_val, y_val), batch_size=16, shuffle=False)

        model = TabularVisualResNet(input_dim=X.shape[1]).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

        # Train loop
        for epoch in range(45):
            model.train()
            for bx, by in train_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                optimizer.step()

        # Validation loop with Softmax probabilities and calibrated threshold
        model.eval()
        val_probs, val_actuals = [], []
        with torch.no_grad():
            for bx, by in val_loader:
                bx = bx.to(DEVICE)
                logits = model(bx)
                probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
                val_probs.extend(probs)
                val_actuals.extend(by.numpy())

        val_probs = np.array(val_probs)
        val_actuals = np.array(val_actuals)
        
        # Apply 0.35 clinical threshold instead of 0.50 argmax
        val_preds = (val_probs >= DECISION_THRESHOLD).astype(int)

        bacc = balanced_accuracy_score(val_actuals, val_preds)
        f1 = f1_score(val_actuals, val_preds, pos_label=1, zero_division=0)
        rec = recall_score(val_actuals, val_preds, pos_label=1, zero_division=0)

        cv_baccs.append(bacc)
        cv_f1s.append(f1)
        cv_recalls.append(rec)
        print(f"Fold {fold} - Balanced Acc: {bacc:.4f} | Recall (Dep): {rec:.4f} | F1 (Dep): {f1:.4f}")

    print("\n" + "=" * 60)
    print(f"✅ 5-Fold Mean Balanced Accuracy : {np.mean(cv_baccs):.4f}")
    print(f"✅ 5-Fold Mean Recall (Depressed): {np.mean(cv_recalls):.4f}")
    print(f"✅ 5-Fold Mean F1 Score (Dep)    : {np.mean(cv_f1s):.4f}")
    print("=" * 60)

    # Retrain on full dataset and save artifact
    imputer = SimpleImputer(strategy="median")
    scaler = RobustScaler()
    X_full = scaler.fit_transform(imputer.fit_transform(X))
    full_loader = DataLoader(TabularDataset(X_full, y), batch_size=16, shuffle=True, drop_last=True)
    
    final_model = TabularVisualResNet(input_dim=X.shape[1]).to(DEVICE)
    final_weight = torch.tensor([1.0, 2.5], dtype=torch.float32).to(DEVICE)
    optimizer = torch.optim.AdamW(final_model.parameters(), lr=1e-3, weight_decay=1e-2)

    for epoch in range(45):
        final_model.train()
        for bx, by in full_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()
            loss = nn.CrossEntropyLoss(weight=final_weight)(final_model(bx), by)
            loss.backward()
            optimizer.step()

    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    torch.save(final_model.state_dict(), MODEL_SAVE_PATH)
    print(f"\n💾 Calibrated Visual ResNet model saved to: {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_model()