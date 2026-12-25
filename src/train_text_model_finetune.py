import os
import copy
import random
import time

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from transformers import BertTokenizer, BertModel

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    balanced_accuracy_score
)


# ============================================================
# NEUROSHIFT
# STEP 5 - BERT FINE-TUNING
# PARTICIPANT-LEVEL TRAINING
# ============================================================

print("\n" + "=" * 80)
print("NEUROSHIFT - STEP 5: BERT FINE-TUNING")
print("=" * 80)


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# 2. PATHS
# ============================================================

SRC_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROJECT_ROOT = os.path.dirname(
    SRC_DIR
)

FEATURES_DIR = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "extracted_features"
)

INPUT_PATH = os.path.join(
    FEATURES_DIR,
    "text_chunks.csv"
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "models"
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

MODEL_OUTPUT_PATH = os.path.join(
    MODEL_DIR,
    "text_bert_finetuned_best.pt"
)

RESULTS_OUTPUT_PATH = os.path.join(
    FEATURES_DIR,
    "text_bert_finetune_cv_results.csv"
)


# ============================================================
# 3. SETTINGS
# ============================================================

MODEL_NAME = "bert-base-uncased"

# ------------------------------------------------------------
# CPU optimization
# ------------------------------------------------------------
# 256 is considerably faster than 384 on CPU.
#
# BERT supports maximum 512 tokens, but we do not need
# 384/512 for this baseline.
# ------------------------------------------------------------

MAX_LEN = 256

N_FOLDS = 5

# Start with 5 epochs.
# Early stopping will stop training if necessary.
EPOCHS = 5

PATIENCE = 2

# One participant at a time.
#
# This is important because each participant has a different
# number of chunks.
# ------------------------------------------------------------

BATCH_SIZE = 1

# BERT learning rate
BERT_LR = 2e-5

# Classifier learning rate
CLASSIFIER_LR = 1e-3

WEIGHT_DECAY = 0.01

# Gradient clipping prevents unstable updates.
MAX_GRAD_NORM = 1.0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 4. DEVICE INFORMATION
# ============================================================

print(
    f"\nDevice: {DEVICE}"
)

if torch.cuda.is_available():

    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

else:

    print(
        "\nCPU mode enabled."
    )

    print(
        "Fine-tuning BERT on CPU can be slow."
    )

    print(
        f"MAX_LEN={MAX_LEN} is being used to reduce runtime."
    )


# ============================================================
# 5. LOAD DATA
# ============================================================

print("\n" + "=" * 80)
print("[STEP 1] Loading text chunks")
print("=" * 80)


if not os.path.exists(INPUT_PATH):

    raise FileNotFoundError(
        f"\nCould not find:\n{INPUT_PATH}\n\n"
        "Run your text chunk creation script first."
    )


df = pd.read_csv(
    INPUT_PATH
)


print(
    f"\nTotal chunks: {len(df)}"
)

print(
    f"Unique participants: "
    f"{df['Participant_ID'].nunique()}"
)


# ============================================================
# 6. CHECK REQUIRED COLUMNS
# ============================================================

print(
    "\nChecking required columns..."
)

required_columns = [
    "Participant_ID",
    "Chunk_Text",
    "PHQ8_Binary"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )

    print(
        f"[OK] {column}"
    )


# ============================================================
# 7. CLEAN PARTICIPANT IDs
# ============================================================

df["Participant_ID"] = (
    df["Participant_ID"]
    .astype(str)
    .str.strip()
)


# ============================================================
# 8. CLEAN TEXT
# ============================================================

df["Chunk_Text"] = (
    df["Chunk_Text"]
    .fillna("")
    .astype(str)
    .str.strip()
)


# Remove completely empty chunks.

before = len(df)

df = df[
    df["Chunk_Text"].str.len() > 0
].copy()

after = len(df)

if before != after:

    print(
        f"\nRemoved {before - after} empty chunks."
    )


# ============================================================
# 9. CLEAN LABEL
# ============================================================

df["PHQ8_Binary"] = (
    pd.to_numeric(
        df["PHQ8_Binary"],
        errors="coerce"
    )
)

if df["PHQ8_Binary"].isna().any():

    raise ValueError(
        "PHQ8_Binary contains missing/non-numeric values."
    )


df["PHQ8_Binary"] = (
    df["PHQ8_Binary"]
    .astype(int)
)


# Check labels.

unique_labels = sorted(
    df["PHQ8_Binary"].unique()
)

print(
    f"\nPHQ8_Binary values: {unique_labels}"
)

if unique_labels != [0, 1]:

    raise ValueError(
        "PHQ8_Binary must contain only 0 and 1."
    )


# ============================================================
# 10. PARTICIPANT-LEVEL TABLE
# ============================================================

print("\n" + "=" * 80)
print("[STEP 2] Creating participant-level table")
print("=" * 80)


# Check whether one participant accidentally has
# multiple labels.

label_counts = (
    df.groupby(
        "Participant_ID"
    )["PHQ8_Binary"]
    .nunique()
)


if (label_counts > 1).any():

    problematic = (
        label_counts[
            label_counts > 1
        ]
    )

    raise ValueError(
        "Some participants have multiple PHQ8 labels:\n"
        f"{problematic}"
    )


participant_df = (
    df[
        [
            "Participant_ID",
            "PHQ8_Binary"
        ]
    ]
    .drop_duplicates(
        subset=["Participant_ID"]
    )
    .reset_index(drop=True)
)


participants = (
    participant_df[
        "Participant_ID"
    ]
    .astype(str)
    .values
)


participant_labels = (
    participant_df[
        "PHQ8_Binary"
    ]
    .astype(int)
    .values
)


print(
    f"\nParticipants: {len(participants)}"
)

print(
    f"Non-depressed: "
    f"{np.sum(participant_labels == 0)}"
)

print(
    f"Depressed: "
    f"{np.sum(participant_labels == 1)}"
)


# ============================================================
# 11. TOKENIZER
# ============================================================

print("\n" + "=" * 80)
print("[STEP 3] Loading BERT tokenizer")
print("=" * 80)


tokenizer = BertTokenizer.from_pretrained(
    MODEL_NAME
)


print(
    "[OK] BERT tokenizer loaded."
)


# ============================================================
# 12. PARTICIPANT DATASET
# ============================================================

class ParticipantDataset(Dataset):

    def __init__(
        self,
        dataframe,
        participant_ids,
        tokenizer,
        max_len=256
    ):

        self.dataframe = dataframe

        self.participant_ids = [
            str(x)
            for x in participant_ids
        ]

        self.tokenizer = tokenizer

        self.max_len = max_len

    def __len__(self):

        return len(
            self.participant_ids
        )

    def __getitem__(self, idx):

        participant_id = (
            self.participant_ids[idx]
        )

        participant_rows = (
            self.dataframe[
                self.dataframe[
                    "Participant_ID"
                ].astype(str)
                == participant_id
            ]
        )

        texts = (
            participant_rows[
                "Chunk_Text"
            ]
            .astype(str)
            .tolist()
        )

        label = int(
            participant_rows[
                "PHQ8_Binary"
            ].iloc[0]
        )

        # ----------------------------------------------------
        # Tokenize all chunks of this participant
        # ----------------------------------------------------

        encoding = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )

        # IMPORTANT:
        #
        # input_ids:
        # [number_of_chunks, MAX_LEN]
        #
        # attention_mask:
        # [number_of_chunks, MAX_LEN]
        #
        # label:
        # [1]
        #
        # This fixes the previous:
        #
        # Expected input batch_size (1)
        # to match target batch_size (0)
        #
        # error.
        # ----------------------------------------------------

        return {
            "input_ids": encoding[
                "input_ids"
            ],

            "attention_mask": encoding[
                "attention_mask"
            ],

            "label": torch.tensor(
                [label],
                dtype=torch.long
            ),

            "participant_id": participant_id
        }


# ============================================================
# 13. COLLATE FUNCTION
# ============================================================

def collate_participants(batch):

    # batch_size=1
    #
    # We remove only the DataLoader outer dimension.
    #
    # label remains [1], NOT scalar [].

    item = batch[0]

    return {
        "input_ids": item[
            "input_ids"
        ],

        "attention_mask": item[
            "attention_mask"
        ],

        "label": item[
            "label"
        ],

        "participant_id": item[
            "participant_id"
        ]
    }


# ============================================================
# 14. MODEL
# ============================================================

class ParticipantBERTClassifier(
    nn.Module
):

    def __init__(self):

        super().__init__()

        print(
            "Loading pretrained BERT..."
        )

        self.bert = BertModel.from_pretrained(
            MODEL_NAME
        )

        # ----------------------------------------------------
        # BERT IS FULLY UNFROZEN
        # ----------------------------------------------------

        for param in self.bert.parameters():

            param.requires_grad = True

        bert_dim = (
            self.bert.config.hidden_size
        )

        # ----------------------------------------------------
        # Participant-level classifier
        # ----------------------------------------------------

        self.classifier = nn.Sequential(

            nn.Linear(
                bert_dim,
                128
            ),

            nn.ReLU(),

            nn.Dropout(
                0.3
            ),

            nn.Linear(
                128,
                2
            )
        )

    def forward(
        self,
        input_ids,
        attention_mask
    ):

        # ----------------------------------------------------
        # input_ids shape:
        #
        # [chunks, MAX_LEN]
        #
        # ----------------------------------------------------

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # ----------------------------------------------------
        # CLS embedding
        #
        # [chunks, 768]
        # ----------------------------------------------------

        cls_embeddings = (
            outputs.last_hidden_state[
                :, 0, :
            ]
        )

        # ----------------------------------------------------
        # Mean pooling over participant chunks
        #
        # [chunks, 768]
        #
        #       ↓
        #
        # [1, 768]
        # ----------------------------------------------------

        participant_embedding = (
            cls_embeddings.mean(
                dim=0,
                keepdim=True
            )
        )

        # ----------------------------------------------------
        # Classifier
        #
        # [1, 768]
        #
        #       ↓
        #
        # [1, 2]
        # ----------------------------------------------------

        logits = self.classifier(
            participant_embedding
        )

        return logits


# ============================================================
# 15. TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    epoch,
    total_epochs
):

    model.train()

    total_loss = 0.0

    total_participants = len(loader)

    start_time = time.time()

    for batch_number, batch in enumerate(
        loader,
        start=1
    ):

        input_ids = (
            batch[
                "input_ids"
            ].to(DEVICE)
        )

        attention_mask = (
            batch[
                "attention_mask"
            ].to(DEVICE)
        )

        label = (
            batch[
                "label"
            ].to(DEVICE)
        )

        # ----------------------------------------------------
        # SAFETY CHECK
        # ----------------------------------------------------

        if label.dim() == 0:

            label = label.view(1)

        if label.shape[0] != 1:

            label = label.view(-1)

        optimizer.zero_grad()

        # ----------------------------------------------------
        # Forward pass
        # ----------------------------------------------------

        logits = model(
            input_ids,
            attention_mask
        )

        # ----------------------------------------------------
        # SAFETY CHECK
        #
        # logits = [1, 2]
        # label  = [1]
        # ----------------------------------------------------

        if logits.dim() == 1:

            logits = logits.unsqueeze(0)

        label = label.long()

        loss = criterion(
            logits,
            label
        )

        # ----------------------------------------------------
        # Backpropagation
        # ----------------------------------------------------

        loss.backward()

        # Gradient clipping

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            MAX_GRAD_NORM
        )

        optimizer.step()

        loss_value = loss.item()

        total_loss += loss_value

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if (
            batch_number == 1
            or batch_number % 10 == 0
            or batch_number == total_participants
        ):

            elapsed = (
                time.time()
                - start_time
            )

            print(
                f"    Epoch {epoch}/{total_epochs} | "
                f"Participant "
                f"{batch_number}/{total_participants} | "
                f"Loss={loss_value:.4f} | "
                f"Time={elapsed:.1f}s",
                flush=True
            )

    return (
        total_loss
        / max(
            len(loader),
            1
        )
    )


# ============================================================
# 16. EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    loader
):

    model.eval()

    all_labels = []

    all_predictions = []

    all_probabilities = []

    all_ids = []

    for batch in loader:

        input_ids = (
            batch[
                "input_ids"
            ].to(DEVICE)
        )

        attention_mask = (
            batch[
                "attention_mask"
            ].to(DEVICE)
        )

        label = (
            batch[
                "label"
            ].to(DEVICE)
        )

        # Make sure label is [1]

        if label.dim() == 0:

            label = label.view(1)

        logits = model(
            input_ids,
            attention_mask
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        prediction = torch.argmax(
            logits,
            dim=1
        )

        all_labels.append(
            int(
                label[0].item()
            )
        )

        all_predictions.append(
            int(
                prediction[0].item()
            )
        )

        all_probabilities.append(
            float(
                probabilities[
                    0, 1
                ].item()
            )
        )

        all_ids.append(
            batch[
                "participant_id"
            ]
        )

    return (
        np.array(all_labels),
        np.array(all_predictions),
        np.array(all_probabilities),
        all_ids
    )


# ============================================================
# 17. CROSS VALIDATION
# ============================================================

print("\n" + "=" * 80)
print(
    "[STEP 4] Participant-level "
    "5-fold BERT fine-tuning"
)
print("=" * 80)


skf = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=SEED
)


fold_results = []

best_overall_f1 = -1

best_overall_state = None


# ============================================================
# 18. FOLD LOOP
# ============================================================

for fold, (
    train_indices,
    val_indices
) in enumerate(
    skf.split(
        participants,
        participant_labels
    ),
    start=1
):

    print("\n\n")

    print("=" * 80)

    print(
        f"FOLD {fold}/{N_FOLDS}"
    )

    print("=" * 80)


    # --------------------------------------------------------
    # Participant split
    # --------------------------------------------------------

    train_participants = (
        participants[
            train_indices
        ]
    )

    val_participants = (
        participants[
            val_indices
        ]
    )

    train_labels = (
        participant_labels[
            train_indices
        ]
    )

    val_labels = (
        participant_labels[
            val_indices
        ]
    )


    print(
        f"\nTraining participants: "
        f"{len(train_participants)}"
    )

    print(
        f"Validation participants: "
        f"{len(val_participants)}"
    )

    print(
        f"Training class distribution: "
        f"0={np.sum(train_labels == 0)}, "
        f"1={np.sum(train_labels == 1)}"
    )

    print(
        f"Validation class distribution: "
        f"0={np.sum(val_labels == 0)}, "
        f"1={np.sum(val_labels == 1)}"
    )


    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    train_dataset = ParticipantDataset(
        df,
        train_participants,
        tokenizer,
        MAX_LEN
    )

    val_dataset = ParticipantDataset(
        df,
        val_participants,
        tokenizer,
        MAX_LEN
    )


    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_participants
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_participants
    )


    # --------------------------------------------------------
    # Create fresh BERT model
    # --------------------------------------------------------

    model = ParticipantBERTClassifier()

    model = model.to(
        DEVICE
    )


    # --------------------------------------------------------
    # Class weights
    # --------------------------------------------------------

    class_counts = np.bincount(
        train_labels,
        minlength=2
    )


    class_weights = (
        len(train_labels)
        /
        (
            2.0
            * class_counts
        )
    )


    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32
    ).to(DEVICE)


    print(
        f"\nClass weights: "
        f"{class_weights.cpu().numpy()}"
    )


    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )


    # --------------------------------------------------------
    # Separate learning rates
    #
    # BERT:
    # 2e-5
    #
    # Classifier:
    # 1e-3
    # --------------------------------------------------------

    bert_parameters = [
        p
        for p in model.bert.parameters()
        if p.requires_grad
    ]

    classifier_parameters = [
        p
        for p in model.classifier.parameters()
        if p.requires_grad
    ]


    optimizer = torch.optim.AdamW(

        [
            {
                "params": bert_parameters,
                "lr": BERT_LR
            },

            {
                "params": classifier_parameters,
                "lr": CLASSIFIER_LR
            }
        ],

        weight_decay=WEIGHT_DECAY
    )


    print(
        "\nBERT is now UNFROZEN."
    )

    print(
        f"BERT learning rate: {BERT_LR}"
    )

    print(
        f"Classifier learning rate: "
        f"{CLASSIFIER_LR}"
    )


    # --------------------------------------------------------
    # Count trainable parameters
    # --------------------------------------------------------

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )


    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    best_fold_f1 = -1

    best_fold_state = None

    patience_counter = 0


    # ========================================================
    # EPOCH LOOP
    # ========================================================

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        print(
            "\n"
            + "-" * 70
        )

        print(
            f"Starting Epoch "
            f"{epoch}/{EPOCHS}"
        )

        print(
            "-" * 70
        )


        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            epoch,
            EPOCHS
        )


        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        (
            y_true,
            y_pred,
            y_prob,
            _
        ) = evaluate(
            model,
            val_loader
        )


        precision, recall, f1, _ = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                average="binary",
                pos_label=1,
                zero_division=0
            )
        )


        balanced_acc = (
            balanced_accuracy_score(
                y_true,
                y_pred
            )
        )


        print(
            "\n"
            + "-" * 70
        )

        print(
            f"Epoch {epoch:02d} RESULTS"
        )

        print(
            "-" * 70
        )

        print(
            f"Loss            : "
            f"{train_loss:.4f}"
        )

        print(
            f"Precision       : "
            f"{precision:.4f}"
        )

        print(
            f"Recall          : "
            f"{recall:.4f}"
        )

        print(
            f"F1              : "
            f"{f1:.4f}"
        )

        print(
            f"Balanced Acc    : "
            f"{balanced_acc:.4f}"
        )


        # ----------------------------------------------------
        # Save best epoch
        # ----------------------------------------------------

        if f1 > best_fold_f1:

            best_fold_f1 = f1

            best_fold_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

            print(
                "New best epoch saved."
            )

        else:

            patience_counter += 1

            print(
                f"No improvement. "
                f"Patience "
                f"{patience_counter}/{PATIENCE}"
            )

            if (
                patience_counter
                >= PATIENCE
            ):

                print(
                    "\nEarly stopping."
                )

                break


    # ========================================================
    # FINAL FOLD EVALUATION
    # ========================================================

    if best_fold_state is None:

        raise RuntimeError(
            f"No best model state was saved "
            f"for fold {fold}."
        )


    model.load_state_dict(
        best_fold_state
    )


    (
        y_true,
        y_pred,
        y_prob,
        participant_ids
    ) = evaluate(
        model,
        val_loader
    )


    accuracy = accuracy_score(
        y_true,
        y_pred
    )


    balanced_acc = (
        balanced_accuracy_score(
            y_true,
            y_pred
        )
    )


    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="binary",
            pos_label=1,
            zero_division=0
        )
    )


    macro_f1 = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )[2]
    )


    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

    if len(
        np.unique(y_true)
    ) == 2:

        auc = roc_auc_score(
            y_true,
            y_prob
        )

    else:

        auc = float("nan")


    cm = confusion_matrix(
        y_true,
        y_pred
    )


    # ========================================================
    # FOLD RESULTS
    # ========================================================

    print("\n" + "=" * 70)

    print(
        f"FOLD {fold} FINAL RESULTS"
    )

    print("=" * 70)

    print(
        f"Accuracy        : "
        f"{accuracy:.4f}"
    )

    print(
        f"Balanced Accuracy: "
        f"{balanced_acc:.4f}"
    )

    print(
        f"Precision       : "
        f"{precision:.4f}"
    )

    print(
        f"Recall          : "
        f"{recall:.4f}"
    )

    print(
        f"F1              : "
        f"{f1:.4f}"
    )

    print(
        f"Macro F1        : "
        f"{macro_f1:.4f}"
    )

    print(
        f"ROC-AUC         : "
        f"{auc:.4f}"
    )

    print(
        "\nConfusion Matrix:"
    )

    print(
        cm
    )


    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    fold_results.append(
        {
            "fold": fold,

            "accuracy": accuracy,

            "balanced_accuracy":
                balanced_acc,

            "precision": precision,

            "recall": recall,

            "f1": f1,

            "macro_f1": macro_f1,

            "roc_auc": auc
        }
    )


    # --------------------------------------------------------
    # Best overall model
    # --------------------------------------------------------

    if f1 > best_overall_f1:

        best_overall_f1 = f1

        best_overall_state = (
            copy.deepcopy(
                best_fold_state
            )
        )

        print(
            "\nNew BEST OVERALL model."
        )


    # --------------------------------------------------------
    # Free memory
    # --------------------------------------------------------

    del model

    del train_loader

    del val_loader

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# ============================================================
# 19. CROSS-VALIDATION SUMMARY
# ============================================================

results_df = pd.DataFrame(
    fold_results
)


print("\n\n" + "=" * 80)

print(
    "CROSS-VALIDATION SUMMARY"
)

print("=" * 80)


for metric in [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "macro_f1",
    "roc_auc"
]:

    mean_value = (
        results_df[
            metric
        ].mean()
    )

    std_value = (
        results_df[
            metric
        ].std()
    )

    print(
        f"{metric.upper():20s}: "
        f"{mean_value:.4f} "
        f"+/- {std_value:.4f}"
    )


# ============================================================
# 20. SAVE CV RESULTS
# ============================================================

results_df.to_csv(
    RESULTS_OUTPUT_PATH,
    index=False
)


print(
    f"\nCV results saved to:"
)

print(
    RESULTS_OUTPUT_PATH
)


# ============================================================
# 21. SAVE BEST MODEL
# ============================================================

if best_overall_state is not None:

    torch.save(
        best_overall_state,
        MODEL_OUTPUT_PATH
    )

    print(
        "\nBest fine-tuned BERT model saved to:"
    )

    print(
        MODEL_OUTPUT_PATH
    )

else:

    print(
        "\nWARNING: No best model was saved."
    )


# ============================================================
# 22. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 80)

print(
    "STEP 5 COMPLETED"
)

print("=" * 80)


print(
    "\nParticipant-level validation was used."
)

print(
    "All chunks belonging to the same participant "
    "remain in the same fold."
)

print(
    "\nBERT was FULLY UNFROZEN and fine-tuned."
)

print(
    "\nPHQ8_Binary was used as the depression label."
)

print(
    "\nBDI-11 was NOT used."
)

print(
    "\nThe best fine-tuned text model is ready "
    "for the next evaluation/fusion stage."
)

print(
    "\n" + "=" * 80
)