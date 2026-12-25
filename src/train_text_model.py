import os
import copy
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from transformers import (
    BertTokenizer,
    BertModel
)

from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score
)


# ============================================================
# NEUROSHIFT
# STEP 4 - PARTICIPANT-LEVEL BERT TRAINING
#
# PURPOSE:
# Depression vs Non-Depression classification
# using DAIC-WOZ participant transcripts.
#
# IMPORTANT:
# - Data is split at PARTICIPANT level.
# - All chunks from one participant stay together.
# - BERT processes each chunk.
# - Chunk [CLS] embeddings are mean-pooled.
# - One participant-level prediction is produced.
# ============================================================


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

PROJECT_ROOT = os.path.dirname(SRC_DIR)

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
    "text_bert_best.pt"
)

RESULTS_PATH = os.path.join(
    FEATURES_DIR,
    "text_model_cv_results.csv"
)


# ============================================================
# 3. SETTINGS
# ============================================================

MODEL_NAME = "bert-base-uncased"

# BERT supports maximum 512 tokens.
# 384 gives some memory/time safety.
MAX_LEN = 384

N_FOLDS = 5

EPOCHS = 10

PATIENCE = 3

# One participant at a time.
#
# This is intentional because every participant has a
# different number of transcript chunks.
BATCH_SIZE = 1

# Since BERT is frozen, only the classifier is trained.
# 1e-3 can be aggressive, so use a smaller LR.
CLASSIFIER_LR = 2e-4

WEIGHT_DECAY = 0.01

GRADIENT_CLIP = 1.0

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# START
# ============================================================

print("\n" + "=" * 80)
print("NEUROSHIFT - PARTICIPANT-LEVEL BERT TRAINING")
print("=" * 80)

print(
    f"\nDevice: {DEVICE}"
)

if torch.cuda.is_available():

    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )


# ============================================================
# 4. LOAD CHUNK DATA
# ============================================================

print("\n" + "=" * 80)
print("[STEP 1] Loading text chunks")
print("=" * 80)


if not os.path.exists(INPUT_PATH):

    raise FileNotFoundError(
        f"""
Could not find:

{INPUT_PATH}

Run create_text_chunks.py first.
"""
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
# 5. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Participant_ID",
    "Chunk_Text",
    "PHQ8_Binary"
]

missing_columns = [
    col
    for col in required_columns
    if col not in df.columns
]

if missing_columns:

    raise ValueError(
        "Missing required columns: "
        + str(missing_columns)
    )


# ============================================================
# 6. CLEAN IDs AND LABELS
# ============================================================

df["Participant_ID"] = (
    df["Participant_ID"]
    .astype(str)
    .str.strip()
)

df["PHQ8_Binary"] = (
    df["PHQ8_Binary"]
    .astype(int)
)


# ============================================================
# 7. CREATE PARTICIPANT-LEVEL TABLE
# ============================================================

print("\n" + "=" * 80)
print("[STEP 2] Creating participant-level table")
print("=" * 80)


participant_df = (
    df[
        [
            "Participant_ID",
            "PHQ8_Binary"
        ]
    ]
    .drop_duplicates()
    .reset_index(drop=True)
)


# ------------------------------------------------------------
# Check that every participant has exactly one label.
# ------------------------------------------------------------

label_counts = (
    df.groupby(
        "Participant_ID"
    )["PHQ8_Binary"]
    .nunique()
)


if (label_counts > 1).any():

    bad_ids = label_counts[
        label_counts > 1
    ].index.tolist()

    raise ValueError(
        "Some participants have multiple labels:\n"
        + str(bad_ids)
    )


participants = (
    participant_df[
        "Participant_ID"
    ]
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
# 8. TOKENIZER
# ============================================================

print("\n" + "=" * 80)
print("[STEP 3] Loading BERT tokenizer")
print("=" * 80)


tokenizer = BertTokenizer.from_pretrained(
    MODEL_NAME
)


print(
    "[OK] Tokenizer loaded."
)


# ============================================================
# 9. PARTICIPANT DATASET
# ============================================================

class ParticipantDataset(Dataset):

    def __init__(
        self,
        dataframe,
        participant_ids,
        tokenizer,
        max_len=384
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


        # ----------------------------------------------------
        # Get all chunks for this participant
        # ----------------------------------------------------

        participant_rows = self.dataframe[
            self.dataframe[
                "Participant_ID"
            ].astype(str)
            == participant_id
        ]


        if len(participant_rows) == 0:

            raise ValueError(
                f"No chunks found for "
                f"participant {participant_id}"
            )


        texts = (
            participant_rows[
                "Chunk_Text"
            ]
            .astype(str)
            .tolist()
        )


        # ----------------------------------------------------
        # Participant-level label
        # ----------------------------------------------------

        label = int(
            participant_rows[
                "PHQ8_Binary"
            ].iloc[0]
        )


        # ----------------------------------------------------
        # Tokenize all chunks
        #
        # Shape:
        #
        # [number_of_chunks, MAX_LEN]
        #
        # ----------------------------------------------------

        encoding = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )


        return {

            "input_ids":
                encoding["input_ids"],

            "attention_mask":
                encoding["attention_mask"],

            # IMPORTANT:
            #
            # Keep a one-dimensional tensor.
            #
            # Shape = [1]
            #
            "label":
                torch.tensor(
                    [label],
                    dtype=torch.long
                ),

            "participant_id":
                participant_id
        }


# ============================================================
# 10. COLLATE FUNCTION
# ============================================================

def collate_participants(batch):

    """
    BATCH_SIZE = 1.

    We return the participant item directly,
    but IMPORTANTLY we do NOT remove the label dimension.

    Correct:

        label.shape = [1]

    Incorrect:

        label.shape = []

    """

    if len(batch) != 1:

        raise ValueError(
            "This participant-level dataset "
            "requires BATCH_SIZE=1."
        )


    item = batch[0]


    return {

        "input_ids":
            item["input_ids"],

        "attention_mask":
            item["attention_mask"],

        "label":
            item["label"],

        "participant_id":
            item["participant_id"]
    }


# ============================================================
# 11. MODEL
# ============================================================

class ParticipantBERTClassifier(
    nn.Module
):

    def __init__(
        self,
        freeze_bert=True
    ):

        super().__init__()


        # ----------------------------------------------------
        # BERT encoder
        # ----------------------------------------------------

        self.bert = BertModel.from_pretrained(
            MODEL_NAME
        )


        # ----------------------------------------------------
        # Freeze BERT for baseline
        # ----------------------------------------------------

        if freeze_bert:

            for param in self.bert.parameters():

                param.requires_grad = False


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

        """
        Input:

            input_ids:
            [number_of_chunks, MAX_LEN]

        Output:

            logits:
            [1, 2]

        """

        # ----------------------------------------------------
        # BERT
        # ----------------------------------------------------

        if all(
            not p.requires_grad
            for p in self.bert.parameters()
        ):

            with torch.no_grad():

                outputs = self.bert(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

        else:

            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask
            )


        # ----------------------------------------------------
        # CLS embedding for each chunk
        #
        # [chunks, 768]
        # ----------------------------------------------------

        cls_embeddings = (
            outputs
            .last_hidden_state[
                :,
                0,
                :
            ]
        )


        # ----------------------------------------------------
        # Mean pooling across chunks
        #
        # [chunks, 768]
        #
        #        ↓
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
        #      ↓
        #
        # [1, 2]
        # ----------------------------------------------------

        logits = self.classifier(
            participant_embedding
        )


        return logits


# ============================================================
# 12. TRAIN FUNCTION
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion
):

    model.train()

    total_loss = 0.0

    total_samples = 0


    for batch in loader:


        input_ids = (
            batch[
                "input_ids"
            ]
            .to(DEVICE)
        )


        attention_mask = (
            batch[
                "attention_mask"
            ]
            .to(DEVICE)
        )


        labels = (
            batch[
                "label"
            ]
            .to(DEVICE)
        )


        # ----------------------------------------------------
        # Safety:
        #
        # labels must be [batch_size]
        #
        # Because BATCH_SIZE = 1:
        #
        # labels = [1]
        # ----------------------------------------------------

        labels = labels.view(-1)


        optimizer.zero_grad()


        # ----------------------------------------------------
        # Forward
        # ----------------------------------------------------

        logits = model(
            input_ids,
            attention_mask
        )


        # ----------------------------------------------------
        # Safety:
        #
        # logits must be [batch_size, 2]
        # ----------------------------------------------------

        if logits.dim() == 1:

            logits = logits.unsqueeze(0)


        # ----------------------------------------------------
        # DEBUG / SAFETY CHECK
        # ----------------------------------------------------

        if logits.size(0) != labels.size(0):

            raise RuntimeError(
                "\nBatch size mismatch!\n"
                f"logits shape = {logits.shape}\n"
                f"labels shape = {labels.shape}\n"
            )


        # ----------------------------------------------------
        # Loss
        # ----------------------------------------------------

        loss = criterion(
            logits,
            labels
        )


        # ----------------------------------------------------
        # Backpropagation
        # ----------------------------------------------------

        loss.backward()


        # ----------------------------------------------------
        # Gradient clipping
        # ----------------------------------------------------

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRADIENT_CLIP
        )


        optimizer.step()


        batch_size = labels.size(0)


        total_loss += (
            loss.item()
            * batch_size
        )


        total_samples += (
            batch_size
        )


    return (
        total_loss
        /
        max(total_samples, 1)
    )


# ============================================================
# 13. EVALUATION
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
            ]
            .to(DEVICE)
        )


        attention_mask = (
            batch[
                "attention_mask"
            ]
            .to(DEVICE)
        )


        labels = (
            batch[
                "label"
            ]
            .to(DEVICE)
        )


        labels = labels.view(-1)


        # ----------------------------------------------------
        # Forward
        # ----------------------------------------------------

        logits = model(
            input_ids,
            attention_mask
        )


        if logits.dim() == 1:

            logits = logits.unsqueeze(0)


        # ----------------------------------------------------
        # Probabilities
        # ----------------------------------------------------

        probabilities = torch.softmax(
            logits,
            dim=1
        )


        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        predictions = torch.argmax(
            logits,
            dim=1
        )


        # ----------------------------------------------------
        # Store results
        # ----------------------------------------------------

        all_labels.extend(
            labels.cpu().numpy().tolist()
        )


        all_predictions.extend(
            predictions.cpu().numpy().tolist()
        )


        all_probabilities.extend(
            probabilities[
                :,
                1
            ]
            .cpu()
            .numpy()
            .tolist()
        )


        all_ids.append(
            batch[
                "participant_id"
            ]
        )


    return (

        np.array(
            all_labels
        ),

        np.array(
            all_predictions
        ),

        np.array(
            all_probabilities
        ),

        all_ids
    )


# ============================================================
# 14. CROSS VALIDATION
# ============================================================

print("\n" + "=" * 80)
print(
    "[STEP 4] Participant-level "
    "5-fold cross-validation"
)
print("=" * 80)


skf = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=SEED
)


fold_results = []


best_overall_f1 = -1.0

best_overall_state = None


# ============================================================
# FOLD LOOP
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


    print("\n")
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


    # ========================================================
    # DATASETS
    # ========================================================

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


    # ========================================================
    # DATALOADERS
    # ========================================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_participants
    )


    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_participants
    )


    # ========================================================
    # MODEL
    # ========================================================

    print(
        "\nLoading BERT model..."
    )


    model = ParticipantBERTClassifier(
        freeze_bert=True
    ).to(DEVICE)


    # ========================================================
    # CLASS WEIGHTS
    # ========================================================

    class_counts = np.bincount(
        train_labels,
        minlength=2
    )


    class_weights = (
        len(train_labels)
        /
        (
            2.0
            *
            class_counts
        )
    )


    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32
    ).to(DEVICE)


    print(
        "\nClass weights: "
        f"{class_weights.cpu().numpy()}"
    )


    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )


    # ========================================================
    # TRAINABLE PARAMETERS
    # ========================================================

    trainable_parameters = [

        p

        for p in model.parameters()

        if p.requires_grad

    ]


    print(
        f"Trainable parameters: "
        f"{sum(p.numel() for p in trainable_parameters):,}"
    )


    optimizer = torch.optim.AdamW(

        trainable_parameters,

        lr=CLASSIFIER_LR,

        weight_decay=WEIGHT_DECAY
    )


    # ========================================================
    # EARLY STOPPING
    # ========================================================

    best_fold_f1 = -1.0

    best_fold_state = None

    patience_counter = 0


    # ========================================================
    # EPOCH LOOP
    # ========================================================

    for epoch in range(
        1,
        EPOCHS + 1
    ):


        train_loss = train_one_epoch(

            model,

            train_loader,

            optimizer,

            criterion
        )


        (
            y_true,
            y_pred,
            y_prob,
            _
        ) = evaluate(

            model,

            val_loader
        )


        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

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

            f"Epoch {epoch:02d} | "

            f"Loss={train_loss:.4f} | "

            f"Precision={precision:.4f} | "

            f"Recall={recall:.4f} | "

            f"F1={f1:.4f} | "

            f"BalancedAcc={balanced_acc:.4f}"
        )


        # ----------------------------------------------------
        # Save best epoch
        # ----------------------------------------------------

        if f1 > best_fold_f1:


            best_fold_f1 = f1


            best_fold_state = (
                copy.deepcopy(
                    model.state_dict()
                )
            )


            patience_counter = 0


        else:


            patience_counter += 1


            if (
                patience_counter
                >= PATIENCE
            ):

                print(
                    "Early stopping."
                )

                break


    # ========================================================
    # FINAL FOLD EVALUATION
    # ========================================================

    if best_fold_state is None:

        raise RuntimeError(
            "No best model state was saved."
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


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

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


    # Macro F1
    _, _, macro_f1, _ = (
        precision_recall_fscore_support(

            y_true,

            y_pred,

            average="macro",

            zero_division=0
        )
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


    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred
    )


    # ========================================================
    # PRINT FOLD RESULTS
    # ========================================================

    print("\n" + "-" * 60)

    print(
        f"FOLD {fold} FINAL RESULTS"
    )

    print("-" * 60)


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


    print(cm)


    # ========================================================
    # SAVE FOLD RESULT
    # ========================================================

    fold_results.append(

        {

            "fold":
                fold,

            "accuracy":
                accuracy,

            "balanced_accuracy":
                balanced_acc,

            "precision":
                precision,

            "recall":
                recall,

            "f1":
                f1,

            "macro_f1":
                macro_f1,

            "roc_auc":
                auc
        }
    )


    # ========================================================
    # BEST OVERALL MODEL
    # ========================================================

    if f1 > best_overall_f1:

        best_overall_f1 = f1

        best_overall_state = (
            copy.deepcopy(
                best_fold_state
            )
        )


# ============================================================
# 15. CROSS-VALIDATION SUMMARY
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

        f"+/- "

        f"{std_value:.4f}"
    )


# ============================================================
# 16. SAVE CV RESULTS
# ============================================================

results_df.to_csv(

    RESULTS_PATH,

    index=False
)


print(
    f"\nCV results saved to:\n"
    f"{RESULTS_PATH}"
)


# ============================================================
# 17. SAVE BEST MODEL
# ============================================================

if best_overall_state is not None:


    checkpoint = {

        "model_state_dict":
            best_overall_state,

        "model_name":
            MODEL_NAME,

        "max_len":
            MAX_LEN,

        "classifier_hidden_dim":
            128,

        "num_classes":
            2,

        "best_f1":
            best_overall_f1,

        "seed":
            SEED,

        "description":
            "DAIC-WOZ participant-level "
            "BERT baseline"
    }


    torch.save(

        checkpoint,

        MODEL_OUTPUT_PATH
    )


    print(
        f"\nBest model saved to:"
    )


    print(
        MODEL_OUTPUT_PATH
    )


# ============================================================
# 18. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 80)

print(
    "STEP 4 COMPLETED SUCCESSFULLY"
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
    "\nThis model is the BERT FROZEN baseline."
)


print(
    "Next stage should be BERT fine-tuning "
    "if this baseline is not strong enough."
)


print(
    "\nDo NOT add BDI-11 yet."
)


print(
    "First establish a strong DAIC-WOZ baseline."
)