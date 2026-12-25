import os
import re
import pandas as pd
import numpy as np


# ============================================================
# NEUROSHIFT - STEP 1
# Prepare DAIC-WOZ Text Training Dataset
# ============================================================

print("\n" + "=" * 70)
print("NEUROSHIFT - DAIC-WOZ TEXT DATASET PREPARATION")
print("=" * 70)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

# Current folder = src/
SRC_DIR = os.path.dirname(os.path.abspath(__file__))

# Project root = NeuroShift/
PROJECT_ROOT = os.path.dirname(SRC_DIR)

# Dataset folders
DATASET_DIR = os.path.join(
    PROJECT_ROOT,
    "dataset"
)

EXTRACTED_FEATURES_DIR = os.path.join(
    DATASET_DIR,
    "extracted_features"
)


# ============================================================
# 2. INPUT FILES
# ============================================================

# Your existing text feature file
TEXT_FEATURES_PATH = os.path.join(
    EXTRACTED_FEATURES_DIR,
    "text_features.csv"
)

# Your existing master training CSV
MASTER_TRAINING_PATH = os.path.join(
    EXTRACTED_FEATURES_DIR,
    "master_training_set.csv"
)


# ============================================================
# 3. OUTPUT FILE
# ============================================================

OUTPUT_PATH = os.path.join(
    EXTRACTED_FEATURES_DIR,
    "text_training_clean.csv"
)


# ============================================================
# 4. CHECK FILES
# ============================================================

print("\n[STEP 1] Checking files...\n")

if not os.path.exists(TEXT_FEATURES_PATH):

    raise FileNotFoundError(
        f"\ntext_features.csv was not found.\n"
        f"Expected location:\n{TEXT_FEATURES_PATH}"
    )

print("[OK] text_features.csv")
print(f"     {TEXT_FEATURES_PATH}")


if not os.path.exists(MASTER_TRAINING_PATH):

    raise FileNotFoundError(
        f"\nmaster_training_set.csv was not found.\n"
        f"Expected location:\n{MASTER_TRAINING_PATH}"
    )

print("[OK] master_training_set.csv")
print(f"     {MASTER_TRAINING_PATH}")


# ============================================================
# 5. LOAD TEXT FEATURES
# ============================================================

print("\n" + "=" * 70)
print("[STEP 2] Loading text_features.csv")
print("=" * 70)

text_df = pd.read_csv(
    TEXT_FEATURES_PATH
)

print(f"\nRows: {len(text_df)}")
print(f"Columns: {len(text_df.columns)}")

print("\nColumns found:")
for column in text_df.columns:
    print(f"  - {column}")


# ============================================================
# 6. LOAD MASTER TRAINING SET
# ============================================================

print("\n" + "=" * 70)
print("[STEP 3] Loading master_training_set.csv")
print("=" * 70)

master_df = pd.read_csv(
    MASTER_TRAINING_PATH
)

print(f"\nRows: {len(master_df)}")
print(f"Columns: {len(master_df.columns)}")

print("\nColumns found:")
for column in master_df.columns:
    print(f"  - {column}")


# ============================================================
# 7. STANDARDIZE PARTICIPANT IDs
# ============================================================

print("\n" + "=" * 70)
print("[STEP 4] Standardizing Participant IDs")
print("=" * 70)

if "Participant_ID" not in text_df.columns:
    raise ValueError(
        "Participant_ID is missing from text_features.csv"
    )

if "Participant_ID" not in master_df.columns:
    raise ValueError(
        "Participant_ID is missing from master_training_set.csv"
    )


text_df["Participant_ID"] = (
    text_df["Participant_ID"]
    .astype(str)
    .str.strip()
)

master_df["Participant_ID"] = (
    master_df["Participant_ID"]
    .astype(str)
    .str.strip()
)


print(
    f"Text unique participants: "
    f"{text_df['Participant_ID'].nunique()}"
)

print(
    f"Master unique participants: "
    f"{master_df['Participant_ID'].nunique()}"
)


# ============================================================
# 8. CHECK DUPLICATES
# ============================================================

print("\n" + "=" * 70)
print("[STEP 5] Checking duplicate Participant IDs")
print("=" * 70)


text_duplicate_count = (
    text_df["Participant_ID"]
    .duplicated()
    .sum()
)

master_duplicate_count = (
    master_df["Participant_ID"]
    .duplicated()
    .sum()
)


print(
    f"Duplicate rows in text_features.csv: "
    f"{text_duplicate_count}"
)

print(
    f"Duplicate rows in master_training_set.csv: "
    f"{master_duplicate_count}"
)


if text_duplicate_count > 0:

    print(
        "\nWARNING: text_features.csv contains duplicate "
        "Participant_ID values."
    )

    print(
        "We will NOT automatically remove them."
    )


if master_duplicate_count > 0:

    print(
        "\nWARNING: master_training_set.csv contains duplicate "
        "Participant_ID values."
    )


# ============================================================
# 9. CHECK REQUIRED COLUMNS
# ============================================================

print("\n" + "=" * 70)
print("[STEP 6] Checking required columns")
print("=" * 70)


required_text_columns = [
    "Participant_ID",
    "Raw_Text"
]


for column in required_text_columns:

    if column not in text_df.columns:

        raise ValueError(
            f"Required text column missing: {column}"
        )

    print(f"[OK] Text column: {column}")


required_label_columns = [
    "Participant_ID",
    "PHQ8_Binary",
    "PHQ8_Score"
]


for column in required_label_columns:

    if column not in master_df.columns:

        raise ValueError(
            f"Required label column missing: {column}"
        )

    print(f"[OK] Label column: {column}")


# ============================================================
# 10. SELECT ONLY LABEL INFORMATION WE NEED
# ============================================================

print("\n" + "=" * 70)
print("[STEP 7] Preparing PHQ-8 labels")
print("=" * 70)


labels_df = master_df[
    [
        "Participant_ID",
        "PHQ8_Binary",
        "PHQ8_Score"
    ]
].copy()


# Convert labels to numeric
labels_df["PHQ8_Binary"] = pd.to_numeric(
    labels_df["PHQ8_Binary"],
    errors="coerce"
)

labels_df["PHQ8_Score"] = pd.to_numeric(
    labels_df["PHQ8_Score"],
    errors="coerce"
)


# ============================================================
# 11. CHECK LABEL VALUES
# ============================================================

print("\nPHQ8_Binary values:")

print(
    labels_df["PHQ8_Binary"]
    .value_counts(dropna=False)
    .sort_index()
)


invalid_labels = labels_df[
    ~labels_df["PHQ8_Binary"].isin([0, 1])
    & labels_df["PHQ8_Binary"].notna()
]


if len(invalid_labels) > 0:

    print(
        "\nWARNING: Invalid PHQ8_Binary values found:"
    )

    print(
        invalid_labels[
            ["Participant_ID", "PHQ8_Binary"]
        ]
    )

else:

    print(
        "\n[OK] PHQ8_Binary contains only 0 and 1."
    )


# ============================================================
# 12. MERGE TEXT + LABELS
# ============================================================

print("\n" + "=" * 70)
print("[STEP 8] Matching text with PHQ-8 labels")
print("=" * 70)


merged_df = text_df.merge(
    labels_df,
    on="Participant_ID",
    how="inner"
)


print(
    f"\nText participants: "
    f"{text_df['Participant_ID'].nunique()}"
)

print(
    f"Training label participants: "
    f"{labels_df['Participant_ID'].nunique()}"
)

print(
    f"Successfully matched participants: "
    f"{merged_df['Participant_ID'].nunique()}"
)


# ============================================================
# 13. FIND UNMATCHED PARTICIPANTS
# ============================================================

text_ids = set(
    text_df["Participant_ID"]
)

master_ids = set(
    labels_df["Participant_ID"]
)


text_without_labels = text_ids - master_ids

labels_without_text = master_ids - text_ids


print(
    f"\nText participants without labels: "
    f"{len(text_without_labels)}"
)

print(
    f"Labels without text: "
    f"{len(labels_without_text)}"
)


if len(text_without_labels) > 0:

    print("\nSome text participants have no training label.")

    print(
        "First few:"
    )

    print(
        list(text_without_labels)[:10]
    )


if len(labels_without_text) > 0:

    print("\nSome labeled participants have no text.")

    print(
        "First few:"
    )

    print(
        list(labels_without_text)[:10]
    )


# ============================================================
# 14. CLEAN RAW TEXT
# ============================================================

print("\n" + "=" * 70)
print("[STEP 9] Cleaning Raw_Text")
print("=" * 70)


def clean_text(text):

    if pd.isna(text):

        return ""

    text = str(text)

    # Convert to lowercase
    text = text.lower()

    # Remove XML/HTML-like tags
    text = re.sub(
        r"<[^>]+>",
        " ",
        text
    )

    # Remove bracketed annotations
    # Examples:
    # [laughter]
    # [noise]
    # [sigh]
    text = re.sub(
        r"\[[^\]]*\]",
        " ",
        text
    )

    # Remove DAIC-style xxx placeholder
    text = re.sub(
        r"\bxxx\b",
        " ",
        text
    )

    # Normalize whitespace
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


merged_df["Clean_Text"] = (
    merged_df["Raw_Text"]
    .apply(clean_text)
)


# ============================================================
# 15. CHECK EMPTY TEXT
# ============================================================

empty_text = (
    merged_df["Clean_Text"]
    .str.len()
    .eq(0)
)


print(
    f"\nEmpty transcripts: "
    f"{empty_text.sum()}"
)


if empty_text.sum() > 0:

    print(
        "Removing participants with empty transcripts..."
    )

    merged_df = merged_df[
        ~empty_text
    ].copy()


# ============================================================
# 16. CONVERT PHQ LABELS
# ============================================================

merged_df = merged_df.dropna(
    subset=["PHQ8_Binary"]
).copy()


merged_df["PHQ8_Binary"] = (
    merged_df["PHQ8_Binary"]
    .astype(int)
)


# ============================================================
# 17. CALCULATE TEXT LENGTH
# ============================================================

print("\n" + "=" * 70)
print("[STEP 10] Calculating transcript statistics")
print("=" * 70)


merged_df["Text_Word_Count"] = (
    merged_df["Clean_Text"]
    .str.split()
    .str.len()
)


merged_df["Text_Character_Count"] = (
    merged_df["Clean_Text"]
    .str.len()
)


print(
    f"\nAverage words: "
    f"{merged_df['Text_Word_Count'].mean():.2f}"
)

print(
    f"Median words: "
    f"{merged_df['Text_Word_Count'].median():.2f}"
)

print(
    f"Minimum words: "
    f"{merged_df['Text_Word_Count'].min()}"
)

print(
    f"Maximum words: "
    f"{merged_df['Text_Word_Count'].max()}"
)


# ============================================================
# 18. CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("[STEP 11] PHQ-8 CLASS DISTRIBUTION")
print("=" * 70)


class_counts = (
    merged_df["PHQ8_Binary"]
    .value_counts()
    .sort_index()
)


total = len(merged_df)


for label, count in class_counts.items():

    percentage = (
        count / total * 100
    )

    if label == 0:
        class_name = "Non-depressed"
    else:
        class_name = "Depressed"

    print(
        f"{label} = {class_name}: "
        f"{count} participants "
        f"({percentage:.2f}%)"
    )


# ============================================================
# 19. KEEP ONLY REQUIRED COLUMNS
# ============================================================

print("\n" + "=" * 70)
print("[STEP 12] Creating final training dataframe")
print("=" * 70)


desired_columns = [
    "Participant_ID",
    "Clean_Text",
    "Avg_Word_Count",
    "Avg_Pause_Duration",
    "Sentiment_Score",
    "PHQ8_Binary",
    "PHQ8_Score",
    "Text_Word_Count",
    "Text_Character_Count"
]


final_columns = [
    column
    for column in desired_columns
    if column in merged_df.columns
]


final_df = merged_df[
    final_columns
].copy()


# Sort by Participant ID
final_df = final_df.sort_values(
    by="Participant_ID"
).reset_index(drop=True)


# ============================================================
# 20. CHECK MISSING VALUES
# ============================================================

print("\nMissing values:")

print(
    final_df.isnull().sum()
)


# ============================================================
# 21. SAVE FINAL DATASET
# ============================================================

final_df.to_csv(
    OUTPUT_PATH,
    index=False
)


print("\n" + "=" * 70)
print("STEP 1 COMPLETED SUCCESSFULLY")
print("=" * 70)


print(
    f"\nFinal dataset rows: "
    f"{len(final_df)}"
)

print(
    f"Final dataset columns: "
    f"{len(final_df.columns)}"
)

print(
    f"\nSaved file:\n"
    f"{OUTPUT_PATH}"
)


print("\nFinal columns:")

for column in final_df.columns:

    print(
        f"  - {column}"
    )


# ============================================================
# 22. SHOW SAMPLE
# ============================================================

print("\n" + "=" * 70)
print("SAMPLE OF FINAL DATASET")
print("=" * 70)

print(
    final_df[
        [
            "Participant_ID",
            "PHQ8_Binary",
            "PHQ8_Score",
            "Text_Word_Count"
        ]
    ].head(10).to_string(index=False)
)


print("\nDone.")