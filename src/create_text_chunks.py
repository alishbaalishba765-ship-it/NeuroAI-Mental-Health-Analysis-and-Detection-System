import os
import pandas as pd
from transformers import BertTokenizer


# ============================================================
# NEUROSHIFT - STEP 3
# Create BERT Chunks from DAIC-WOZ Transcripts
# ============================================================

print("\n" + "=" * 80)
print("NEUROSHIFT - DAIC-WOZ BERT CHUNK CREATION")
print("=" * 80)


# ============================================================
# 1. PATHS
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
    "text_training_clean.csv"
)

OUTPUT_PATH = os.path.join(
    FEATURES_DIR,
    "text_chunks.csv"
)


# ============================================================
# 2. BERT SETTINGS
# ============================================================

MODEL_NAME = "bert-base-uncased"

# We use 384 rather than 512 so that we leave room for
# special BERT tokens such as [CLS] and [SEP].
CHUNK_SIZE = 384

# Overlap preserves context between neighboring chunks.
OVERLAP = 64


# ============================================================
# 3. LOAD TOKENIZER
# ============================================================

print("\n[STEP 1] Loading BERT tokenizer...")

tokenizer = BertTokenizer.from_pretrained(
    MODEL_NAME
)

print(
    f"[OK] Tokenizer loaded: {MODEL_NAME}"
)


# ============================================================
# 4. LOAD DATASET
# ============================================================

print("\n" + "=" * 80)
print("[STEP 2] Loading training dataset")
print("=" * 80)

if not os.path.exists(INPUT_PATH):

    raise FileNotFoundError(
        f"\nCould not find:\n{INPUT_PATH}"
    )


df = pd.read_csv(
    INPUT_PATH
)

print(
    f"\nParticipants loaded: {len(df)}"
)

print(
    f"Average words: "
    f"{df['Text_Word_Count'].mean():.2f}"
)

print(
    f"Maximum words: "
    f"{df['Text_Word_Count'].max()}"
)


# ============================================================
# 5. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Participant_ID",
    "Clean_Text",
    "PHQ8_Binary",
    "PHQ8_Score"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )


# ============================================================
# 6. CHUNK FUNCTION
# ============================================================

def create_chunks(text):

    """
    Tokenize one participant transcript and divide it into
    overlapping chunks.

    Example:

        tokens:
        [------------------------------]

        chunk 1:
        [============]

        chunk 2:
               [============]

        chunk 3:
                      [============]

    """

    # Tokenize without special tokens.
    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    total_tokens = len(token_ids)

    # If transcript is shorter than chunk size
    if total_tokens <= CHUNK_SIZE:

        return [text]

    chunks = []

    step = CHUNK_SIZE - OVERLAP

    start = 0

    while start < total_tokens:

        end = min(
            start + CHUNK_SIZE,
            total_tokens
        )

        chunk_token_ids = token_ids[
            start:end
        ]

        chunk_text = tokenizer.decode(
            chunk_token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )

        chunks.append(
            chunk_text.strip()
        )

        # Stop when we reach the end.
        if end >= total_tokens:
            break

        start += step

    return chunks


# ============================================================
# 7. CREATE CHUNKS FOR EVERY PARTICIPANT
# ============================================================

print("\n" + "=" * 80)
print("[STEP 3] Creating transcript chunks")
print("=" * 80)

chunk_records = []

total_chunks = 0

for index, row in df.iterrows():

    participant_id = row[
        "Participant_ID"
    ]

    text = str(
        row["Clean_Text"]
    )

    label = int(
        row["PHQ8_Binary"]
    )

    phq_score = float(
        row["PHQ8_Score"]
    )

    chunks = create_chunks(
        text
    )

    total_chunks += len(chunks)

    for chunk_number, chunk_text in enumerate(
        chunks
    ):

        chunk_records.append(
            {
                "Participant_ID": participant_id,

                "Chunk_ID": chunk_number,

                "Chunk_Text": chunk_text,

                "PHQ8_Binary": label,

                "PHQ8_Score": phq_score,

                "Total_Chunks": len(chunks)
            }
        )


# ============================================================
# 8. CREATE CHUNK DATAFRAME
# ============================================================

chunks_df = pd.DataFrame(
    chunk_records
)


# ============================================================
# 9. CALCULATE CHUNK LENGTHS
# ============================================================

chunks_df["Chunk_Word_Count"] = (
    chunks_df["Chunk_Text"]
    .str.split()
    .str.len()
)


chunks_df["Chunk_Character_Count"] = (
    chunks_df["Chunk_Text"]
    .str.len()
)


# ============================================================
# 10. SAVE
# ============================================================

chunks_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# 11. REPORT
# ============================================================

print("\n" + "=" * 80)
print("CHUNKING RESULTS")
print("=" * 80)

print(
    f"\nParticipants: {len(df)}"
)

print(
    f"Total chunks: {len(chunks_df)}"
)

print(
    f"Average chunks per participant: "
    f"{len(chunks_df) / len(df):.2f}"
)

print(
    f"Average words per chunk: "
    f"{chunks_df['Chunk_Word_Count'].mean():.2f}"
)

print(
    f"Minimum words in chunk: "
    f"{chunks_df['Chunk_Word_Count'].min()}"
)

print(
    f"Maximum words in chunk: "
    f"{chunks_df['Chunk_Word_Count'].max()}"
)


# ============================================================
# 12. CHUNKS PER PARTICIPANT
# ============================================================

chunks_per_participant = (
    chunks_df
    .groupby("Participant_ID")
    .size()
)


print(
    f"\nMinimum chunks for one participant: "
    f"{chunks_per_participant.min()}"
)

print(
    f"Maximum chunks for one participant: "
    f"{chunks_per_participant.max()}"
)


# ============================================================
# 13. CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 80)
print("PARTICIPANT-LEVEL CLASS DISTRIBUTION")
print("=" * 80)

participant_labels = (
    df[
        [
            "Participant_ID",
            "PHQ8_Binary"
        ]
    ]
    .drop_duplicates()
)


class_counts = (
    participant_labels[
        "PHQ8_Binary"
    ]
    .value_counts()
    .sort_index()
)


for label, count in class_counts.items():

    percentage = (
        count / len(participant_labels)
    ) * 100

    if label == 0:
        name = "Non-depressed"
    else:
        name = "Depressed"

    print(
        f"{label} = {name}: "
        f"{count} participants "
        f"({percentage:.2f}%)"
    )


# ============================================================
# 14. SHOW EXAMPLE
# ============================================================

print("\n" + "=" * 80)
print("EXAMPLE CHUNKS")
print("=" * 80)


example_id = df.iloc[0]["Participant_ID"]

example_chunks = chunks_df[
    chunks_df["Participant_ID"] == example_id
]


for _, row in example_chunks.head(2).iterrows():

    print(
        f"\nParticipant: "
        f"{row['Participant_ID']}"
    )

    print(
        f"Chunk: "
        f"{row['Chunk_ID'] + 1}/"
        f"{row['Total_Chunks']}"
    )

    print(
        f"Words: "
        f"{row['Chunk_Word_Count']}"
    )

    print("\nText preview:")

    print(
        row["Chunk_Text"][:500]
    )

    print("\n" + "-" * 60)


# ============================================================
# 15. FINISHED
# ============================================================

print("\n" + "=" * 80)
print("STEP 3 COMPLETED SUCCESSFULLY")
print("=" * 80)

print(
    f"\nSaved file:\n{OUTPUT_PATH}"
)

print("\nNext step:")
print(
    "Use participant-level stratified cross-validation "
    "while training BERT."
)