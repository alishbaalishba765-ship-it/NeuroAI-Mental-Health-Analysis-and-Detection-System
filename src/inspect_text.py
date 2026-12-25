import os
import pandas as pd


# ============================================================
# NEUROSHIFT - STEP 2
# Inspect DAIC-WOZ Raw Text
# ============================================================

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)

TEXT_PATH = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "extracted_features",
    "text_training_clean.csv"
)


print("=" * 80)
print("NEUROSHIFT - RAW TEXT INSPECTION")
print("=" * 80)

print(f"\nLoading:\n{TEXT_PATH}")

df = pd.read_csv(TEXT_PATH)

print(f"\nTotal participants: {len(df)}")

print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# SELECT ONE NON-DEPRESSED AND ONE DEPRESSED PARTICIPANT
# ============================================================

non_depressed = df[
    df["PHQ8_Binary"] == 0
]

depressed = df[
    df["PHQ8_Binary"] == 1
]


# ============================================================
# FUNCTION TO DISPLAY TEXT
# ============================================================

def show_participant(row, title):

    print("\n")
    print("=" * 80)
    print(title)
    print("=" * 80)

    print(
        f"Participant ID: {row['Participant_ID']}"
    )

    print(
        f"PHQ8 Binary: {row['PHQ8_Binary']}"
    )

    print(
        f"PHQ8 Score: {row['PHQ8_Score']}"
    )

    print(
        f"Word count: {row['Text_Word_Count']}"
    )

    print("\n--- FIRST 3000 CHARACTERS ---\n")

    text = str(row["Clean_Text"])

    print(text[:3000])

    print("\n--- END OF SAMPLE ---")


# ============================================================
# SHOW ONE NON-DEPRESSED PARTICIPANT
# ============================================================

if len(non_depressed) > 0:

    show_participant(
        non_depressed.iloc[0],
        "NON-DEPRESSED PARTICIPANT"
    )


# ============================================================
# SHOW ONE DEPRESSED PARTICIPANT
# ============================================================

if len(depressed) > 0:

    show_participant(
        depressed.iloc[0],
        "DEPRESSED PARTICIPANT"
    )


# ============================================================
# SEARCH FOR SPEAKER INDICATORS
# ============================================================

print("\n")
print("=" * 80)
print("CHECKING SPEAKER INDICATORS")
print("=" * 80)


speaker_patterns = [
    "participant:",
    "interviewer:",
    "ellie:",
    "doctor:",
    "subject:",
    "patient:",
    "agent:",
    "human:",
]


for pattern in speaker_patterns:

    count = df["Clean_Text"].str.contains(
        pattern,
        case=False,
        regex=False,
        na=False
    ).sum()

    print(
        f"{pattern:20s} -> {count} participants"
    )


print("\nInspection complete.")