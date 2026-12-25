import os
import pandas as pd

def merge_features_with_labels(features_csv, labels_csv, output_master_csv):
    """
    Merges extracted text features with ground truth classification labels 
    to compile a unified dataset ready for training.
    """
    if not os.path.exists(features_csv):
        print(f"[ERROR] Features file not found at: {features_csv}")
        return
        
    if not os.path.exists(labels_csv):
        print(f"[ERROR] Ground truth labels file not found at: {labels_csv}")
        print("Please place 'train_split_Depression_AVEC2017.csv' inside dataset/data/")
        return

    print("[INFO] Loading extracted text features...")
    features_df = pd.read_csv(features_csv)
    
    print("[INFO] Loading ground truth classification splits...")
    labels_df = pd.read_csv(labels_csv)

    # Standardize column types and header spacing to ensure seamless join matches
    features_df['Participant_ID'] = features_df['Participant_ID'].astype(int)
    
    # Check for correct column naming patterns in the official AVEC split metadata
    if 'participant_id' in labels_df.columns:
        labels_df.rename(columns={'participant_id': 'Participant_ID'}, inplace=True)
    labels_df['Participant_ID'] = labels_df['Participant_ID'].astype(int)

    print(f"[PROCESSING] Merging tables on shared structural key: Participant_ID...")
    # Perform inner join matching features directly to their target labels
    master_df = pd.merge(features_df, labels_df, on='Participant_ID', how='inner')

    # Export unified structured dataset matrix
    os.makedirs(os.path.dirname(output_master_csv), exist_ok=True)
    master_df.to_csv(output_master_csv, index=False)
    
    print(f"\n✅ MASTER DATASET PREPARED: Combined matrix saved to {output_master_csv}")
    print(f"Total structured rows verified: {len(master_df)}")
    print("--- Snapshot Preview ---")
    print(master_df.head())

if __name__ == "__main__":
    FEATURES_PATH = "dataset/extracted_features/text_features.csv"
    
    # If your file name is different (e.g., dev_split...), update this path string below:
    LABELS_PATH = "dataset/data/train_split_Depression_AVEC2017.csv"
    
    MASTER_OUTPUT = "dataset/extracted_features/master_training_set.csv"

    print("[START] Initializing Feature-Label Merging Pipeline...")
    merge_features_with_labels(FEATURES_PATH, LABELS_PATH, MASTER_OUTPUT)# NeuroShift Project File
