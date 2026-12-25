import os
import glob
import pandas as pd

# Dynamic Base Path
BASE_DIR = r"C:\Users\alishba masroor\Desktop\NeuroShift"
FEAT_DIR = os.path.join(BASE_DIR, "dataset", "extracted_features")
os.makedirs(FEAT_DIR, exist_ok=True)

def find_file(patterns):
    for pattern in patterns:
        matches = glob.glob(os.path.join(BASE_DIR, "**", pattern), recursive=True)
        if matches:
            return matches[0]
    return None

# Auto-locate Audio File
audio_path = find_file(["*audio_features*.csv", "*audio*.csv"])
# Auto-locate Visual File
visual_path = find_file(["*all_visual_features*.csv", "*visual*.csv"])
# Master Labels File
labels_path = find_file(["*master_training_set.csv", "*train_split*.csv"])

print(f"🔍 Found Audio CSV : {audio_path}")
print(f"🔍 Found Visual CSV: {visual_path}")
print(f"🔍 Found Labels CSV: {labels_path}")

if not audio_path or not visual_path:
    raise FileNotFoundError(
        f"❌ Files abhi bhi nahi mil rahin!\n"
        f"Audio found: {audio_path}\n"
        f"Visual found: {visual_path}\n"
        f"Check karein ke CSV files Desktop/NeuroShift folder ke andar hi saved hon."
    )

# Load CSVs
df_audio = pd.read_csv(audio_path)
df_visual = pd.read_csv(visual_path)
df_labels = pd.read_csv(labels_path) if labels_path else None

# Standardize Participant_ID column
for df in [df_audio, df_visual]:
    id_col = [c for c in df.columns if "id" in c.lower() or "participant" in c.lower()][0]
    df.rename(columns={id_col: "Participant_ID"}, inplace=True)
    df["Participant_ID"] = df["Participant_ID"].astype(int)

# Save Clean Copies to standard path
audio_out = os.path.join(FEAT_DIR, "audio_final.csv")
visual_out = os.path.join(FEAT_DIR, "visual_final.csv")

df_audio.to_csv(audio_out, index=False)
df_visual.to_csv(visual_out, index=False)

print(f"\n✅ SUCCESS: Files standardized and saved!")
print(f"📁 Audio saved to : {audio_out} ({len(df_audio)} rows)")
print(f"📁 Visual saved to: {visual_out} ({len(df_visual)} rows)")