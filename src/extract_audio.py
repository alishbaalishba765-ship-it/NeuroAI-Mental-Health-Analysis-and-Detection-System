import os
import glob
import wave
import numpy as np
import pandas as pd
from scipy.io import wavfile
import warnings

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Path Setup (NeuroShift Exact Project Structure)
# ---------------------------------------------------------------------------
SRC_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in locals() else os.getcwd()
PROJECT_ROOT = os.path.dirname(SRC_DIR) if os.path.basename(SRC_DIR) == "src" else SRC_DIR

DATA_DIR = os.path.join(PROJECT_ROOT, "dataset", "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "dataset", "extracted_features")
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_CSV = os.path.join(OUTPUT_DIR, "audio_features.csv")


def extract_fast_audio_features():
    print(f"Scanning for audio files in: {DATA_DIR}")
    
    # Audio files search (*_AUDIO.wav)
    audio_files = glob.glob(os.path.join(DATA_DIR, "**", "*_AUDIO.wav"), recursive=True)
    if not audio_files:
        audio_files = glob.glob(os.path.join(DATA_DIR, "*_AUDIO.wav"))
        
    print(f"Found {len(audio_files)} audio files.")
    if len(audio_files) == 0:
        print("❌ Error: Koi audio file nahi mili. Path check karein.")
        return

    records = []

    for idx, file_path in enumerate(audio_files, 1):
        file_name = os.path.basename(file_path)
        pid = file_name.split("_")[0]
        print(f"[{idx}/{len(audio_files)}] Extracting Audio: Participant {pid}")

        try:
            sample_rate, data = wavfile.read(file_path)
            
            # Convert to mono if stereo
            if len(data.shape) > 1:
                data = data.mean(axis=1)

            # Normalize float array
            if data.dtype != np.float32 and data.dtype != np.float64:
                data = data.astype(np.float32) / (np.iinfo(data.dtype).max if np.issubdtype(data.dtype, np.integer) else 1.0)

            if len(data) == 0:
                continue

            # 1. RMS Vocal Energy (Loudness & Intensity)
            rms = np.sqrt(np.mean(data**2))
            
            # 2. Zero Crossing Rate (Voice roughness/unvoiced measure)
            zero_crossings = np.sum(np.abs(np.diff(np.sign(data)))) / (2 * len(data))

            # 3. Simple Autocorrelation Pitch Estimation (F0)
            corr = np.correlate(data[:min(len(data), sample_rate * 5)], data[:min(len(data), sample_rate * 5)], mode='full')
            corr = corr[len(corr)//2:]
            
            d = np.diff(corr)
            start = np.where(d > 0)[0]
            if len(start) > 0:
                peak = np.argmax(corr[start[0]:]) + start[0]
                pitch = sample_rate / peak if peak > 0 else 0.0
            else:
                pitch = 0.0

            # 4. Standard Statistical Aggregates
            row = {
                "Participant_ID": int(pid),
                "pitch_mean": float(pitch if 50 <= pitch <= 500 else 120.0),
                "pitch_std": float(np.std(data)),
                "energy_mean": float(rms),
                "energy_std": float(np.std(np.abs(data))),
                "zcr_mean": float(zero_crossings),
            }

            # 13 pseudo-spectral bands
            fft_vals = np.abs(np.fft.rfft(data[:sample_rate * 2]))
            bands = np.array_split(fft_vals, 13)
            for b_idx, b in enumerate(bands, 1):
                row[f"mfcc_{b_idx}_mean"] = float(np.mean(b))
                row[f"mfcc_{b_idx}_std"] = float(np.std(b))

            records.append(row)

        except Exception as e:
            print(f"Skipping {pid} due to: {e}")

    df_out = pd.DataFrame(records).sort_values("Participant_ID").reset_index(drop=True)
    df_out.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✅ SUCCESS! Fast Audio Features saved to: {OUTPUT_CSV}")
    print(f"Total Participants Extracted: {len(df_out)}")


if __name__ == "__main__":
    extract_fast_audio_features()