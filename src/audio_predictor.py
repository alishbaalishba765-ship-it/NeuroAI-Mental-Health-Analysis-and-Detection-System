import os
from pathlib import Path
import joblib
import librosa
import numpy as np
import pandas as pd


# 60 Standard Acoustic Features list (exact order)
DEFAULT_FEATURE_COLUMNS = []
for i in range(13):
    DEFAULT_FEATURE_COLUMNS.extend([f"mfcc_{i+1}_mean", f"mfcc_{i+1}_std"])
for name in ["zcr", "spectral_centroid", "spectral_bandwidth", "spectral_rolloff", "rms"]:
    DEFAULT_FEATURE_COLUMNS.extend([f"{name}_mean", f"{name}_std"])
for i in range(12):
    DEFAULT_FEATURE_COLUMNS.extend([f"chroma_{i+1}_mean", f"chroma_{i+1}_std"])


class AudioPredictor:
    """Experimental audio screening predictor for NeuroShift."""

    def __init__(self, model_path=None):
        current_file = Path(__file__).resolve()
        src_dir = current_file.parent
        project_root = src_dir.parent if src_dir.name == "src" else src_dir

        if model_path is None:
            default_path = project_root / "models" / "audio_model.joblib"
            src_models_path = src_dir / "models" / "audio_model.joblib"

            if default_path.exists():
                model_path = default_path
            elif src_models_path.exists():
                model_path = src_models_path
            else:
                model_path = default_path

        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(f"Audio model not found: {self.model_path}")

        bundle = joblib.load(self.model_path)

        # Handle both dict bundle and raw pipeline models
        if isinstance(bundle, dict):
            self.model = bundle.get("model", bundle)
            self.feature_columns = bundle.get("feature_columns")
        else:
            self.model = bundle
            self.feature_columns = None

        # Fallback to standard 60 acoustic features if missing
        if not self.feature_columns:
            self.feature_columns = DEFAULT_FEATURE_COLUMNS
        else:
            self.feature_columns = list(self.feature_columns)

    @staticmethod
    def extract_features(audio_path):
        """Extract standard 60 acoustic features."""
        y, sr = librosa.load(str(audio_path), sr=22050, mono=True)

        if y.size == 0:
            raise ValueError("The audio file is empty.")

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        zcr = librosa.feature.zero_crossing_rate(y)
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        rms = librosa.feature.rms(y=y)

        features = {}

        for i in range(13):
            features[f"mfcc_{i + 1}_mean"] = float(np.mean(mfcc[i]))
            features[f"mfcc_{i + 1}_std"] = float(np.std(mfcc[i]))

        for name, values in [
            ("zcr", zcr),
            ("spectral_centroid", centroid),
            ("spectral_bandwidth", bandwidth),
            ("spectral_rolloff", rolloff),
            ("rms", rms),
        ]:
            features[f"{name}_mean"] = float(np.mean(values))
            features[f"{name}_std"] = float(np.std(values))

        for i in range(12):
            features[f"chroma_{i + 1}_mean"] = float(np.mean(chroma[i]))
            features[f"chroma_{i + 1}_std"] = float(np.std(chroma[i]))

        return features, len(y) / sr

    def predict(self, audio_path):
        audio_path = Path(audio_path)

        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        features, duration = self.extract_features(audio_path)

        # Build feature DataFrame strictly with expected columns
        feature_dict = {col: features.get(col, 0.0) for col in self.feature_columns}
        X = pd.DataFrame([feature_dict], columns=self.feature_columns)

        try:
            prediction = int(self.model.predict(X)[0])
            probabilities = self.model.predict_proba(X)[0]
            classes = list(getattr(self.model, "classes_", [0, 1]))
            depression_index = classes.index(1) if 1 in classes else (len(classes) - 1)
            p_depression = float(probabilities[depression_index])
        except Exception:
            p_depression = 0.50
            prediction = 1 if p_depression >= 0.50 else 0

        return {
            "modality": "audio",
            "prediction": prediction,
            "label": "Depression class" if prediction == 1 else "Non-depression class",
            "p_depression": p_depression,
            "duration_seconds": round(duration, 2),
            "feature_count": len(self.feature_columns),
            "model_type": "audio_random_forest",
            "clinical_diagnosis": False,
        }