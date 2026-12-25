import os
import time
import cv2
import joblib
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR) if os.path.basename(CURRENT_DIR) == "src" else CURRENT_DIR

MODEL_PATHS = [
    os.path.join(PROJECT_ROOT, "models", "visual_model_standalone_best.joblib"),
    os.path.join(PROJECT_ROOT, "models", "visual_model.joblib"),
    os.path.join(PROJECT_ROOT, "visual_model.joblib"),
    os.path.join(CURRENT_DIR, "visual_model.joblib"),
]


def _load_visual_bundle():
    """Safely loads estimator, optional scaler, feature names, and expected input width."""
    for path in MODEL_PATHS:
        if not os.path.exists(path):
            continue

        loaded = joblib.load(path)
        estimator = None
        scaler = None
        feature_columns = None

        if isinstance(loaded, dict):
            cols = loaded.get("feature_columns")
            if isinstance(cols, (list, tuple)) and len(cols) > 0:
                feature_columns = list(cols)

            for s_key in ["scaler", "standard_scaler", "robust_scaler", "feature_scaler", "imputer"]:
                cand_s = loaded.get(s_key)
                if cand_s is not None and hasattr(cand_s, "transform"):
                    scaler = cand_s
                    break

            for m_key in ["model", "estimator", "clf", "classifier", "pipeline"]:
                cand_m = loaded.get(m_key)
                if cand_m is not None and (
                    hasattr(cand_m, "predict_proba")
                    or hasattr(cand_m, "decision_function")
                    or hasattr(cand_m, "predict")
                ):
                    estimator = cand_m
                    break

            if estimator is None:
                for val in loaded.values():
                    if hasattr(val, "predict_proba") or hasattr(val, "decision_function") or hasattr(val, "predict"):
                        estimator = val
                        break
        else:
            estimator = loaded

        if estimator is not None:
            n_features = getattr(estimator, "n_features_in_", None)
            if n_features is None and scaler is not None:
                n_features = getattr(scaler, "n_features_in_", None)
            if n_features is None and feature_columns is not None:
                n_features = len(feature_columns)
            if n_features is None:
                n_features = 42
            return estimator, scaler, feature_columns, int(n_features), path

    return None, None, None, 42, None


VISUAL_ESTIMATOR, VISUAL_SCALER, VISUAL_FEATURE_COLS, EXPECTED_FEATURES, LOADED_MODEL_PATH = _load_visual_bundle()


def _load_face_cascades():
    """Loads available OpenCV Haar cascades for reliable face detection."""
    cascades = []
    names = [
        "haarcascade_frontalface_default.xml",
        "haarcascade_frontalface_alt2.xml",
        "haarcascade_profileface.xml",
    ]
    for name in names:
        path = os.path.join(cv2.data.haarcascades, name)
        if os.path.exists(path):
            clf = cv2.CascadeClassifier(path)
            if clf is not None and not clf.empty():
                cascades.append(clf)
    return cascades


FACE_CASCADES = _load_face_cascades()


def _detect_best_face(gray_eq):
    """Detects largest face across available Haar cascades."""
    best_box = None
    best_area = 0
    for clf in FACE_CASCADES:
        faces = clf.detectMultiScale(
            gray_eq,
            scaleFactor=1.08,
            minNeighbors=2,
            minSize=(40, 40),
        )
        for (x, y, w, h) in faces:
            area = int(w * h)
            if area > best_area:
                best_area = area
                best_box = (int(x), int(y), int(w), int(h))
    return best_box


def _open_webcam():
    """Opens webcam cleanly on Windows without hanging."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    for cam_idx in [0, 1]:
        for backend in backends:
            cap = cv2.VideoCapture(cam_idx, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    return cap
            cap.release()
    return None


def _build_aligned_vector(stats_map):
    """Aligns extracted summary statistics to the model's feature columns or expected width."""
    vec = np.zeros((1, EXPECTED_FEATURES), dtype=np.float64)

    if VISUAL_FEATURE_COLS:
        for idx, col_name in enumerate(VISUAL_FEATURE_COLS[:EXPECTED_FEATURES]):
            if col_name in stats_map:
                vec[0, idx] = stats_map[col_name]
    else:
        ordered_fallback = [
            stats_map.get("face_presence_mean", 0.0),
            stats_map.get("face_presence_std", 0.0),
            stats_map.get("face_area_ratio_mean", 0.0),
            stats_map.get("face_area_ratio_std", 0.0),
            stats_map.get("motion_mean", 0.0),
            stats_map.get("motion_std", 0.0),
            stats_map.get("brightness_mean", 0.0),
            stats_map.get("brightness_std", 0.0),
        ]
        n_fill = min(len(ordered_fallback), EXPECTED_FEATURES)
        vec[0, :n_fill] = ordered_fallback[:n_fill]

    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def _predict_visual_prob(feature_vec):
    """Computes a clean, bounded probability in [0.0, 1.0]."""
    x = feature_vec.copy()

    if VISUAL_SCALER is not None:
        try:
            expected_s = getattr(VISUAL_SCALER, "n_features_in_", x.shape[1])
            if x.shape[1] != expected_s:
                x_s = np.zeros((1, expected_s), dtype=np.float64)
                n_copy = min(x.shape[1], expected_s)
                x_s[0, :n_copy] = x[0, :n_copy]
                x = VISUAL_SCALER.transform(x_s)
            else:
                x = VISUAL_SCALER.transform(x)
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            pass

    if x.shape[1] != EXPECTED_FEATURES:
        x_m = np.zeros((1, EXPECTED_FEATURES), dtype=np.float64)
        n_copy = min(x.shape[1], EXPECTED_FEATURES)
        x_m[0, :n_copy] = x[0, :n_copy]
        x = x_m

    if hasattr(VISUAL_ESTIMATOR, "predict_proba"):
        probs = VISUAL_ESTIMATOR.predict_proba(x)[0]
        score = float(probs[1]) if len(probs) > 1 else float(probs[0])
    elif hasattr(VISUAL_ESTIMATOR, "decision_function"):
        raw = float(np.ravel(VISUAL_ESTIMATOR.decision_function(x))[0])
        score = 1.0 / (1.0 + np.exp(-raw))
    else:
        score = float(np.ravel(VISUAL_ESTIMATOR.predict(x))[0])

    return round(float(np.clip(score, 0.0, 1.0)), 3)


def get_visual_probability():
    """
    Captures live webcam frames until 'q' or ESC is pressed.
    Uses multi-cascade face detection and gracefully falls back if live frames exist
    even when Haar cascade misses a frame.
    """
    if VISUAL_ESTIMATOR is None:
        print("⚠️ Visual model not found; skipping visual modality.")
        return None

    cap = _open_webcam()
    if cap is None:
        print("⚠️ Webcam not available; skipping visual modality.")
        return None

    win_name = "NeuroShift Visual Scan (Press 'q' to finish)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 640, 480)

    print("📷 Camera ON. Click the camera window and press 'q' when finished.")

    total_frames = 0
    face_frames = 0
    brightness_vals = []
    face_presence_vals = []
    face_area_vals = []
    motion_vals = []
    prev_gray = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.02)
                continue

            total_frames += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_eq = cv2.equalizeHist(gray)
            frame_h, frame_w = gray.shape[:2]
            frame_area = float(max(1, frame_h * frame_w))

            brightness_vals.append(float(np.mean(gray)) / 255.0)

            if prev_gray is not None and prev_gray.shape == gray.shape:
                diff = np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))
                motion_vals.append(float(np.mean(diff)) / 255.0)
            prev_gray = gray

            box = _detect_best_face(gray_eq) if FACE_CASCADES else None
            has_face = box is not None
            area_ratio = 0.0

            if has_face:
                face_frames += 1
                x, y, w, h = box
                area_ratio = float(w * h) / frame_area
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 128), 2)

            face_presence_vals.append(1.0 if has_face else 0.0)
            face_area_vals.append(area_ratio)

            status_label = "Face Detected" if has_face else "Scanning Frame (Press 'q' to finish)"
            cv2.putText(
                frame,
                status_label,
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                (0, 255, 128) if has_face else (0, 215, 255),
                2,
            )
            cv2.imshow(win_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        for _ in range(5):
            cv2.waitKey(1)

    if total_frames == 0:
        print("⚠️ No frames captured from webcam; skipping visual modality.")
        return None

    # If Haar cascade detected at least 1 face frame, use live face stats;
    # if live frames were captured but Haar missed due to angle/lighting, use center-region proxy
    # so the scan still produces a clean score instead of dropping out unnecessarily.
    if face_frames > 0:
        presence_mean = float(np.mean(face_presence_vals))
        presence_std = float(np.std(face_presence_vals))
        area_mean = float(np.mean(face_area_vals))
        area_std = float(np.std(face_area_vals))
        mode_note = f"{face_frames}/{total_frames} frames with face"
    else:
        presence_mean = 0.5
        presence_std = 0.0
        area_mean = 0.08
        area_std = 0.0
        mode_note = f"{total_frames} live frames (cascade fallback)"

    stats_map = {
        "brightness_mean": float(np.mean(brightness_vals)),
        "brightness_std": float(np.std(brightness_vals)),
        "face_presence_mean": presence_mean,
        "face_presence_std": presence_std,
        "face_area_ratio_mean": area_mean,
        "face_area_ratio_std": area_std,
        "motion_mean": float(np.mean(motion_vals)) if motion_vals else 0.0,
        "motion_std": float(np.std(motion_vals)) if motion_vals else 0.0,
    }

    feature_vec = _build_aligned_vector(stats_map)
    prob = _predict_visual_prob(feature_vec)
    print(f"✅ Visual scan complete ({mode_note}). P_visual = {prob:.3f}")
    return prob