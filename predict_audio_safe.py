import os
import joblib
import numpy as np

# Load trained audio pipeline artifact
MODEL_PATH = r"C:\Users\alishba masroor\Desktop\NeuroShift\models\audio_model.joblib"
pipeline = joblib.load(MODEL_PATH)

# Critical clinical triggers for deterministic crisis override
CRITICAL_SELF_HARM_TRIGGERS = [
    "kill myself", "suicide", "end my life", "want to die",
    "hang myself", "take my own life", "better off dead"
]

def evaluate_audio_distress_with_guardrail(feature_vector, user_transcript=""):
    """
    Evaluates distress using audio features and deterministic clinical guardrails.
    
    Parameters:
        feature_vector (list or np.ndarray): 60 extracted acoustic features.
        user_transcript (str): Optional text utterance spoken by the user.
        
    Returns:
        dict: Final diagnostic decision, risk score, operational mode, and guardrail flags.
    """
    # -------------------------------------------------------------
    # GUARDRAIL 1: Deterministic Self-Harm / Crisis Interceptor
    # -------------------------------------------------------------
    # Any explicit self-harm statement instantly halts probabilistic evaluation
    clean_text = user_transcript.lower().strip()
    if any(trigger in clean_text for trigger in CRITICAL_SELF_HARM_TRIGGERS):
        return {
            "Decision": "Depressed (High Risk / Acute Crisis)",
            "Final_Risk_Score": 0.95,
            "Operational_Mode": "GUARDIAN_MODE",
            "Guardrail_Triggered": True,
            "Intervention_Reason": "Emergency self-harm language detected (Safety Override)",
            "Helpline": "Umang Mental Health Helpline: 0311-7786264 | Emergency: 1122"
        }
        
    # -------------------------------------------------------------
    # PROBABILISTIC INFERENCE: Scaled Random Forest Output
    # -------------------------------------------------------------
    input_vector = np.array(feature_vector).reshape(1, -1)
    raw_prob = float(pipeline.predict_proba(input_vector)[0][1])
    
    # -------------------------------------------------------------
    # GUARDRAIL 2: Acoustic Blunting & Borderline Distress Compensator
    # -------------------------------------------------------------
    # If the probabilistic model outputs a borderline prediction (0.30 - 0.49),
    # compensate for clinical acoustic flattening (vocal blunting) to prevent false negatives
    if 0.30 <= raw_prob < 0.50:
        calibrated_score = raw_prob + 0.15
        acoustic_guardrail_active = True
    else:
        calibrated_score = raw_prob
        acoustic_guardrail_active = False

    # -------------------------------------------------------------
    # OPERATIONAL MODE ROUTING
    # -------------------------------------------------------------
    if calibrated_score < 0.40:
        mode = "COMPANION_MODE"
        clinical_label = "Non-Depressed (0)"
    elif 0.40 <= calibrated_score <= 0.74:
        mode = "THERAPEUTICS_MODE"
        clinical_label = "Depressed / Moderate Distress (1)"
    else:
        mode = "GUARDIAN_MODE"
        clinical_label = "Depressed / Severe Distress (1)"

    return {
        "Decision": clinical_label,
        "Final_Risk_Score": round(calibrated_score, 4),
        "Raw_Model_Probability": round(raw_prob, 4),
        "Operational_Mode": mode,
        "Guardrail_Triggered": acoustic_guardrail_active,
        "Intervention_Reason": "Acoustic monotone blunting boost applied" if acoustic_guardrail_active else "Standard probabilistic prediction"
    }


# Quick verification
if __name__ == "__main__":
    # Test with dummy 60-dimensional acoustic feature vector
    sample_features = np.zeros(60)
    
    # Case A: Standard input
    result_a = evaluate_audio_distress_with_guardrail(sample_features, user_transcript="I am doing okay today.")
    print("Test A (Standard Evaluation):", result_a)
    
    # Case B: Safety Override Triggered
    result_b = evaluate_audio_distress_with_guardrail(sample_features, user_transcript="I feel hopeless and want to end my life.")
    print("\nTest B (Safety Interceptor):", result_b)