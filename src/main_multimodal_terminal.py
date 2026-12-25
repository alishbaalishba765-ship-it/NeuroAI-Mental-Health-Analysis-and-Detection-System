"""
Project: NeuroShift - Multimodal Interactive Clinical Terminal Runner
Module: src/main_multimodal_terminal.py

Integrated Features:
1. Dynamic Audio Capture (Press ENTER to stop, no fixed time limits)
2. Safe Speech-to-Text (STT) Transcription Pipeline
3. Live Acoustic Feature Screening (P_audio via AudioPredictor)
4. Full Integration with cbt_engine.py (Developer/Patient Mode & Language Choice)
5. Robust Error & Noise Handling
"""

import os
import sys
import queue
from pathlib import Path
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write
import warnings

# Suppress sklearn/numpy unnecessary warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Dynamic Paths Injection
CURRENT_FILE = Path(__file__).resolve()
SRC_DIR = CURRENT_FILE.parent
PROJECT_ROOT = SRC_DIR.parent if SRC_DIR.name == "src" else SRC_DIR

for p in [PROJECT_ROOT, PROJECT_ROOT / "src", SRC_DIR]:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from cbt_engine import NeuroShiftInteractiveEngine
from audio_predictor import AudioPredictor

# Resilient Speech-to-Text Import
try:
    import speech_recognition as sr
    HAS_SR = True
except ModuleNotFoundError:
    HAS_SR = False

SAMPLE_RATE = 16000
TEMP_AUDIO = PROJECT_ROOT / "temp_user_speech.wav"


def record_audio_dynamic():
    """
    Records audio continuously via non-blocking stream until user hits ENTER.
    Removes fixed duration restriction completely.
    """
    q = queue.Queue()

    def audio_callback(indata, frames, time_info, status):
        q.put(indata.copy())

    print("\n" + "=" * 60)
    print("🎙️ [LIVE RECORDING STARTED]")
    print("Aap microphone par bolna shuru karein...")
    print("Jab baat mukammal ho jaye, toh keyboard par ENTER dabayein.")
    print("=" * 60)

    try:
        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            callback=audio_callback
        )
        with stream:
            input()  # Pauses execution until ENTER is pressed

        chunks = []
        while not q.empty():
            chunks.append(q.get())

        if not chunks:
            print("⚠️ No audio data captured.")
            return None

        audio_data = np.concatenate(chunks, axis=0)

        # Minimum duration guardrail (~0.8 second)
        if len(audio_data) < int(SAMPLE_RATE * 0.8):
            print("⚠️ Recording too short. Please speak at least a few words.")
            return None

        write(str(TEMP_AUDIO), SAMPLE_RATE, audio_data)
        print("⏹️ [RECORDING FINISHED] Audio processed cleanly.")
        return TEMP_AUDIO

    except Exception as e:
        print(f"⚠️ Recording Error: {e}")
        return None


def transcribe_audio(audio_path):
    """Converts recorded user voice into text automatically."""
    if not HAS_SR:
        return ""

    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(str(audio_path)) as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.3)
            audio = recognizer.record(source)
            text = recognizer.recognize_google(audio)
            return text
    except sr.UnknownValueError:
        return ""
    except Exception:
        return ""


def main():
    print("=" * 70)
    print("🧠 NEUROSHIFT MULTIMODAL INTERACTIVE CLINICAL TERMINAL")
    print("=" * 70)

    # 1. Execution Mode Harness
    print("\nSelect Execution Mode:")
    print("  [1] Developer Mode   (Clean testing, resets stale state)")
    print("  [2] Real Patient Mode (Same-day return follow-up via memory)")
    m_choice = input("Enter Choice (1 or 2, default is 1): ").strip()
    is_patient = (m_choice == "2")

    # 2. Language Preference Selector
    print("\nSelect Interaction Language:")
    print("  [1] English (Default)")
    print("  [2] Roman Urdu")
    l_choice = input("Enter Choice (1 or 2, default is 1): ").strip()
    user_lang = "ur" if l_choice == "2" else "en"

    # Initialize Engine & Acoustic Predictor
    engine = NeuroShiftInteractiveEngine(dev_mode=not is_patient, user_lang=user_lang)
    audio_pred = AudioPredictor()
    print("\n✅ All Multimodal Models, Gatekeeper, & CBT Engine Loaded.")

    # Cross-session check for returning patient
    if is_patient:
        greet = engine.check_same_day_task_status()
        if greet:
            print(f"\n🤖 NeuroShift [Task Follow-Up]:\n{greet}\n")

    while True:
        try:
            print("\n" + "-" * 60)
            print("Select Input Mode:")
            print("  [1] Voice Mode (Speak into Mic & Press Enter to Stop)")
            print("  [2] Text Only  (Type via Keyboard)")
            print("  [3] Exit Session")
            print("-" * 60)

            mode_input = input("Enter choice (1, 2, or 3, default is 1): ").strip()

            if mode_input in ["3", "exit", "quit", "q"]:
                print("\nSession ended. Take gentle care of yourself!")
                break

            user_text = ""
            p_audio = None

            # ----------------------------------------------------
            # MODE 1: DYNAMIC VOICE INTERACTION
            # ----------------------------------------------------
            if mode_input != "2":
                audio_file = record_audio_dynamic()

                if audio_file and audio_file.exists():
                    # Extract Acoustic Probability (Random Forest Pipeline)
                    try:
                        res = audio_pred.predict(audio_file)
                        p_audio = float(res.get("p_depression", 0.35))
                        print(f"📊 Live Acoustic Score (P_audio): {p_audio:.4f}")
                    except Exception as e:
                        print(f"⚠️ AudioPredictor Warning: {e}")
                        p_audio = None

                    # Transcribe Voice to Text
                    if HAS_SR:
                        print("🔄 Transcribing user voice to text...")
                        user_text = transcribe_audio(audio_file)

                # Fallback if mic was silent or recognition failed
                if not user_text:
                    if HAS_SR:
                        print("⚠️ Voice clear nahi thi ya recognize nahi hui.")
                    user_text = input("👤 You (Type what you said / your thoughts): ").strip()
                else:
                    print(f"🗣️ You (Voice Recognized): \"{user_text}\"")

            # ----------------------------------------------------
            # MODE 2: TEXT-ONLY INTERACTION
            # ----------------------------------------------------
            else:
                user_text = input("\n👤 You: ").strip()

            if not user_text:
                continue

            if user_text.lower() in ["exit", "quit", "q"]:
                print("\nSession ended. Take care!")
                break

            # ----------------------------------------------------
            # DUAL-BRAIN GATEKEEPER & CBT PROCESSING
            # ----------------------------------------------------
            result = engine.process_turn(user_text, p_audio=p_audio, p_visual=None)

            print(f"\n📊 Diagnostics: Mode={result['Mode']} | Combined Risk={result['Score']} | Reason={result['Reason']}")
            print(f"🤖 NeuroShift:\n{result['Reply']}")

            if "📋 NEUROSHIFT CLINICAL SESSION REPORT" in result['Reply']:
                print("\n" + "=" * 70)
                print("🛑 Session Wrapped Up Successfully.")
                print("=" * 70)

        except (KeyboardInterrupt, EOFError):
            print("\nSession ended.")
            break


if __name__ == "__main__":
    main()