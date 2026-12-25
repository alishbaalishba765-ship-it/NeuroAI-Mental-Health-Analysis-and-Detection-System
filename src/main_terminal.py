import os
import sys
import time
import queue
import warnings
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write

warnings.filterwarnings("ignore")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR) if os.path.basename(CURRENT_DIR) == "src" else CURRENT_DIR

for p in [CURRENT_DIR, PROJECT_ROOT, os.path.join(PROJECT_ROOT, "src")]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

from cbt_engine import NeuroShiftInteractiveEngine
from visual_processor import get_visual_probability

try:
    from audio_predictor import AudioPredictor
    audio_pred = AudioPredictor()

    def get_audio_score(wav_path):
        return float(audio_pred.predict(wav_path).get("p_depression", 0.35))
except Exception:
    try:
        from audio_processor import get_audio_probability as get_audio_score
    except Exception:
        def get_audio_score(wav_path):
            return 0.35

TEMP_WAV = os.path.join(PROJECT_ROOT, "temp_terminal_speech.wav")


def flush_stdin():
    """Clears leftover characters from Windows console input buffer."""
    try:
        import msvcrt
        while msvcrt.kbhit():
            msvcrt.getch()
    except Exception:
        pass


def record_audio_unlimited(sr=16000):
    """Records audio without any time limit until user presses ENTER."""
    flush_stdin()
    time.sleep(0.15)

    audio_q = queue.Queue()

    def callback(indata, frames, time_info, status):
        audio_q.put(indata.copy())

    print("\n🔴 [MIC ON - NO TIME LIMIT]")
    stream = sd.InputStream(samplerate=sr, channels=1, dtype="int16", callback=callback)
    stream.start()
    try:
        input("👉 Speak as long as you want, then press [ENTER] to stop: ")
    finally:
        stream.stop()
        stream.close()

    chunks = []
    while not audio_q.empty():
        chunks.append(audio_q.get())

    if not chunks:
        print("⚠️ No audio recorded.")
        return 0.35

    recording = np.concatenate(chunks, axis=0)
    duration_sec = len(recording) / sr
    print(f"⏹️ Recorded {duration_sec:.1f}s of audio. Processing...")

    write(TEMP_WAV, sr, recording)
    score = get_audio_score(TEMP_WAV)

    if os.path.exists(TEMP_WAV):
        try:
            os.remove(TEMP_WAV)
        except Exception:
            pass

    return round(float(score), 3) if score is not None else 0.35


def main():
    print("=" * 70)
    print("🧠 NEUROSHIFT TRI-MODAL SYSTEM (TEXT + UNLIMITED AUDIO + VISUAL)")
    print("=" * 70)

    print("Select Execution Mode:")
    print("  [1] Developer Mode   (Clean test without past session baggage)")
    print("  [2] Real Patient Mode (Cross-session memory continuity)")
    choice = input("Enter choice (1 or 2, default is 1): ").strip()
    is_patient = (choice == "2")

    engine = NeuroShiftInteractiveEngine(dev_mode=not is_patient, user_lang="en")

    if is_patient and hasattr(engine, "check_cross_session_greeting"):
        greet = engine.check_cross_session_greeting()
        if greet:
            print(f"\n🤖 NeuroShift [Follow-Up]:\n{greet}")

    while True:
        try:
            print("-" * 70)
            user_text = input("\n💬 How are you feeling right now? (or 'exit' to quit): ").strip()
            if user_text.lower() in ["exit", "quit", "q"]:
                print("Session ended. Take care!")
                break
            if not user_text:
                continue

            ans_audio = input("🎙️ Record voice via microphone? (y/n): ").strip().lower()
            p_audio = record_audio_unlimited() if ans_audio == "y" else None

            ans_visual = input("👁️ Scan facial expressions via webcam? (y/n): ").strip().lower()
            p_visual = get_visual_probability() if ans_visual == "y" else None

            result = engine.process_turn(
                user_text=user_text,
                p_audio=p_audio,
                p_visual=p_visual
            )

            print("\n" + "=" * 50)
            print("📊 DIAGNOSTIC EVALUATION REPORT")
            print("=" * 50)
            print(f"⚙️ Operational Mode : {result['Mode']}")
            print(f"📈 Combined Risk    : {result['Score'] * 100:.1f}%")
            if "Reason" in result:
                print(f"🔬 Pipeline Source  : {result['Reason']}")
            if p_audio is not None:
                print(f"🎙️ Audio Score      : {p_audio:.2f}")
            if p_visual is not None:
                print(f"👁️ Visual Score     : {p_visual:.2f}")
            print("=" * 50)

            print(f"\n🤖 NeuroShift:\n{result['Reply']}")

        except (KeyboardInterrupt, EOFError):
            print("\nSession ended.")
            break


if __name__ == "__main__":
    main()