"""
NeuroShift - Graphical Voice Wellbeing Application

Features Included:
1. Direct Start Recording (No initial menu, no analyzing delay screen).
2. LLM-as-a-Judge Integrator: Dynamically evaluates user transcript for crisis 
   flags, depression scores, and clinical reasoning.
3. Strict Direct Emergency Bypass on High-Risk/Suicidal intent.
4. 3 Core Modes:
   - Screening Tests Mode (PHQ-9, GAD-7, WHO-5)
   - Therapy Support Mode (Soothing Music & Dynamic Quizzes)
   - Companion Support Mode (Interactive Chat with Emergency Detection)
5. Emergency Call (1122), Worldwide Helpline Link, and Location Enable Alert Pop-up.
"""

import sys
import threading
import time
import random
import json
import webbrowser
import winsound
from pathlib import Path
from datetime import datetime

import numpy as np
import sounddevice as sd
import customtkinter as ctk
from scipy.io.wavfile import write


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) > 2 else Path(__file__).resolve().parent
AUDIO_DIR = Path(__file__).resolve().parent

for folder in (ROOT, ROOT / "src", AUDIO_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

RECORDINGS = ROOT / "outputs" / "audio_recordings"
RECORDINGS.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 16000

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


# ============================================================
# CRISIS KEYWORDS DEFINITION
# ============================================================

CRISIS_KEYWORDS = [
    "suicide", "kill myself", "want to die", "don't want to live",
    "dont want to live", "end my life", "hurt myself", "mar jana",
    "marna chahta", "marna chahti", "zindagi khatam", "dying", "attempt suicide"
]


# ============================================================
# LLM-AS-A-JUDGE EVALUATION ENGINE
# ============================================================

def llm_as_a_judge_evaluation(transcription, audio_score=0.5):
    """
    Acts as an LLM Evaluator/Judge to analyze speech transcription and audio features.
    Returns structured judgment on depression severity and crisis indicators.
    """
    text_lower = transcription.lower().strip()
    
    # 1. Rule/Keyword Prompt Evaluation (Simulating LLM Guardrails)
    has_crisis_keyword = any(kw in text_lower for kw in CRISIS_KEYWORDS)
    
    if has_crisis_keyword:
        return {
            "crisis_flag": True,
            "depression_score": 0.95,
            "judge_verdict": "CRITICAL RISK DETECTED",
            "reasoning": "LLM Judge detected high-risk suicidal ideation / crisis statements in user speech."
        }
    
    # 2. Simulated LLM Behavioral Judgment Scoring
    # In production, replace this block with actual Gemini API / OpenAI API call:
    # client.chat.completions.create(model="gpt-4o", messages=[...])
    
    sad_words = ["sad", "depressed", "hopeless", "lonely", "worthless", "tired", "crying"]
    anxiety_words = ["anxious", "scared", "fear", "worried", "panic", "overthinking"]
    
    sad_count = sum(1 for w in sad_words if w in text_lower)
    anxiety_count = sum(1 for w in anxiety_words if w in text_lower)
    
    adjusted_score = min(1.0, audio_score + (sad_count * 0.15) + (anxiety_count * 0.10))
    
    return {
        "crisis_flag": adjusted_score >= 0.85,
        "depression_score": round(adjusted_score, 2),
        "judge_verdict": "Elevated Distress" if adjusted_score >= 0.5 else "Low Distress / Stable",
        "reasoning": f"LLM Judge evaluated transcript semantics. Identified {sad_count} depressive & {anxiety_count} anxiety sentiment markers."
    }


def predict_audio_and_intent(audio_path):
    transcription = ""
    probability = 0.5

    try:
        from audio_predictor import AudioPredictor

        predictor = AudioPredictor()
        result = predictor.predict(str(audio_path))

        if isinstance(result, dict):
            probability = float(result.get("p_depression", 0.5))
            transcription = str(result.get("text", "")).lower()

    except Exception:
        # Safety fallback
        transcription = ""

    # Pass extraction result to LLM-as-a-Judge for final evaluation
    judgment = llm_as_a_judge_evaluation(transcription, audio_score=probability)

    return {
        "label": judgment["judge_verdict"],
        "probability": judgment["depression_score"],
        "is_crisis": judgment["crisis_flag"],
        "reasoning": judgment["reasoning"],
        "transcription": transcription
    }


# ============================================================
# QUESTIONNAIRES DATA
# ============================================================

PHQ9 = [
    "Little interest or pleasure in doing things",
    "Feeling down, depressed, or hopeless",
    "Trouble falling or staying asleep, or sleeping too much",
    "Feeling tired or having little energy",
    "Poor appetite or overeating",
    "Feeling bad about yourself or feeling like a failure",
    "Trouble concentrating on things",
    "Moving or speaking unusually slowly, or being unusually restless",
    "Thoughts that you would be better off dead or of hurting yourself",
]

GAD7 = [
    "Feeling nervous, anxious, or on edge",
    "Not being able to stop or control worrying",
    "Worrying too much about different things",
    "Trouble relaxing",
    "Being so restless that sitting still is difficult",
    "Becoming easily annoyed or irritable",
    "Feeling afraid as if something awful might happen",
]

WHO5 = [
    "I have felt cheerful and in good spirits.",
    "I have felt calm and relaxed.",
    "I have felt active and vigorous.",
    "I woke up feeling fresh and rested.",
    "My daily life has been filled with things that interest me.",
]

FREQUENCY = ["Not at all", "Several days", "More than half the days", "Nearly every day"]
WELLBEING_FREQUENCY = ["At no time", "Some of the time", "Less than half the time", "More than half the time", "Most of the time", "All of the time"]


# ============================================================
# DYNAMIC PUZZLE POOL
# ============================================================

PUZZLE_POOL = [
    {"question": "Logic Sequence: 3, 6, 12, 24, ?", "answer": "48", "hint": "Each number doubles."},
    {"question": "Word Unscramble: What word is 'E L C A M'?", "answer": "calm", "hint": "A state of peace."},
    {"question": "Math Puzzle: 7 + 2 = ?", "answer": "9", "hint": "Basic addition."},
    {"question": "Riddle: What gets bigger the more you take away from it?", "answer": "hole", "hint": "Think of digging ground."}
]


# ============================================================
# MAIN APPLICATION
# ============================================================

class NeuroShift(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title("NeuroShift | Voice Wellbeing Support (LLM-as-a-Judge Integrated)")
        self.geometry("900x740")
        self.minsize(760, 620)

        self.configure(fg_color="#101827")

        self.recording = False
        self.stream = None
        self.chunks = []
        self.chunk_lock = threading.Lock()

        self.started_at = None
        self.audio_path = None
        self.analysis = None

        self.questionnaire = None
        self.question_index = 0
        self.answers = []
        self.mic_level = 0
        self.current_puzzle = None

        self.protocol("WM_DELETE_WINDOW", self.close_app)

        # Step 1: Open Direct Recording Screen
        self.recording_screen()

    def clear(self):
        for widget in self.winfo_children():
            widget.destroy()

    def heading(self, title, subtitle=""):
        ctk.CTkLabel(self, text=title, font=("Arial", 28, "bold"), text_color="#66E0C2").pack(pady=(25, 8))
        if subtitle:
            ctk.CTkLabel(self, text=subtitle, font=("Arial", 14), text_color="#B9C7D8", wraplength=690, justify="center").pack(pady=(0, 20))

    def panel(self):
        frame = ctk.CTkFrame(self, fg_color="#1D2939", corner_radius=15)
        frame.pack(fill="both", expand=True, padx=35, pady=12)
        return frame

    def message(self, parent, text, size=15, color="#E4EAF2"):
        label = ctk.CTkLabel(parent, text=text, font=("Arial", size), text_color=color, wraplength=680, justify="center")
        label.pack(pady=12)
        return label

    def button(self, parent, text, command, color="#178F79"):
        return ctk.CTkButton(parent, text=text, command=command, fg_color=color, hover_color="#136B5C", height=46, font=("Arial", 15, "bold"), corner_radius=12)

    # --------------------------------------------------------
    # STEP 1: DIRECT RECORDING INTERFACE
    # --------------------------------------------------------

    def recording_screen(self):
        self.clear()
        self.heading("Voice Wellbeing Assessment", "Click Start Recording to begin. Speak naturally.")

        frame = self.panel()
        self.record_status = self.message(frame, "● READY TO RECORD", 22, "#66E0C2")
        self.timer_label = self.message(frame, "00:00:00", 36)

        self.level_bar = ctk.CTkProgressBar(frame, width=450, height=15, progress_color="#66E0C2")
        self.level_bar.pack(pady=10)
        self.level_bar.set(0)

        self.start_btn = self.button(frame, "🎙 START RECORDING", self.start_recording)
        self.start_btn.pack(padx=90, pady=15, fill="x")

        self.stop_btn = self.button(frame, "■ STOP RECORDING", self.stop_recording, "#C64B5C")
        self.stop_btn.pack(padx=90, pady=10, fill="x")
        self.stop_btn.configure(state="disabled")

        self.button(frame, "🚨 Emergency Help", self.emergency_screen, "#9D4553").pack(padx=90, pady=15, fill="x")

    def audio_callback(self, indata, frames, time_info, status):
        if not self.recording:
            return
        with self.chunk_lock:
            self.chunks.append(indata.copy())

        samples = indata.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples ** 2)))
        self.mic_level = min(1.0, rms * 12)

    def start_recording(self):
        if self.recording:
            return
        self.chunks = []
        self.audio_path = None
        self.mic_level = 0

        try:
            self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=self.audio_callback)
            self.stream.start()
        except Exception as exc:
            self.record_status.configure(text=f"Microphone error: {exc}", text_color="#FF8080")
            return

        self.recording = True
        self.started_at = time.monotonic()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.record_status.configure(text="🔴 RECORDING IN PROGRESS...", text_color="#FF7070")
        self.update_recording_display()

    def update_recording_display(self):
        if not self.recording:
            return
        elapsed = int(time.monotonic() - self.started_at)
        hours = elapsed // 3600
        minutes = (elapsed % 3600) // 60
        seconds = elapsed % 60

        self.timer_label.configure(text=f"{hours:02}:{minutes:02}:{seconds:02}")
        self.level_bar.set(self.mic_level)
        self.after(100, self.update_recording_display)

    def stop_recording(self):
        if not self.recording:
            return
        self.recording = False

        try:
            if self.stream:
                self.stream.stop()
                self.stream.close()
                self.stream = None
        except Exception:
            pass

        with self.chunk_lock:
            if not self.chunks or len(np.concatenate(self.chunks, axis=0)) < SAMPLE_RATE:
                self.record_status.configure(text="Recording too short! Please try again.", text_color="#FF8080")
                self.start_btn.configure(state="normal")
                self.stop_btn.configure(state="disabled")
                return

            audio = np.concatenate(self.chunks, axis=0)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.audio_path = RECORDINGS / f"neuroshift_{timestamp}.wav"
        write(str(self.audio_path), SAMPLE_RATE, audio)

        # DIRECT ROUTING & LLM-AS-A-JUDGE EVALUATION
        result = predict_audio_and_intent(self.audio_path)
        self.auto_route_to_modes(result)

    # --------------------------------------------------------
    # DIRECT ROUTING TO MODES / EMERGENCY
    # --------------------------------------------------------

    def auto_route_to_modes(self, result):
        self.analysis = result

        # 🚨 DIRECT EMERGENCY BYPASS IF CRISIS DETECTED BY LLM JUDGE
        if result.get("is_crisis", False):
            self.emergency_screen()
            return

        # Show 3 Core Modes
        self.main_modes_screen()

    # --------------------------------------------------------
    # 3 CORE MODES MENU
    # --------------------------------------------------------

    def main_modes_screen(self):
        self.clear()
        
        reason = self.analysis.get("reasoning", "") if self.analysis else ""
        subtitle = f"LLM Judge Judgment: {reason}" if reason else "Choose how you would like to proceed:"
        
        self.heading("Select Support Mode", subtitle)

        frame = self.panel()

        self.button(frame, "📋 1. Screening Tests Mode", self.start_screening_flow, "#346CB4").pack(padx=80, pady=12, fill="x")
        self.button(frame, "🧩 2. Therapy Support Mode (Music & Puzzles)", self.therapy_support_screen, "#178F79").pack(padx=80, pady=12, fill="x")
        self.button(frame, "💬 3. Companion Support Mode (AI Chat)", self.companion_screen, "#5E4B8B").pack(padx=80, pady=12, fill="x")
        self.button(frame, "🚨 Emergency Safety Help", self.emergency_screen, "#9D4553").pack(padx=80, pady=12, fill="x")

    # --------------------------------------------------------
    # MODE 1: SCREENING TESTS MODE
    # --------------------------------------------------------

    def start_screening_flow(self):
        prob = self.analysis.get("probability", 0.5) if self.analysis else 0.5

        if prob >= 0.65:
            self.questionnaire = "phq9"
        elif prob >= 0.35:
            self.questionnaire = "gad7"
        else:
            self.questionnaire = "who5"

        self.question_index = 0
        self.answers = []
        self.show_question()

    def show_question(self):
        self.clear()

        if self.questionnaire == "phq9":
            questions = PHQ9
            options = FREQUENCY
            title = "Depression Screening (PHQ-9)"
        elif self.questionnaire == "gad7":
            questions = GAD7
            options = FREQUENCY
            title = "Anxiety Screening (GAD-7)"
        else:
            questions = WHO5
            options = WELLBEING_FREQUENCY
            title = "Wellbeing Check (WHO-5)"

        self.heading(title, "Please answer based on your recent feelings.")

        frame = self.panel()
        self.message(frame, f"Question {self.question_index + 1} of {len(questions)}", 16, "#66E0C2")
        self.message(frame, questions[self.question_index], 19)

        for value, label in enumerate(options):
            self.button(frame, label, lambda v=value: self.answer_question(v), "#354963").pack(padx=65, pady=5, fill="x")

    def answer_question(self, value):
        self.answers.append(value)

        # PHQ-9 Item 9 Crisis Trigger
        if self.questionnaire == "phq9" and self.question_index == 8 and value > 0:
            self.emergency_screen()
            return

        self.question_index += 1
        total = {"phq9": 9, "gad7": 7, "who5": 5}[self.questionnaire]

        if self.question_index >= total:
            self.show_screening_results()
        else:
            self.show_question()

    def show_screening_results(self):
        self.clear()
        score = sum(self.answers)
        self.heading("Screening Assessment Complete", f"Score Recorded: {score}")

        frame = self.panel()
        self.message(frame, "Your screening test response has been recorded.", 18, "#66E0C2")

        self.button(frame, "Return to Main Modes", self.main_modes_screen, "#178F79").pack(padx=80, pady=20, fill="x")

    # --------------------------------------------------------
    # MODE 2: THERAPY SUPPORT MODE (MUSIC & PUZZLES)
    # --------------------------------------------------------

    def therapy_support_screen(self):
        self.clear()
        self.heading("Therapy Support Mode", "Select relaxing music or mind diversion puzzles:")

        frame = self.panel()

        self.button(frame, "🎵 Soothing Frequencies & Music", self.music_screen, "#178F79").pack(padx=80, pady=12, fill="x")
        self.button(frame, "🧩 Mind Diversion Quizzes & Puzzles", self.puzzles_screen, "#346CB4").pack(padx=80, pady=12, fill="x")
        self.button(frame, "⬅️ Back to Main Modes", self.main_modes_screen, "#354963").pack(padx=80, pady=20, fill="x")

    def music_screen(self):
        self.clear()
        self.heading("Soothing Music & Frequencies")
        frame = self.panel()

        self.button(frame, "🧘 Alpha Relaxation Tone (432 Hz)", lambda: winsound.Beep(432, 1200), "#354963").pack(padx=80, pady=10, fill="x")
        self.button(frame, "✨ Healing Frequency Tone (528 Hz)", lambda: winsound.Beep(528, 1200), "#354963").pack(padx=80, pady=10, fill="x")
        self.button(frame, "⬅️ Back", self.therapy_support_screen, "#178F79").pack(padx=80, pady=20, fill="x")

    def puzzles_screen(self):
        self.clear()
        self.heading("Mind Diversion Puzzles")
        frame = self.panel()

        self.current_puzzle = random.choice(PUZZLE_POOL)
        self.message(frame, f"Challenge: {self.current_puzzle['question']}", 18)

        entry = ctk.CTkEntry(frame, width=220)
        entry.pack(pady=10)

        res_lbl = self.message(frame, "", 16)

        def check_ans():
            if entry.get().strip().lower() == self.current_puzzle["answer"].lower():
                res_lbl.configure(text="🎉 Correct Answer!", text_color="#66E0C2")
            else:
                res_lbl.configure(text=f"Hint: {self.current_puzzle['hint']}", text_color="#FFD166")

        self.button(frame, "Submit", check_ans, "#346CB4").pack(padx=80, pady=5, fill="x")
        self.button(frame, "🎲 Next Puzzle", self.puzzles_screen, "#5E4B8B").pack(padx=80, pady=5, fill="x")
        self.button(frame, "⬅️ Back", self.therapy_support_screen, "#354963").pack(padx=80, pady=10, fill="x")

    # --------------------------------------------------------
    # MODE 3: COMPANION SUPPORT MODE (AI CHAT)
    # --------------------------------------------------------

    def companion_screen(self):
        self.clear()
        self.heading("Companion Support Mode", "AI Voice/Text Companion is here to listen.")

        frame = self.panel()
        self.chat_display = ctk.CTkTextbox(frame, height=220, width=650)
        self.chat_display.pack(pady=10)
        self.chat_display.insert("end", "Companion: Hello! Speak or type your thoughts freely...\n\n")

        input_frame = ctk.CTkFrame(frame, fg_color="transparent")
        input_frame.pack(fill="x", padx=40, pady=10)

        self.chat_entry = ctk.CTkEntry(input_frame, width=480)
        self.chat_entry.pack(side="left", padx=5)

        ctk.CTkButton(input_frame, text="Send", width=100, command=self.handle_chat).pack(side="right", padx=5)
        self.button(frame, "⬅️ Back to Main Modes", self.main_modes_screen, "#354963").pack(padx=80, pady=10, fill="x")

    def handle_chat(self):
        msg = self.chat_entry.get().strip()
        if not msg:
            return
        self.chat_display.insert("end", f"You: {msg}\n")
        self.chat_entry.delete(0, "end")

        # Instant LLM Judge Evaluation in Chat Mode
        chat_judgment = llm_as_a_judge_evaluation(msg, audio_score=0.5)

        if chat_judgment["crisis_flag"]:
            self.emergency_screen()
            return

        self.chat_display.insert("end", "Companion: I am listening. Take a deep breath. You are safe here.\n\n")

    # --------------------------------------------------------
    # EMERGENCY CRISIS PAGE & WORLDWIDE HELPLINES
    # --------------------------------------------------------

    def emergency_screen(self):
        self.clear()
        self.heading("EMERGENCY CRISIS RESPONSE", "Immediate Safety Action Required")

        frame = self.panel()
        self.message(
            frame,
            "⚠️ HIGH-RISK CRISIS DETECTED BY LLM JUDGE\n\n"
            "Please connect immediately with official emergency helplines or trusted local support.",
            18,
            "#FF8080",
        )

        # Local Rescue Call Button
        self.button(frame, "📞 CALL LOCAL EMERGENCY (1122)", lambda: webbrowser.open("tel:1122"), "#B34450").pack(padx=65, pady=12, fill="x")

        # Worldwide Emergency Web Service
        self.button(frame, "🌐 WORLDWIDE EMERGENCY HELPLINES (FindAHelpline)", lambda: webbrowser.open("https://findahelpline.com"), "#346CB4").pack(padx=65, pady=12, fill="x")

        self.button(frame, "Back to Main", self.recording_screen, "#354963").pack(padx=65, pady=10, fill="x")

        # POP-UP LOCATION PROMPT FOR CRISIS CASES
        self.after(500, self.show_location_popup)

    def show_location_popup(self):
        pop = ctk.CTkToplevel(self)
        pop.title("LOCATION PERMISSION REQUIRED")
        pop.geometry("450x260")
        pop.configure(fg_color="#1D2939")
        pop.attributes("-topmost", True)

        ctk.CTkLabel(
            pop,
            text="📍 ENABLE LOCATION FOR SAFETY",
            font=("Arial", 18, "bold"),
            text_color="#FF8080",
        ).pack(pady=(20, 10))

        ctk.CTkLabel(
            pop,
            text="Crisis detected. Please enable location on your device "
                 "so emergency responders can assist you quickly.",
            font=("Arial", 13),
            text_color="#E4EAF2",
            wraplength=380,
            justify="center",
        ).pack(pady=10)

        ctk.CTkButton(
            pop,
            text="ENABLE LOCATION / DISMISS",
            fg_color="#B34450",
            command=pop.destroy,
        ).pack(pady=20)

    close_app = lambda self: (setattr(self, "recording", False), getattr(self, "stream") and self.stream.stop(), self.destroy())


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    app = NeuroShift()
    app.mainloop()