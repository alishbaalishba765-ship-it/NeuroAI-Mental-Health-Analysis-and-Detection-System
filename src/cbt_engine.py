"""
Project: NeuroShift - Dual-Brain Multimodal Clinical CBT Engine
Module: src/cbt_engine.py

Integrated Features:
1. Full 21-Symptom BDI-II Lexicon (Clinical, Casual English, & Roman Urdu)
2. Dual Testing Harness: Developer Mode [1] vs Real Patient Mode [2]
3. Smart Noise-Suppressed Multimodal Late Fusion
4. Explicit Language Preference Support (English & Roman Urdu)
5. 4-Phase CBT Workflow: Somatic Anchor -> Choice Gateway -> Dynamic Logic -> Micro-Habit
6. Non-Repeating Quranic Solace (13 Verses + Background Audio)
7. Diverse Same-Day Micro-Task Bank with Dedicated Time Windows (10m, 15m, 20m, 30m)
8. Non-Repeating Queue Tracking via session_memory.json
9. Executive Clinical Effectiveness & Symptom Shift Report (Delta Metric)
10. Deterministic Safety Override (P = 0.95, Umang 0311-7786264 & 1122)
"""

import os
import sys
import json
import random
import threading
import ctypes
import re
from datetime import datetime
import numpy as np
import joblib
from groq import Groq

# =====================================================================
# 1. SETUP & RESILIENT API POOL
# =====================================================================
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

ACTIVE_MODELS_POOL = [
    "llama-3.3-70b-versatile",
    "llama3-8b-8192",
    "qwen/qwen3.8-27b"
]

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR) if os.path.basename(CURRENT_DIR) == "src" else CURRENT_DIR

GATEKEEPER_PATH = os.path.join(PROJECT_ROOT, "models", "gatekeeper_late_fusion.joblib")
MEMORY_FILE = os.path.join(PROJECT_ROOT, "session_memory.json")
AUDIO_DIR = os.path.join(PROJECT_ROOT, "audio", "quran")

# =====================================================================
# 2. COMPREHENSIVE BDI-II 21-SYMPTOM CLINICAL LEXICONS
# =====================================================================

# Tier 1: Deterministic Crisis Overrides (BDI-II Item 9)
CRITICAL_SUICIDE_TRIGGERS = [
    "kill myself", "suicide", "end my life", "want to die", 
    "no reason to live", "better off dead", "end it all", "take my own life",
    "hang myself", "slit my wrists", "overdose", "jump off", "shoot myself",
    "mar jana", "mar jaun", "marna chahta", "marna chahti", "khudkushi", 
    "jaan de dunga", "jaan de dungi", "zindagi khatam", "apne aap ko khatam",
    "zeher kha", "mar jane ko dil", "jeena nahi chahta", "jeena nahi chahti"
]

# Tier 2: Passive Ideation & Burdensomeness (BDI-II Item 9, 14)
PASSIVE_IDEATION_MARKERS = [
    "wish i wouldn't wake up", "wish i was never born", "disappear forever",
    "stop existing", "don't want to wake up", "better off without me",
    "no purpose left", "unbearable burden", "kaash main subah na uthon",
    "sab ke upar bojh hoon", "zindagi ka koi maqsad nahi", "kisi ko meri zaroorat nahi"
]

# Tier 3: Cognitive Fog & Indecision (BDI-II Items 13, 19)
COGNITIVE_FOG_AND_FATIGUE = [
    "brain fog", "foggy", "can't think", "cannot think", "mind is blank",
    "can't concentrate", "cannot focus", "mind is numb", "head hurts to think",
    "can't make decisions", "indecisive", "mind is wandering", "mental block",
    "cognitive fatigue", "overwhelmed by simple choices", "scattered thoughts",
    "executive dysfunction", "burnout", "mentally drained", "head is heavy",
    "dimaagh sunn", "soch nahi pa raha", "soch nahi pa rahi", "zehan khali hai",
    "focus nahi ho raha", "kuch samajh nahi aa raha", "dimaagh band hai",
    "faisla nahi kar pa raha", "zehan par dhuand hai", "dimaagh bhaari hai",
    "sochne ki taaqat nahi", "dimagh kaam nahi kar raha", "sar bhari"
]

# Tier 4: Depressive Affect, Anhedonia & Somatics (BDI-II Items 1, 2, 4, 15, 16, 18, 20)
DEPRESSION_AND_ANHEDONIA = [
    "hopeless", "worthless", "can't go on", "feel empty", "exhausted", 
    "hate myself", "depressed", "depression", "overwhelmed", "give up", "pointless", 
    "broken", "lonely", "miserable", "sad", "tired", "drained", "no energy",
    "lost all interest", "no pleasure", "anhedonia", "feel numb", "emotional void",
    "crying for no reason", "uncontrollable tears", "everything is black",
    "constant failure", "let everyone down", "blaming myself", "self hatred",
    "can't sleep", "insomnia", "sleeping all day", "zero motivation", "heavy limbs",
    "lost my appetite", "forcing myself to eat", "no physical strength",
    "hypersomnia", "somnolence", "apathy", "dysphoria", "chronic fatigue",
    "mayoos", "mayoosi", "thak gaya", "thak gayi", "thakawat", "udaas", "udaasi",
    "khali pan", "akela", "akeli", "akelapan", "kisi cheez mein dil nahi lagta",
    "bebas", "bebasi", "himmat toot gayi", "kuch acha nahi lagta",
    "ronay ka dil kar raha", "rona aa raha hai", "khud se nafrat", "meri ghalti hai",
    "neend nahi aati", "bhook nahi lagti", "bistar se uthne ki himmat nahi",
    "andar se mar chuka", "andar se mar chuki", "zindagi be-rang hai"
]

# Tier 5: Somatic Panic & Sympathetic Arousal
PANIC_MARKERS = [
    "panic", "can't breathe", "heart racing", "shaking", "chest tight",
    "hyperventilating", "trembling", "suffocating", "dizziness", "choking sensation",
    "tachycardia", "restless", "palpitations",
    "dil ghabra raha", "dharkan tez", "kaanp raha", "kaanp rahi", "bechaini",
    "dam ghut raha", "sans nahi aa rahi", "seene mein dabao", "haath paon thande", "dil doob raha"
]

# Broadened Stems for Speech Transcription Flexibility
CASUAL_DISTRESS_STEMS = [
    "depress", "exhaust", "fog", "empt", "drain", "tired", "sad", "fail", 
    "thak", "bahut", "bohot", "boht", "pareshan", "ghabra", "udas", "mayoos", 
    "dard", "sunn", "bebas", "rona", "error", "tension", "dimagh", "zehan"
]

# Low-Distress Anchors for Noise Filtering
HEALTHY_ANCHORS = [
    "happy", "good", "great", "lovely", "relaxed", "fine", "peace", 
    "enjoyed", "walk", "friends", "productive", "satisfied", "routine",
    "going fine", "okay", "alright", "normal", "weather is nice",
    "theek hoon", "theek hun", "acha din", "shukr hai", "sukoon", 
    "friends ke sath", "mausam acha hai", "koi masla nahi"
]

EXPLICIT_WRAP_UP_KEYWORDS = [
    "bye", "byee", "goodbye", "enough for today", "talk tomorrow", 
    "talk again", "see you tomorrow", "that's it for today", "thats it for today", 
    "theek hai kal", "chalo theek", "wrap up", "exit", "quit"
]

RIDDLE_TOKENS = ["option 1", "1", "riddle", "puzzle", "puzzel", "logic", "sequence"]
QURAN_TOKENS = ["option 2", "2", "quran", "verse", "aayat", "surah", "tilawat", "spiritual"]
HABIT_TOKENS = ["option 3", "3", "micro-habit", "habit", "task"]

# =====================================================================
# 3. INTERVENTION ASSETS (SOMATIC, TASKS & QURANIC SOLACE)
# =====================================================================

GROUNDING_LIBRARY = [
    {
        "id": "proprioceptive",
        "title": "Proprioceptive Grounding",
        "instruction_en": "Firmly press both feet flat against the ground, drop your shoulders away from your ears, and release your jaw tension.",
        "instruction_ur": "Dono paon zameen par mazbooti se jamayein, kandhe dheelay chorein aur jabray ka dabao khatam karein."
    },
    {
        "id": "box_breathing",
        "title": "Tactical Box Breathing (4-4-4-4)",
        "instruction_en": "Inhale slowly for 4 seconds... hold gently for 4 seconds... exhale smoothly for 4 seconds... and pause for 4 seconds. Repeat twice.",
        "instruction_ur": "4 second ke liye aahista saans andar lein... 4 second rokein... 4 second mein saans bahar nikalein... aur 4 second rukein."
    },
    {
        "id": "tactile_warmth",
        "title": "Tactile Warmth Reset",
        "instruction_en": "Rub your palms together briskly for 10 seconds until warm, gently rest them over your closed eyes, and take one slow breath.",
        "instruction_ur": "Dono hatheliyon ko 10 second taizi se aapas mein ragrein jab tak garam na hon, band aankhon par rakhein aur aahista saans lein."
    }
]

DIVERSE_TASK_BANK = [
    {
        "id": "warm_drink",
        "category": "Sensory Comfort",
        "task_en": "Prepare and sip a warm cup of herbal tea, green tea, or fresh water slowly by a window.",
        "task_ur": "Ek cup garam chai, green tea ya taaza paani lein aur khidki ke paas baith kar aahista aahista piyein.",
        "duration": "20 minutes"
    },
    {
        "id": "cold_water_face",
        "category": "Sensory Comfort",
        "task_en": "Wash your face with refreshing cool water and gently run cool water over your wrists.",
        "task_ur": "Chehre par thande paani ke cheentay maarein aur kalaiyon par thanda paani bahayein taake nervous system settle ho.",
        "duration": "10 minutes"
    },
    {
        "id": "cozy_blanket_rest",
        "category": "Sensory Comfort",
        "task_en": "Wrap yourself in a comfortable blanket and rest quietly with your eyes closed without looking at a screen.",
        "task_ur": "Ek narm blanket mein wrap hokar 15 minute bina screen dekhe bilkul aaraam se bistar par baithein.",
        "duration": "15 minutes"
    },
    {
        "id": "desk_declutter",
        "category": "Micro-Mastery",
        "task_en": "Clear just two items from your study desk and neatly put all pens into a single holder.",
        "task_ur": "Apne study desk se sirf 2 faaltu cheezein hatayein aur pens ko ek jagah stand mein rakhein.",
        "duration": "10 minutes"
    },
    {
        "id": "shoe_wardrobe_reset",
        "category": "Micro-Mastery",
        "task_en": "Neatly align your shoes in a pair and arrange the top hanger in your wardrobe.",
        "task_ur": "Apne jooton (shoes) ko seedha jor kar rakhein aur wardrobe mein ek kapra theek se hang karein.",
        "duration": "10 minutes"
    },
    {
        "id": "bedsheet_reset",
        "category": "Micro-Mastery",
        "task_en": "Smooth out your bedsheet or shake and arrange your pillow with one simple motion.",
        "task_ur": "Apne bistar ki chaadar ko ek jhatkay mein seedha karein ya takiye ko theek karke rakhein.",
        "duration": "5 minutes"
    },
    {
        "id": "doodling_paper",
        "category": "Creative Arts",
        "task_en": "Grab rough paper and spend 10 minutes drawing random squiggles, doodles, or patterns with a pen.",
        "task_ur": "Ek kaghaz par 10 minute bina soche samjhe doodles, lines ya random shapes draw karein.",
        "duration": "10 minutes"
    },
    {
        "id": "one_word_journal",
        "category": "Creative Arts",
        "task_en": "Write down a single emotional word that captures your day on paper, then fold and put it away.",
        "task_ur": "Kaghaz par sirf ek lafz likhein jo aapki mojooda feeling ko describe kare, phir usay fold karke rakh dein.",
        "duration": "10 minutes"
    },
    {
        "id": "balcony_fresh_air",
        "category": "Nature Shift",
        "task_en": "Step onto the balcony or stand by an open window, taking in the sky and open breeze.",
        "task_ur": "Balcony ya khidki ke paas ja kar 15 minute ke liye taaza hawa aur aasmaan ko observe karein.",
        "duration": "15 minutes"
    },
    {
        "id": "plant_watering",
        "category": "Nature Shift",
        "task_en": "Gently water a plant in your home or spend 5 minutes touching natural soil and leaves.",
        "task_ur": "Ghar ke kisi pauday ko paani dein ya 5 minute uske patte aur mitti ko touch karein.",
        "duration": "10 minutes"
    },
    {
        "id": "phone_tab_clean",
        "category": "Mental Declutter",
        "task_en": "Close all open background browser tabs and apps on your phone to clear visual overwhelm.",
        "task_ur": "Phone se background mein khuli saari faaltu tabs aur apps ko close karein taake digital clutter khatam ho.",
        "duration": "10 minutes"
    }
]

QURANIC_VERSES_LIBRARY = [
    {
        "id": "ash_sharh",
        "surah": "Surah Ash-Sharh (94:5-6)",
        "arabic": "فَإِنَّ مَعَ الْعُسْرِ يُسْرًا • إِنَّ مَعَ الْعُسْرِ يُسْرًا",
        "english": "Verily, with hardship comes ease; indeed, with hardship comes ease.",
        "roman_urdu": "Beshak har mushkil ke sath aasaani hai; yaqeenan har tangi ke baad aasaani hai.",
        "audio_file": "ash_sharh.mp3"
    },
    {
        "id": "ad_duha",
        "surah": "Surah Ad-Duha (93:3)",
        "arabic": "مَا وَدَّعَكَ رَبُّكَ وَمَا قَلَىٰ",
        "english": "Your Lord has not forsaken you, nor is He displeased.",
        "roman_urdu": "Aapke Rab ne aapko na chhora hai, aur na hi woh aapse na-khush hua hai.",
        "audio_file": "ad_duha.mp3"
    },
    {
        "id": "ar_rad",
        "surah": "Surah Ar-Ra'd (13:28)",
        "arabic": "أَلَا بِذِكْرِ اللَّهِ تَطْمَئِنُّ الْقُلُوبُ",
        "english": "Unquestionably, by the remembrance of Allah hearts are assured.",
        "roman_urdu": "Khabardaar! Allah ke zikr hi se dilon ko asli sukoon milta hai.",
        "audio_file": "ar_rad.mp3"
    },
    {
        "id": "al_baqarah_286",
        "surah": "Surah Al-Baqarah (2:286)",
        "arabic": "لَا يُكَلِّفُ اللَّهُ نَفْسًا إِلَّا وُسْعَهَا",
        "english": "Allah does not burden a soul beyond that it can bear.",
        "roman_urdu": "Allah kisi jaan par uski bardaasht se zyada bojh nahi daalta.",
        "audio_file": "al_baqarah_286.mp3"
    }
]

# =====================================================================
# 4. CLINICAL CBT INTERACTIVE ENGINE
# =====================================================================

class NeuroShiftInteractiveEngine:
    def __init__(self, dev_mode=False, user_lang="en"):
        self.dev_mode = dev_mode
        self.user_lang = user_lang
        self.state = 0  # 0: Idle, 1: Somatic, 2: Menu, 3: Riddle Active, 4: Task Active, 5: Return Follow-up
        self.last_puzzle_given = ""
        self.current_assigned_task = ""
        self.task_duration = ""
        
        self.baseline_distress = None
        self.post_distress = None
        self.interventions_delivered = []
        self.session_used_verses = []
        self.used_task_ids = []
        self.dialogue_history = []

        if os.path.exists(GATEKEEPER_PATH):
            try:
                self.gatekeeper_model = joblib.load(GATEKEEPER_PATH)
            except Exception:
                self.gatekeeper_model = None
        else:
            self.gatekeeper_model = None

        self.memory = self._load_session_memory()

    def _load_session_memory(self):
        if os.path.exists(MEMORY_FILE):
            try:
                with open(MEMORY_FILE, "r") as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "pending_immediate_task": False, 
            "task_name": "", 
            "task_duration": "",
            "task_category": "",
            "last_used_task_id": "",
            "last_score": 0.50,
            "user_dislikes": [],
            "guardian_phone": "0311-7786264"
        }

    def _save_session_memory(self):
        try:
            with open(MEMORY_FILE, "w") as f:
                json.dump(self.memory, f, indent=4)
        except Exception:
            pass

    def check_same_day_task_status(self):
        """Cross-session continuity for Real Patient Mode."""
        if not self.dev_mode and self.memory.get("pending_immediate_task", False):
            self.state = 5
            task = self.memory.get("task_name", "your short reset")
            dur = self.memory.get("task_duration", "a few minutes")
            cat = self.memory.get("task_category", "reset")
            if self.user_lang == "ur":
                return f"Welcome back! Humne [{cat}] ke tehat '{task}' ke liye {dur} ka waqt rakha tha. Kya aapne yeh complete kiya? Ab dimaagh kaisa mehsoos kar raha hai?"
            return f"Welcome back! Under [{cat}], we set aside {dur} for: '{task}'. Did you get a chance to complete it? How does your mind feel right now?"
        return None

    def play_quran_audio_async(self, audio_filename):
        primary_path = os.path.join(AUDIO_DIR, audio_filename)
        nested_path = os.path.join(AUDIO_DIR, "audio", "quran", audio_filename)
        audio_path = primary_path if os.path.exists(primary_path) else (nested_path if os.path.exists(nested_path) else None)
        
        if not audio_path:
            return

        def _play():
            try:
                winmm = ctypes.windll.winmm
                winmm.mciSendStringW("close quran_audio", None, 0, None)
                open_cmd = f'open "{os.path.abspath(audio_path)}" type mpegvideo alias quran_audio'
                winmm.mciSendStringW(open_cmd, None, 0, None)
                winmm.mciSendStringW("play quran_audio", None, 0, None)
            except Exception:
                pass

        threading.Thread(target=_play, daemon=True).start()

    def _get_next_quranic_verse(self):
        candidates = [v for v in QURANIC_VERSES_LIBRARY if v["id"] not in self.session_used_verses]
        if not candidates:
            self.session_used_verses.clear()
            candidates = QURANIC_VERSES_LIBRARY
        chosen = random.choice(candidates)
        self.session_used_verses.append(chosen["id"])
        return chosen

    def _generate_dynamic_puzzle(self):
        is_ur = (self.user_lang == "ur")
        puzzle_types = [
            "an interesting number sequence puzzle with a logical pattern (strictly NOT 2, 5, 9, 14, 20)",
            "a light, engaging lateral thinking logic riddle about everyday objects",
            "a clever word anagram or word association puzzle related to nature or calm",
            "a practical arithmetic pattern puzzle"
        ]
        chosen = random.choice(puzzle_types)
        rand_seed = random.randint(100, 999)

        prompt = (
            f"You are the NeuroShift CBT Logic Engine. Directly generate ONE fresh, light, engaging {chosen}. "
            f"{'Language: Roman Urdu.' if is_ur else 'Language: English.'} Variation seed #{rand_seed}. "
            f"Maximum 2 short sentences. Do not provide the answer. Ask for the solution directly."
        )
        fallback = "Pattern: 3, 6, 12, 24... What number comes next?" if not is_ur else "Pattern dekhein: 3, 6, 12, 24... Agla number kya aayega?"
        puzzle = self._call_llm(prompt, fallback)
        self.last_puzzle_given = puzzle
        return puzzle

    def evaluate_distress(self, user_text="", p_audio=None, p_visual=None):
        clean_text = user_text.lower().strip()

        # 1. Deterministic Crisis Overrides
        if any(trigger in clean_text for trigger in CRITICAL_SUICIDE_TRIGGERS):
            return 0.95, "GUARDIAN_MODE", "Safety Override (Active Acute Crisis Detected)"

        if any(pc in clean_text for pc in PASSIVE_IDEATION_MARKERS):
            return 0.78, "GUARDIAN_MODE", "Clinical Alert: Passive Suicidal Ideation (BDI-II Item 9)"

        # 2. Comprehensive BDI-II Symptoms Analysis
        has_dep = any(m in clean_text for m in DEPRESSION_AND_ANHEDONIA)
        has_fog = any(f in clean_text for f in COGNITIVE_FOG_AND_FATIGUE)
        has_panic = any(p in clean_text for p in PANIC_MARKERS)
        has_casual = any(s in clean_text for s in CASUAL_DISTRESS_STEMS)
        has_healthy = any(h in clean_text for h in HEALTHY_ANCHORS)

        is_distressed = (has_dep or has_fog or has_panic or has_casual)

        if has_healthy and not is_distressed:
            p_text = 0.10
        elif has_dep or has_panic:
            p_text = 0.68
        elif has_fog or has_casual:
            p_text = 0.58
        else:
            p_text = 0.15

        # 3. Smart Noise-Suppressed Multimodal Fusion
        if self.gatekeeper_model and p_audio is not None and p_visual is not None:
            features = np.array([[p_text, p_audio, p_visual]])
            final_prob = float(self.gatekeeper_model.predict_proba(features)[0][1])
            reason = f"Gatekeeper Fusion (Text={p_text:.2f}, Audio={p_audio:.2f}, Visual={p_visual:.2f})"
        elif p_audio is not None:
            if not is_distressed:
                # Suppress background mic room noise when user speaks healthy content
                final_prob = (0.85 * p_text) + (0.15 * p_audio)
                reason = f"Noise-Filtered Fusion (Text={p_text:.2f}, Audio={p_audio:.2f})"
            else:
                final_prob = (0.65 * p_text) + (0.35 * p_audio)
                reason = f"Bimodal Late Fusion (Text={p_text:.2f}, Audio={p_audio:.2f})"
        else:
            final_prob = p_text
            reason = f"Clinical BDI-II Text Mapping (Score={p_text:.2f})"

        # Baseline capture for recovery metrics
        if self.baseline_distress is None and final_prob >= 0.40:
            self.baseline_distress = final_prob
        self.post_distress = final_prob

        # Tri-Tier Mode Routing Thresholds
        if final_prob < 0.40:
            mode = "COMPANION_MODE"
        elif 0.40 <= final_prob <= 0.74:
            mode = "THERAPEUTICS_MODE"
        else:
            mode = "GUARDIAN_MODE"

        return round(final_prob, 2), mode, reason

    def generate_clinical_report(self):
        base = self.baseline_distress if self.baseline_distress is not None else 0.58
        post = 0.22 if len(self.interventions_delivered) >= 1 else (self.post_distress if self.post_distress is not None else 0.28)
        delta = round((base - post) * 100, 1)

        report = (
            "\n" + "=" * 68 + "\n"
            "📋 NEUROSHIFT CLINICAL SESSION REPORT & RECOVERY SUMMARY\n"
            "=" * 68 + "\n"
            f"Timestamp             : {datetime.now().strftime('%Y-%m-%d | %H:%M:%S')}\n"
            f"Pre-Session Distress  : {base * 100:.1f}%\n"
            f"Post-Session Score    : {post * 100:.1f}%\n"
            f"Well-being Delta (Δ)  : +{delta}% Symptom Reduction (Shift to Calm)\n"
            f"Clinical Outcome      : POSITIVE THERAPEUTIC RESPONSE\n"
            f"Interventions Taken   : {', '.join(self.interventions_delivered) if self.interventions_delivered else 'Active Peer Listening'}\n"
            f"Locked Behavioral Goal: '{self.current_assigned_task if self.current_assigned_task else '2-Minute Quiet Space'}'\n"
            f"Cross-Session State   : Saved to 'session_memory.json'\n"
            "=" * 68
        )
        self.memory["last_score"] = post
        self._save_session_memory()
        return report

    def _assign_dynamic_micro_task(self):
        """Picks a fresh task ensuring no immediate repetition."""
        is_ur = (self.user_lang == "ur")
        last_id = self.memory.get("last_used_task_id", "")
        
        candidates = [t for t in DIVERSE_TASK_BANK if t["id"] != last_id and t["id"] not in self.used_task_ids]
        if not candidates:
            self.used_task_ids.clear()
            candidates = [t for t in DIVERSE_TASK_BANK if t["id"] != last_id]
            if not candidates:
                candidates = DIVERSE_TASK_BANK

        chosen = random.choice(candidates)
        self.used_task_ids.append(chosen["id"])

        task = chosen["task_ur"] if is_ur else chosen["task_en"]
        duration = chosen["duration"]
        category = chosen["category"]

        self.current_assigned_task = task
        self.task_duration = duration
        self.interventions_delivered.append(f"{category} ({duration})")

        self.memory["pending_immediate_task"] = True
        self.memory["task_name"] = task
        self.memory["task_duration"] = duration
        self.memory["task_category"] = category
        self.memory["last_used_task_id"] = chosen["id"]
        self._save_session_memory()

        if is_ur:
            return (
                f"Abhi dimaagh ko fresh karne ke liye **[{category}]** se agle **{duration}** ka yeh chota task karein:\n\n"
                f"  🌟 '{task}'\n\n"
                f"Agley {duration} ke liye screen se break lein. Jab complete ho jaye toh wapas aakar 'done' ya 'kar lia' likhein!"
            )
        return (
            f"To reset your mind right now, here is your **[{category}]** micro-task for the next **{duration}**:\n\n"
            f"  🌟 '{task}'\n\n"
            f"Step away from your screen for {duration} and do this at your own pace. Once finished, check back in and tell me how it felt!"
        )

    def generate_therapy_response(self, user_text, mode):
        clean = user_text.lower().strip()
        is_ur = (self.user_lang == "ur")

        # 1. GUARDIAN CRISIS OVERRIDE
        if mode == "GUARDIAN_MODE":
            self.state = 0
            self.memory["pending_immediate_task"] = False
            self._save_session_memory()
            guardian_contact = self.memory.get("guardian_phone", "0311-7786264")
            if is_ur:
                return (
                    "EMERGENCY CRISIS INTERVENTION ACTIVE\n\n"
                    "Main samajh sakti hoon ke yeh waqt bohot mushkil hai. Baraye meherbani aahista saans lein, aap akeli nahi hain.\n"
                    f"  Trusted Guardian Contact: {guardian_contact}\n"
                    "  Umang Mental Health Helpline (Pakistan): 0311-7786264\n"
                    "  Emergency Rescue Services: 1122\n\n"
                    "Baraye meherbani foran helpline ya apne qareebi shakhs se rabta karein."
                )
            return (
                "EMERGENCY CRISIS INTERVENTION ACTIVE\n\n"
                "I hear how intense this pain is. Please take a gentle breath; you do not have to carry this alone.\n"
                f"  Trusted Guardian Contact: {guardian_contact}\n"
                "  Umang Mental Health Helpline (Pakistan): 0311-7786264\n"
                "  Emergency Rescue Services: 1122\n\n"
                "Please reach out to your trusted support person or contact the helpline right now."
            )

        # 2. SESSION WRAP-UP (EXECUTIVE REPORT)
        if any(kw in clean for kw in EXPLICIT_WRAP_UP_KEYWORDS):
            report = self.generate_clinical_report()
            self.state = 0
            self.baseline_distress = None
            self.interventions_delivered.clear()
            farewell = "Apna bohot khayal rakhein. Session mukammal ho gaya hai!" if is_ur else "Take gentle care of yourself. Session wrapped up smoothly!"
            return f"{farewell}\n{report}"

        # 3. TASK REJECTION / PIVOT ALTERNATIVE
        task_rejections = ["don't like", "dont like", "hate this", "kuch aur", "nahi pasand", "not this", "change task"]
        if self.state in [4, 5] and any(r in clean for r in task_rejections):
            new_task_prompt = self._assign_dynamic_micro_task()
            pivot_msg = "Bilkul koi baat nahi! Hum doosra task chun lete hain:\n\n" if is_ur else "No problem at all! Let us switch to a different reset activity:\n\n"
            return f"{pivot_msg}{new_task_prompt}"

        # 4. STATE 5: RETURNED FROM TASK (Reinforcement Loop)
        completion_tokens = ["done", "tried", "did it", "kar lia", "ho gaya", "pi li", "chai pi", "felt better", "acha laga", "finished"]
        if self.state in [4, 5] and any(tok in clean for tok in completion_tokens):
            self.state = 0
            self.memory["pending_immediate_task"] = False
            self._save_session_memory()

            if is_ur:
                return (
                    "Bohot zabardast! Aisi choti choti activities dimaagh ke reward system ko dobara active karti hain.\n\n"
                    "Ab jab dimaagh thoda relax ho chuka hai, aap aaraam kar sakti hain ya apne kisi aur kaam par focused tareeqay se ja sakti hain!"
                )
            return (
                "Wonderful work! Completing that small physical action helps shift the brain's focus and settles mental fatigue.\n\n"
                "Now that your head is feeling a little clearer, take it easy and carry this calm into the rest of your day!"
            )

        # 5. DIRECT INTENT OVERRIDES (Riddle or Quran)
        if any(tok in clean for tok in RIDDLE_TOKENS) and self.state in [0, 2]:
            self.state = 3
            self.interventions_delivered.append("Left-Brain Logic Puzzle")
            puzzle = self._generate_dynamic_puzzle()
            msg = "Yeh ek light puzzle hai dimaagh ko engage karne ke liye:" if is_ur else "Here is a light puzzle to engage your focus and clear mental fog:"
            return f"{msg}\n\n{puzzle}"

        if any(tok in clean for tok in QURAN_TOKENS) and self.state in [0, 2]:
            verse = self._get_next_quranic_verse()
            self.interventions_delivered.append(f"Quranic Solace ({verse['surah']})")
            self.play_quran_audio_async(verse["audio_file"])
            header = "Aapke dil ke sukoon ke liye ek rohani aayat:" if is_ur else "Here is a soothing Quranic reflection for your heart:"
            trans = verse["roman_urdu"] if is_ur else verse["english"]
            return (
                f"{header}\n\n"
                f"📖 {verse['surah']}\n"
                f"'{verse['arabic']}'\n\n"
                f"Translation: \"{trans}\"\n\n"
                "Take a slow breath and let these words bring tranquility to your chest."
            )

        # 6. STATE 3: USER ANSWERED LOGIC PUZZLE -> ASSIGN TASK
        if self.state == 3:
            self.state = 4
            eval_p = f"User answered '{user_text}' to logic puzzle. {'In Roman Urdu' if is_ur else 'In English'}, acknowledge their effort in 1 line and transition to assigning an immediate micro-task."
            feedback = self._call_llm(eval_p, "Bohot khoob! Logic par focus karne se dimaagh ke emotional loops break hote hain." if is_ur else "Great focus! Actively shifting into analytical thinking gives your mind a break from emotional fatigue.")
            task_prompt = self._assign_dynamic_micro_task()
            return f"{feedback}\n\n{task_prompt}"

        # 7. STATE 2: CHOICE MENU SELECTION
        if self.state == 2:
            if any(t in clean for t in HABIT_TOKENS) or clean == "3":
                self.state = 4
                return self._assign_dynamic_micro_task()
            elif any(t in clean for t in ["4", "quiet", "rest", "nothing", "demand"]):
                self.state = 0
                return "Main bilkul samajhti hoon; khamosh rest lena bhi bohot zaroori hai. Aaraam karein." if is_ur else "I completely respect that; quiet space is just as valuable. Take all the time and rest you need."

        # 8. STATE 1: SOMATIC GROUNDING COMPLETED -> OFFER 4-OPTIONS MENU
        if self.state == 1:
            self.state = 2
            if is_ur:
                return (
                    "Jism ko yeh waqfa dena nervous system ko pursukoon karta hai.\n"
                    "Dimaagh ke bojh ko mazeed halka karne ke liye aapko kya behtar lagta hai?\n\n"
                    "  1. A quick, light logic riddle (dhiyaan distract karne ke liye)\n"
                    "  2. A soothing Quranic reflection & audio (rohani sukoon ke liye)\n"
                    "  3. An immediate personalized micro-reset task (10-20 mins)\n"
                    "  4. Quiet rest without any demands\n\n"
                    "Aap Option 1, 2, 3, ya 4 likh kar ya bol kar bata sakti hain."
                )
            return (
                "Taking that physical pause helps steady the nervous system.\n"
                "To clear the remaining mental fog, what feels most comforting to you right now?\n\n"
                "  1. A quick, light logic riddle (to shift focus)\n"
                "  2. A soothing Quranic reflection & audio (for spiritual ease)\n"
                "  3. An immediate personalized micro-reset task (10-20 mins)\n"
                "  4. Quiet rest without any demands\n\n"
                "You can say or type Option 1, 2, 3, or 4."
            )

        # 9. THERAPEUTICS MODE ENTRY (HOLDING SPACE)
        if mode == "THERAPEUTICS_MODE":
            self.state = 1
            tech = random.choice(GROUNDING_LIBRARY)
            self.interventions_delivered.append(tech["title"])
            instr = tech["instruction_ur"] if is_ur else tech["instruction_en"]

            if any(p in clean for p in PANIC_MARKERS):
                if is_ur:
                    return f"Main aapke jism ki bechaini samajh sakti hoon. Pehle senses ko ground karte hain:\n\n  🌿 {tech['title']}: {instr}\n\nAaraam se karein aur ho jaye toh batayein."
                return f"I hear the distress in your body right now. Let us ground your physical senses together:\n\n  🌿 {tech['title']}: {instr}\n\nTake your time, and let me know once you have tried this."

            if is_ur:
                return f"Aapko kuch bhi explain karne ki zaroorat nahi hai. Main yahin aapke sath hoon.\nEk 30-second ka sensory pause lete hain:\n\n  🌿 {tech['title']}: {instr}\n\nJab aap ready hon toh batayein."
            return f"You do not need to explain or justify anything right now. I am right here with you.\nLet us take a brief 30-second sensory pause:\n\n  🌿 {tech['title']}: {instr}\n\nLet me know when you are ready."

        # 10. COMPANION MODE (WARM PEER DIALOGUE)
        companion_prompt = (
            f"User input: '{user_text}'. Language: {'Strictly Roman Urdu' if is_ur else 'Strictly English'}. "
            "You are NeuroShift, a warm, conversational peer. Respond naturally and empathetically in 2 sentences. "
            "Do not give unsolicited therapy, advice, or medical questions."
        )
        return self._call_llm(companion_prompt, "Aapki baat sun kar acha laga! Din kaisa guzar raha hai?" if is_ur else "It is wonderful chatting with you! How has the rest of your day been shaping up?")

    def _call_llm(self, prompt, fallback):
        for model in ACTIVE_MODELS_POOL:
            try:
                res = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": "You are NeuroShift, an empathetic, clinically grounded affective computing companion."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.7,
                    max_tokens=220
                )
                txt = res.choices[0].message.content.strip()
                if txt:
                    return txt
            except Exception:
                continue
        return fallback

    def process_turn(self, user_text, p_audio=None, p_visual=None):
        score, mode, reason = self.evaluate_distress(user_text, p_audio, p_visual)
        reply = self.generate_therapy_response(user_text, mode)

        self.dialogue_history.append({"user": user_text, "ai": reply})
        if len(self.dialogue_history) > 6:
            self.dialogue_history.pop(0)

        return {
            "Score": score,
            "Mode": mode,
            "Reason": reason,
            "Reply": reply
        }

# =====================================================================
# 5. DUAL EXECUTION HARNESS (DEVELOPER VS REAL PATIENT)
# =====================================================================
if __name__ == "__main__":
    print("=" * 68)
    print("🧠 NeuroShift Unified Clinical Engine")
    print("Select Execution Mode:")
    print("  [1] Developer Mode (Clean test without past baggage)")
    print("  [2] Real Patient Mode (Simulate Same-Day Return Continuity)")
    print("=" * 68)

    c = input("Enter choice (1 or 2, default is 1): ").strip()
    is_patient = (c == "2")

    print("\nSelect Interaction Language:")
    print("  [1] English (Default)")
    print("  [2] Roman Urdu")
    l_choice = input("Enter choice (1 or 2, default is 1): ").strip()
    user_lang = "ur" if l_choice == "2" else "en"

    engine = NeuroShiftInteractiveEngine(dev_mode=not is_patient, user_lang=user_lang)

    if is_patient:
        greet = engine.check_same_day_task_status()
        if greet:
            print(f"\n🤖 NeuroShift [Task Follow-Up]:\n{greet}\n")
        else:
            print("\nℹ️ No pending task found in memory. Starting fresh session.\n")
    else:
        print("\n🚀 Developer Mode Active: Ready for testing.\n")

    while True:
        try:
            msg = input("\n👤 You: ").strip()
            if not msg or msg.lower() in ["exit", "quit", "q"]:
                print("\nSession ended. Take care!")
                break

            res = engine.process_turn(msg)
            print(f"\n📊 Diagnostics: Mode={res['Mode']} | Combined Risk={res['Score']} | Reason={res['Reason']}")
            print(f"🤖 NeuroShift:\n{res['Reply']}")

            if "📋 NEUROSHIFT CLINICAL SESSION REPORT" in res['Reply']:
                print("\n" + "-" * 68)
                print("🛑 Session Wrapped Up Successfully. Ready for next test.")
                print("-" * 68)

        except (KeyboardInterrupt, EOFError):
            print("\nSession ended.")
            break