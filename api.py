"""NeuroShift single-origin deployment. Secrets and model weights stay on the server."""

import os, math, logging, time, threading, subprocess, tempfile, shutil
from pathlib import Path
from collections import deque
from functools import lru_cache
from uuid import UUID
from typing import Literal
from contextlib import asynccontextmanager
from importlib import import_module
import asyncio
from dotenv import load_dotenv
from fastapi import FastAPI, Form, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import joblib, numpy as np

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
MODELS = Path(os.getenv("MODELS_DIR") or "models").expanduser()
if not MODELS.is_absolute():
    MODELS = ROOT / MODELS
if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("Set GROQ_API_KEY in server secrets before starting NeuroShift.")
from src.cbt_engine import NeuroShiftInteractiveEngine
from src import cbt_engine as cbt

logger = logging.getLogger("uvicorn.error")
GROQ = cbt.client.with_options(timeout=35, max_retries=1)
COMP, THER, GUARD = "COMPANION_MODE", "THERAPEUTICS_MODE", "GUARDIAN_MODE"


def problem(status, detail):
    return HTTPException(status, detail)


def artifact(name):
    return MODELS / os.getenv(name.upper() + "_FILE", name + ".joblib")


@lru_cache(maxsize=16)
def load(path):
    # Only administrator-provisioned, trusted model files may be loaded.
    return joblib.load(path)


def probability(model, x):
    classes = list(model.classes_)
    p = float(model.predict_proba(x)[0][classes.index(1)])
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("Invalid model probability")
    return p


@lru_cache(maxsize=1)
def encoder():
    from transformers import AutoTokenizer, AutoModel

    folder = MODELS / "mental_bert"
    return (
        AutoTokenizer.from_pretrained(folder, local_files_only=True),
        AutoModel.from_pretrained(folder, local_files_only=True).eval(),
    )


@lru_cache(maxsize=1)
def base_encoder():
    from transformers import BertTokenizer, BertModel
    path = os.getenv("BERT_DIR", "/opt/bert-base-uncased")
    return (BertTokenizer.from_pretrained(path, local_files_only=True),
            BertModel.from_pretrained(path, local_files_only=True,
                                      use_safetensors=True).eval())


def training_chunks(tok, text):
    # src/create_text_chunks.py uses 384 tokens with a 64-token overlap.
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= 384:
        yield text
        return
    for start in range(0, len(ids), 320):
        yield tok.decode(ids[start:start+384], skip_special_tokens=True,
                         clean_up_tokenization_spaces=True).strip()
        if start + 384 >= len(ids):
            break


def bert_features(text):
    # Match src/train_text_model_bert_embeddings.py: mean tokens then chunks.
    import torch
    tok, model = base_encoder()
    rows = []
    with torch.inference_mode():
        for chunk in training_chunks(tok, text):
            batch = tok([chunk], padding=True, truncation=True,
                        max_length=256, return_tensors="pt")
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            rows.append(pooled.cpu().numpy())
    return np.vstack(rows).mean(axis=0, keepdims=True)


def text_probability(text):
    if artifact("best_text_classifier").is_file():
        clf = load(artifact("best_text_classifier"))
        return probability(clf, bert_features(text))
    if artifact("text_model").exists():
        bundle = load(artifact("text_model"))
        clf = (
            bundle.get("model", bundle.get("classifier"))
            if isinstance(bundle, dict)
            else bundle
        )
        vec = bundle.get("vectorizer") if isinstance(bundle, dict) else None
        if vec is None and not hasattr(clf, "steps"):
            vec = load(artifact("text_vectorizer"))
        return probability(clf, vec.transform([text]) if vec is not None else [text])
    # CLS chunks and pooling match src/train_mental_bert.py.
    import torch

    tok, net = encoder()
    words = text.split()
    vectors = []
    with torch.inference_mode():
        for i in range(0, len(words), 96):
            batch = tok(
                " ".join(words[i : i + 128]),
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            vectors.append(net(**batch).last_hidden_state[:, 0, :].numpy())
    return probability(
        load(artifact("mental_bert_linear_head"))["classifier"],
        np.vstack(vectors).mean(axis=0, keepdims=True),
    )


@lru_cache(maxsize=1)
def audio_predictor():
    from src.audio_predictor import AudioPredictor

    return AudioPredictor(artifact("audio_model"))


def acoustic(wav):
    # Bypass AudioPredictor.predict: it substitutes 0.50 if sklearn raises.
    import pandas as pd

    predictor = audio_predictor()
    features, _ = predictor.extract_features(wav)
    cols = predictor.feature_columns
    x = pd.DataFrame([[features[k] for k in cols]], columns=cols)
    return probability(predictor.model, x)


def decode(data, path):
    # Decode from stdin, with no file/network protocols enabled. Reject oversize rather than truncate.
    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-protocol_whitelist",
                "pipe",
                "-i",
                "pipe:0",
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-t",
                "721",
                "-c:a",
                "pcm_s16le",
                str(path),
            ],
            input=data,
            capture_output=True,
            timeout=40,
        )
    except FileNotFoundError:
        raise problem(503, "Server audio decoder unavailable.")
    except subprocess.TimeoutExpired:
        raise problem(422, "Audio decoding timed out.")
    if result.returncode or not path.exists() or path.stat().st_size < 1000:
        raise problem(422, "No decodable speech recording. Please try again.")
    if path.stat().st_size > 720 * 32000 + 256:
        raise problem(413, "Voice message exceeds 12 minutes.")


def voice(data):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "voice.wav"
        decode(data, path)
        try:
            with path.open("rb") as f:
                transcript = GROQ.audio.transcriptions.create(
                    model=os.getenv("WHISPER_MODEL", "whisper-large-v3"),
                    file=f,
                    temperature=0,
                ).text.strip()
        except Exception:
            raise problem(
                502, "Speech transcription unavailable. Retry or continue by typing."
            )
        try:
            return transcript, acoustic(path)
        except Exception as err:
            logger.warning("Audio score omitted (%s)", type(err).__name__)
            return transcript, None


def optional_detector():
    import cv2

    return cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )


class Visual:
    def __init__(self):
        self.samples = deque(maxlen=8)
        self.previous = None
        self.token = None
        self.last = 0
        self.lock = threading.Lock()
        self.detector = None
        self.custom = None

    def score(self, raw, token):
        with self.lock:
            try:
                import cv2, io
                from PIL import Image

                with Image.open(io.BytesIO(raw)) as im:
                    if im.format != "JPEG" or im.width * im.height > 640 * 480:
                        raise ValueError()
                    rgb = np.array(im.convert("RGB"))
                now = time.monotonic()
                if self.token != token or now - self.last > 5:
                    self.samples.clear()
                    self.previous = None
                    self.custom = None
                self.token = token
                self.last = now
                if os.getenv("VISUAL_ADAPTER"):
                    if self.custom is None:
                        module, name = os.environ["VISUAL_ADAPTER"].split(":")
                        self.custom = getattr(import_module(module), name)(MODELS)
                    value = self.custom.predict_frame(rgb)
                    if value is None:
                        return None, "No visual signal"
                    p = float(value)
                    if not 0 <= p <= 1:
                        raise ValueError()
                    return p, "Tracking"
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                if self.detector is None:
                    self.detector = optional_detector()
                faces = self.detector.detectMultiScale(
                    cv2.equalizeHist(gray), 1.08, 3, minSize=(40, 40)
                )
                if len(faces) != 1:
                    self.previous = None
                    self.samples.clear()
                    return None, "Keep one face in view"
                _, _, w, h = faces[0]
                motion = (
                    None
                    if self.previous is None or self.previous.shape != gray.shape
                    else float(cv2.absdiff(gray, self.previous).mean() / 255)
                )
                self.previous = gray
                self.samples.append(
                    dict(
                        face_presence=1.0,
                        face_area_ratio=float(w * h) / gray.size,
                        brightness=gray.mean() / 255,
                        motion=motion,
                    )
                )
                path = artifact("visual_model_standalone_best")
                bundle = load(path if path.exists() else artifact("visual_model"))
                stats = {}
                for key in self.samples[-1]:
                    xs = [r[key] for r in self.samples if r[key] is not None]
                    if xs:
                        stats[key + "_mean"] = np.mean(xs)
                        stats[key + "_std"] = np.std(xs)
                cols = bundle["feature_columns"]
                if any(c not in stats for c in cols):
                    return None, (
                        "Collecting frames"
                        if len(self.samples) < 2
                        else "Visual feature extractor mismatch"
                    )
                x = np.array([[stats[c] for c in cols]])
                for key in ("imputer", "scaler"):
                    if bundle.get(key) is not None:
                        x = bundle[key].transform(x)
                return probability(bundle["model"], x), "Tracking"
            except Exception as err:
                logger.warning("Visual score omitted (%s)", type(err).__name__)
                return None, "Visual inference unavailable"


def safety(text):
    s = text.lower().replace("’", "'")
    return any(
        k in s for k in (*cbt.CRITICAL_SUICIDE_TRIGGERS, *cbt.PASSIVE_IDEATION_MARKERS)
    )


def fuse(t, a, v, gate):
    if a is not None and v is not None and gate is not None:
        return (
            probability(gate, np.array([[t, a, v]])),
            "Gatekeeper (text, audio, visual)",
        )
    for key, p in [("audio", a), ("visual", v)]:
        path = artifact("gatekeeper_text_" + key)
        if p is not None and path.is_file():
            return (
                probability(load(path), np.array([[t, p]])),
                "Gatekeeper (text + " + key + ")",
            )
    if a is not None:
        # Repository's two-channel weights, selected using the model's text score
        # rather than the legacy keyword flag. Never create an absent probability.
        weight = 0.15 if t < 0.4 else 0.35
        return (
            (1 - weight) * t + weight * a,
            f"Two-channel weighting: text {1-weight:.0%}, audio {weight:.0%}.",
        )
    return t, "Text classifier only. No compatible fusion model for these inputs."


def route(p, override=False):
    return GUARD if override or p >= 0.75 else THER if p >= 0.4 else COMP


class WebEngine(NeuroShiftInteractiveEngine):
    """Use the repository's process_turn and dialogue history with web-safe overrides."""

    def _load_session_memory(self):
        return {}

    def _save_session_memory(self):
        pass

    def __init__(self):
        self.web_managed = True
        super().__init__(dev_mode=True)
        gate = artifact("gatekeeper_late_fusion")
        self.gatekeeper_model = None
        if gate.is_file():
            try:
                self.gatekeeper_model = load(gate)
            except Exception:
                logger.error("Gatekeeper could not load. Full fusion disabled.")
        self.visual = Visual()
        self.lock = threading.Lock()
        self.last = time.monotonic()
        self.p_text = None
        self.override = False

    def evaluate_distress(self, user_text="", p_audio=None, p_visual=None):
        self.override = safety(user_text)
        self.p_text = None
        try:
            self.p_text = text_probability(user_text)
            score, reason = fuse(self.p_text, p_audio, p_visual, self.gatekeeper_model)
        except Exception as err:
            logger.error("Model inference failed (%s)", type(err).__name__)
            if self.override:
                return None, GUARD, "Rule 0 safety override. Model unavailable."
            raise problem(
                503,
                "Text or fusion model unavailable. Check the server model configuration.",
            )
        if self.override:
            reason = "Rule 0 safety override. " + reason
        self.post_distress = score
        if self.baseline_distress is None:
            self.baseline_distress = score
        return score, route(score, self.override), reason

    def generate_therapy_response(self, user_text, mode):
        # No desktop playback, shared session file, numeric fallbacks or terminal action menus.
        if mode == GUARD:
            return "I’m concerned about your safety. Are you in immediate danger? Please reach out to someone you trust who can stay with you. If you might act on these thoughts now, contact local emergency services immediately."
        instruction = (
            "Have a warm natural conversation. Do not offer therapy, exercises, puzzles, religious reflections, tasks, rest or activity menus."
            if mode == COMP
            else "Offer empathetic CBT-informed support with consent. If useful, offer one optional grounding step. The web app handles activity cards. Do not list a menu or invent scripture."
        )
        messages = [
            {
                "role": "system",
                "content": "You are NeuroShift, a supportive AI companion. Do not diagnose or claim to be a clinician. Reply in clear English, briefly and sensitively. Understand English and Roman Urdu. "
                + instruction,
            }
        ]
        for turn in self.dialogue_history:
            messages.extend(
                [
                    {"role": "user", "content": turn["user"]},
                    {"role": "assistant", "content": turn["ai"]},
                ]
            )
        messages.append({"role": "user", "content": user_text})
        try:
            reply = (
                GROQ.chat.completions.create(
                    model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    messages=messages,
                    temperature=0.55,
                    max_tokens=300,
                )
                .choices[0]
                .message.content.strip()
            )
            if reply:
                return reply
        except Exception as err:
            logger.warning("Groq unavailable (%s)", type(err).__name__)
        raise problem(502, "The response service is unavailable. Please retry.")


sessions = {}
guard = threading.Lock()


def expire():
    with guard:
        for key, s in list(sessions.items()):
            if time.monotonic() - s.last > 1800 and not s.lock.locked():
                sessions.pop(key, None)


def get_session(key):
    with guard:
        if key not in sessions:
            if len(sessions) >= 128:
                raise problem(503, "Session capacity reached.")
            sessions[key] = WebEngine()
        s = sessions[key]
        s.last = time.monotonic()
        return s


@asynccontextmanager
async def lifespan(app):
    from fetch_models import prepare

    await asyncio.to_thread(prepare, MODELS)
    if os.getenv("HF_REPO_ID"):
        # Fail deployment on incompatible text artifacts rather than serving fake scores.
        await asyncio.to_thread(text_probability, "NeuroShift startup check")

    async def cleanup():
        while True:
            await asyncio.sleep(60)
            expire()

    task = asyncio.create_task(cleanup())
    try:
        yield
    finally:
        task.cancel()
        sessions.clear()


app = FastAPI(title="NeuroShift", lifespan=lifespan, docs_url=None, redoc_url=None)
origins = [
    s.strip().rstrip("/") for s in os.getenv("CORS_ORIGINS", "").split(",") if s.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type"],
)


requests = deque()


@app.middleware("http")
async def limits(req: Request, call_next):
    if req.url.path.startswith("/api/"):
        if req.url.path == "/api/chat" and req.method == "POST":
            now = time.monotonic()
            while requests and requests[0] < now - 60:
                requests.popleft()
            if len(requests) >= int(os.getenv("CHAT_RPM", "60")):
                return JSONResponse(
                    {"detail": "Chat is busy. Please try again shortly."}, 429
                )
            requests.append(now)
        origin = req.headers.get("origin")
        if (
            origin
            and origin not in origins
            and origin
            not in (
                "https://" + req.headers.get("host", ""),
                "http://" + req.headers.get("host", ""),
            )
        ):
            return JSONResponse({"detail": "Origin not allowed"}, 403)
        if req.method == "POST" and not req.headers.get("content-length", "").isdigit():
            return JSONResponse({"detail": "Length required"}, 411)
        if int(req.headers.get("content-length", "0")) > 26 * 1024**2:
            return JSONResponse({"detail": "Request too large"}, 413)
    response = await call_next(req)
    if req.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def read(part, limit):
    if part is None:
        return None
    data = part.file.read(limit + 1)
    if len(data) > limit:
        raise problem(413, "Media exceeds the supported size.")
    return data or None


class Result(BaseModel):
    AI_Response: str
    Score: float | None = Field(ge=0, le=1)
    Mode: Literal["COMPANION_MODE", "THERAPEUTICS_MODE", "GUARDIAN_MODE"]
    P_text: float | None = Field(ge=0, le=1)
    P_audio: float | None = Field(ge=0, le=1)
    P_visual: float | None = Field(ge=0, le=1)
    Reason: str
    Transcript: str
    Rule0: bool


@app.get("/api/health")
def health():
    return {
        "text": artifact("best_text_classifier").is_file() or artifact("text_model").exists()
        or (
            artifact("mental_bert_linear_head").exists()
            and (MODELS / "mental_bert").is_dir()
        ),
        "decoder": bool(shutil.which("ffmpeg")),
        "audio": artifact("audio_model").exists(),
        "visual": bool(os.getenv("VISUAL_ADAPTER"))
        or any(
            artifact(n).exists()
            for n in ("visual_model", "visual_model_standalone_best")
        ),
        "gatekeeper": artifact("gatekeeper_late_fusion").exists(),
    }


@app.post("/api/reset")
def reset(session_id: UUID = Form(...)):
    with guard:
        sessions.pop(session_id, None)
    return {"reset": True}


@app.post("/api/visual")
def visual(
    session_id: UUID = Form(...),
    camera_id: UUID = Form(...),
    frame: UploadFile = File(...),
):
    value, status = get_session(session_id).visual.score(
        read(frame, 512 * 1024), camera_id
    )
    return {"P_visual": value, "status": status}


@app.post("/api/chat", response_model=Result)
def chat(
    session_id: UUID = Form(...),
    text: str = Form("", max_length=6000),
    audio: UploadFile | None = File(None),
    frame: UploadFile | None = File(None),
    camera_id: UUID | None = Form(None),
):
    engine = get_session(session_id)
    if not engine.lock.acquire(blocking=False):
        raise problem(409, "Previous turn still in progress.")
    try:
        text = text.strip()
        transcript = ""
        a = v = None
        notes = []
        if not safety(text):
            data = read(audio, 24 * 1024**2)
            if data:
                try:
                    transcript, a = voice(data)
                except HTTPException:
                    if not text:
                        raise
                    notes.append("Voice unavailable.")
                if a is None:
                    notes.append("Audio omitted.")
            if frame and not safety(transcript):
                v, status = engine.visual.score(read(frame, 512 * 1024), camera_id)
                if v is None:
                    notes.append(status + ".")
        message = "\n".join(filter(None, [text, transcript]))
        if not message:
            raise problem(422, "Enter a message or record speech.")
        if len(message) > 10000:
            raise problem(413, "Please use a shorter voice message.")
        result = engine.process_turn(message, p_audio=a, p_visual=v)
        return Result(
            AI_Response=result["Reply"],
            Score=result["Score"],
            Mode=result["Mode"],
            P_text=engine.p_text,
            P_audio=a,
            P_visual=v,
            Reason=" ".join([result["Reason"], *notes]),
            Transcript=transcript,
            Rule0=engine.override,
        )
    finally:
        engine.lock.release()


dist = ROOT / "frontend" / "dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
