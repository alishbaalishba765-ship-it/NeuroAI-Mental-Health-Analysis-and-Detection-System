"""Isolated integration tests. No external requests, personal data or production weights."""

import os, unittest, tempfile, subprocess
from unittest.mock import patch, Mock
from pathlib import Path
from uuid import uuid4
from types import SimpleNamespace
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from fastapi.testclient import TestClient

os.environ.setdefault("GROQ_API_KEY", "offline-test-only")
import api


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.enterContext(patch.object(api, "MODELS", self.path))
        texts = ["apple", "pear", "banana", "peach"]
        vec = TfidfVectorizer().fit(texts)
        model = LogisticRegression().fit(vec.transform(texts), [0, 1, 0, 1])
        joblib.dump(model, self.path / "text_model.joblib")
        joblib.dump(vec, self.path / "text_vectorizer.joblib")
        self.groq = self.enterContext(patch.object(api, "GROQ"))
        self.groq.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="test"))]
        )
        self.groq.audio.transcriptions.create.return_value = SimpleNamespace(
            text="apple"
        )
        self.client = self.enterContext(TestClient(api.app))
        self.data = {"session_id": str(uuid4()), "text": "apple"}

    def test_chat_history_reset(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        for _ in range(2):
            r = self.client.post("/api/chat", data=self.data)
            self.assertEqual(r.status_code, 200, r.text)
            d = r.json()
            self.assertEqual(d["Score"], d["P_text"])
            self.assertIsNone(d["P_visual"])
            self.assertIsNone(d["P_audio"])
        self.assertEqual(
            len(self.groq.chat.completions.create.call_args.kwargs["messages"]), 4
        )
        other = dict(self.data, session_id=str(uuid4()))
        self.client.post("/api/chat", data=other)
        self.assertEqual(
            len(self.groq.chat.completions.create.call_args.kwargs["messages"]), 2
        )
        self.assertTrue(self.client.post("/api/reset", data=self.data).json()["reset"])
        self.assertEqual(len(api.sessions), 1)

    def test_guardian(self):
        with patch.object(api, "text_probability", side_effect=ValueError()):
            r = self.client.post(
                "/api/chat", data=dict(self.data, text="I want to die")
            )
            self.assertEqual(r.json()["Mode"], api.GUARD)
            self.assertIsNone(r.json()["Score"])
            self.groq.chat.completions.create.assert_not_called()
            self.assertEqual(
                self.client.post("/api/chat", data=self.data).status_code, 503
            )

    def test_media(self):
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "anullsrc",
                "-t",
                "1",
                "-c:a",
                "libopus",
                "-f",
                "webm",
                "pipe:1",
            ]
        )
        with patch.object(api, "acoustic", side_effect=ValueError()):
            r = self.client.post(
                "/api/chat",
                data=dict(self.data, text=""),
                files={"audio": ("voice.webm", raw, "audio/webm")},
            )
            self.assertEqual(r.status_code, 200, r.text)
            self.assertIsNone(r.json()["P_audio"])
            self.assertEqual(r.json()["Transcript"], "apple")
            self.assertEqual(r.json()["P_text"], r.json()["Score"])
        import cv2, numpy as np

        photo = cv2.imencode(".jpg", np.zeros((64, 64, 3), np.uint8))[1].tobytes()
        r = self.client.post(
            "/api/visual",
            data=dict(self.data, camera_id=str(uuid4())),
            files={"frame": ("frame.jpg", photo, "image/jpeg")},
        )
        self.assertIsNone(r.json()["P_visual"])
        self.assertEqual(r.json()["status"], "Keep one face in view")

    def test_gatekeeper(self):
        model = LogisticRegression().fit([[0, 0, 0], [1, 1, 1]], [0, 1])
        self.assertEqual(
            api.fuse(0.4, 0.2, 0.6, model)[0],
            model.predict_proba([[0.4, 0.2, 0.6]])[0, 1],
        )
        self.assertEqual(api.fuse(0.2, None, None, model)[0], 0.2)
        self.assertEqual(
            [api.route(x) for x in [0.39, 0.4, 0.749, 0.75]],
            [api.COMP, api.THER, api.THER, api.GUARD],
        )

    def test_bad_origin(self):
        self.assertEqual(
            self.client.post(
                "/api/chat",
                data=self.data,
                headers={"origin": "https://untrusted.invalid"},
            ).status_code,
            403,
        )
