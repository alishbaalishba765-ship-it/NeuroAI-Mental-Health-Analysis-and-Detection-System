"""Stage only trusted inference artifacts. No repository scripts are executed."""

import os
from pathlib import Path

FILES = (
    "best_text_classifier",
    "text_model",
    "text_vectorizer",
    "audio_model",
    "visual_model_standalone_best",
    "visual_model",
    "gatekeeper_late_fusion",
    "gatekeeper_text_audio",
    "gatekeeper_text_visual",
    "mental_bert_linear_head",
)


def prepare(folder: Path):
    repo = os.getenv("HF_REPO_ID", "").strip()
    if not repo:
        return  # Existing disk installations
    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_REPO_ID requires a private read-only HF_TOKEN.")
    from huggingface_hub import snapshot_download

    names = {k: os.getenv(k.upper() + "_FILE", k + ".joblib") for k in FILES}
    if any(Path(v).name != v or not v.endswith(".joblib") for v in names.values()):
        raise RuntimeError("Use simple .joblib filenames at the model repository root.")
    folder.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo,
        repo_type="model",
        token=token,
        revision=os.getenv("HF_REVISION") or "main",
        local_dir=str(folder),
        allow_patterns=[*names.values(), "mental_bert/*"],
        max_workers=1,
    )
    if (folder / names["best_text_classifier"]).is_file():
        return
    if not (folder / names["text_model"]).is_file() and not (
        (folder / names["mental_bert_linear_head"]).is_file()
        and (folder / "mental_bert").is_dir()
    ):
        raise RuntimeError(
            "Missing text model. Check the model repository root and filenames."
        )
