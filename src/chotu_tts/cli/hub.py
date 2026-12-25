from __future__ import annotations

import os
import urllib.request
from pathlib import Path

from .config import CTTS_FILES, DEFAULT_PT_FILE, HF_REPO_ID, ONNX_FILES, VERSION


def _cache_dir(repo_id: str) -> Path:
    base = Path(os.environ.get("CHOTU_CACHE_DIR") or (Path.home() / ".cache" / "chotu-tts"))
    return base / repo_id.replace("/", "--")


def _find_in_hf_cache(filename: str, repo_id: str) -> Path | None:
    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    snaps = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not snaps.is_dir():
        return None
    for snap in sorted(snaps.iterdir(), reverse=True):
        cand = snap / filename
        if cand.is_file():
            return cand
    return None


def fetch_file(filename: str, repo_id: str = HF_REPO_ID, revision: str | None = None) -> Path:
    """Download a file from HF Hub via stdlib urllib (zero huggingface_hub startup cost)."""
    # 1. Check local chotu-tts cache first
    local = _cache_dir(repo_id) / filename
    if local.is_file():
        return local
    # 2. Reuse existing huggingface_hub cache snapshot if present (offline/fast!)
    if revision is None:
        cached = _find_in_hf_cache(filename, repo_id)
        if cached is not None:
            return cached
    # 3. Direct HTTP download via stdlib urllib
    rev = revision or "main"
    url = f"https://huggingface.co/{repo_id}/resolve/{rev}/{filename}"
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_suffix(local.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "chotu-tts"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        while chunk := resp.read(65536):
            out.write(chunk)
    tmp.replace(local)
    return local


def resolve_onnx_name(choice: str = "int8_mm") -> str:
    if choice in ONNX_FILES:
        return ONNX_FILES[choice]
    # Allow passing an actual filename.
    if choice.endswith(".onnx"):
        return choice
    raise ValueError(f"Unknown ONNX model choice: {choice}. Options: {sorted(ONNX_FILES)}")


def resolve_voice_file(voice: str) -> str:
    name = voice if voice.endswith(".bin") else f"{voice}.bin"
    return f"voices/{name}"


def resolve_ctts_voice_file(voice: str) -> str:
    name = voice if voice.endswith(".bin") else f"{voice}.bin"
    return f"voices_ctts/{name}"


def resolve_ctts_name(choice: str = "int8") -> str:
    if choice in CTTS_FILES:
        return CTTS_FILES[choice]
    if choice.endswith(".ctts"):
        return choice
    raise ValueError(f"Unknown CTTS model choice: {choice}. Options: {sorted(CTTS_FILES)}")


def get_ctts_model_path(choice: str = "int8", repo_id: str = HF_REPO_ID) -> Path:
    return fetch_file(resolve_ctts_name(choice), repo_id=repo_id)


def get_onnx_model_path(choice: str = "int8_mm", repo_id: str = HF_REPO_ID) -> Path:
    return fetch_file(resolve_onnx_name(choice), repo_id=repo_id)


def get_pt_model_path(repo_id: str = HF_REPO_ID) -> Path:
    return fetch_file(DEFAULT_PT_FILE, repo_id=repo_id)


def get_vocab_path(repo_id: str = HF_REPO_ID) -> Path:
    return fetch_file("vocab.json", repo_id=repo_id)


def get_config_path(repo_id: str = HF_REPO_ID) -> Path:
    return fetch_file("config.json", repo_id=repo_id)


def get_voice_path(voice: str, repo_id: str = HF_REPO_ID) -> Path:
    return fetch_file(resolve_voice_file(voice), repo_id=repo_id)


def get_ctts_voice_path(voice: str, repo_id: str = HF_REPO_ID) -> Path:
    return fetch_file(resolve_ctts_voice_file(voice), repo_id=repo_id)


def get_model_version_label() -> str:
    # Hardcoded for now per v0.3 plan.
    return VERSION
