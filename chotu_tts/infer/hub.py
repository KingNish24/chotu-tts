"""Hugging Face Hub download and voice embedding helpers for Chotu-TTS."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

HF_REPOS: dict[str, str] = {
    "v0.1": "KingNish/Chotu-TTS-v0.1",
    "v0.2": "KingNish/Chotu-TTS-v0.2",
    "v0.3": "KingNish/Chotu-TTS-v0.3",
    "v0.4": "KingNish/Chotu-TTS-v0.4",
    "v0.5": "KingNish/Chotu-TTS-v0.5",
}

DEFAULT_VOICES_8V: list[str] = [
    "af_heart",
    "af_bella",
    "af_nicole",
    "am_adam",
    "am_fenrir",
    "am_michael",
    "bf_emma",
    "bm_lewis",
]

VOICE_DIMS: dict[str, int] = {
    "v0.1": 0,
    "v0.2": 224,
    "v0.3": 224,
    "v0.4": 256,
    "v0.5": 256,
}

VALID_QUANTS: tuple[str, ...] = ("int8_all", "int8_mm", "fp32")


def normalize_version(version: str) -> str:
    """Normalize version strings like '0.5', 'v0.5', or 'chotu_tts_v0_5' to 'v0.5'."""
    v = version.strip().lower()
    if v.startswith("chotu_tts_"):
        v = v[len("chotu_tts_") :]
    v = v.replace("_", ".")
    if not v.startswith("v"):
        v = f"v{v}"
    if v not in HF_REPOS:
        raise ValueError(f"Unsupported Chotu-TTS version '{version}'. Expected one of {sorted(HF_REPOS)}.")
    return v


def get_hf_repo(version: str) -> str:
    """Return the Hugging Face repo ID for a given Chotu-TTS version."""
    v = normalize_version(version)
    try:
        from chotu_tts.models.registry import MODEL_SPECS

        spec = MODEL_SPECS.get(v)
        if spec is not None:
            repo = getattr(spec, "hf_repo", None) or getattr(spec, "repo_id", None)
            if repo:
                return str(repo)
    except Exception:
        pass
    return HF_REPOS[v]


def onnx_filename(version: str, quant: str = "int8_all") -> str:
    """Return the canonical ONNX filename for a version and quantization level."""
    v = normalize_version(version)
    slug = v.replace(".", "_")
    if v == "v0.1":
        if quant in ("int8_all", "int8_mm", "int8"):
            return "chotu_tts_v0_1_int8.onnx"
        if quant == "fp32":
            return "chotu_tts_v0_1_fp32.onnx"
    if quant not in VALID_QUANTS:
        raise ValueError(f"Unsupported quant '{quant}'. Expected one of {VALID_QUANTS}.")
    return f"chotu_tts_{slug}_{quant}.onnx"


def _hf_download(repo_id: str, filename: str, cache_dir: str | Path | None = None) -> Path:
    from huggingface_hub import hf_hub_download

    kwargs: dict[str, Any] = {"repo_id": repo_id, "filename": filename}
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)
    return Path(hf_hub_download(**kwargs))


def download_model(
    version: str = "v0.5",
    quant: str = "int8_all",
    model_path: str | Path | None = None,
    repo_id: str | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Resolve a local ONNX path or download the model from Hugging Face Hub."""
    if model_path is not None:
        p = Path(model_path).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Local ONNX model not found: {p}")
        return p

    v = normalize_version(version)
    repo = repo_id or get_hf_repo(v)
    filename = onnx_filename(v, quant=quant)

    try:
        return _hf_download(repo, filename, cache_dir=cache_dir)
    except Exception as exc:
        # v0.1 is distributed as chotu_tts_v0_1_int8.zip on HF Hub
        if v == "v0.1" and filename.endswith(".onnx"):
            zip_name = filename[:-5] + ".zip"
            zip_path = _hf_download(repo, zip_name, cache_dir=cache_dir)
            extract_dir = zip_path.parent / f"{zip_path.stem}_extracted"
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                onnx_members = [m for m in zf.namelist() if m.endswith(".onnx")]
                if not onnx_members:
                    raise FileNotFoundError(f"No .onnx file found inside {zip_path}") from exc
                target = extract_dir / Path(onnx_members[0]).name
                if not target.exists():
                    target.write_bytes(zf.read(onnx_members[0]))
                return target
        raise


def list_voices(
    version: str = "v0.5",
    repo_id: str | None = None,
    cache_dir: str | Path | None = None,
) -> list[str]:
    """List available preset voice names for a Chotu-TTS version."""
    v = normalize_version(version)
    if v == "v0.1":
        return []

    repo = repo_id or get_hf_repo(v)
    try:
        idx_path = _hf_download(repo, "voices/index.json", cache_dir=cache_dir)
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        entries = data["voices"] if isinstance(data, dict) and "voices" in data else data
        names: list[str] = []
        if isinstance(entries, list):
            for item in entries:
                if isinstance(item, str):
                    names.append(item)
                elif isinstance(item, dict):
                    vid = item.get("id") or item.get("name") or item.get("file", "").removesuffix(".bin")
                    if vid:
                        names.append(str(vid))
        if names:
            return names
    except Exception:
        pass

    if v in ("v0.2", "v0.3"):
        return list(DEFAULT_VOICES_8V)
    return list(DEFAULT_VOICES_8V)


def _read_voice_file(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Voice file not found: {path}")
    if path.suffix.lower() == ".npy":
        arr = np.load(path).astype(np.float32).reshape(-1)
    else:
        arr = np.fromfile(path, dtype="<f4")
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"Invalid voice embedding in {path} (size={arr.size})")
    return arr


def load_voice_embedding(
    version: str = "v0.5",
    voice: str | None = None,
    voice_path: str | Path | None = None,
    repo_id: str | None = None,
    cache_dir: str | Path | None = None,
) -> np.ndarray | None:
    """Load a float32 speaker/voice embedding (.bin or .npy) from disk or HF Hub."""
    v = normalize_version(version)
    if v == "v0.1":
        return None

    if voice_path is not None:
        return _read_voice_file(Path(voice_path).expanduser())

    if voice is not None:
        candidate = Path(voice).expanduser()
        if candidate.exists() and candidate.is_file():
            return _read_voice_file(candidate)

    voice_name = voice
    if not voice_name:
        voices = list_voices(v, repo_id=repo_id, cache_dir=cache_dir)
        voice_name = voices[0] if voices else "af_heart"

    if voice_name.endswith(".bin"):
        voice_name = voice_name[:-4]

    repo = repo_id or get_hf_repo(v)
    bin_path = _hf_download(repo, f"voices/{voice_name}.bin", cache_dir=cache_dir)
    return _read_voice_file(bin_path)
