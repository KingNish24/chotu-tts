"""Chotu TTS: Ultra-compact (<1.5 MB) streaming & zero-shot voice-cloning TTS."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from chotu_tts.models.registry import MODEL_SPECS, ModelSpec, build_model, get_model_spec

if TYPE_CHECKING:
    from chotu_tts.infer.engine import ChotuTTS

__version__ = "0.5.0"

__all__ = [
    "__version__",
    "MODEL_SPECS",
    "ModelSpec",
    "get_model_spec",
    "build_model",
    "ChotuTTS",
]


def __getattr__(name: str) -> Any:
    if name == "ChotuTTS":
        from chotu_tts.infer.engine import ChotuTTS

        return ChotuTTS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
