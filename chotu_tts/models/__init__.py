"""Chotu TTS model registry and v0.1-v0.5 PyTorch architectures."""

from __future__ import annotations

from chotu_tts.models.registry import MODEL_SPECS, ModelSpec, build_model, get_model_spec

__all__ = [
    "ModelSpec",
    "MODEL_SPECS",
    "get_model_spec",
    "build_model",
]
