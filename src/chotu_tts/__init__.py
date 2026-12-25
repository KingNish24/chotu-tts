"""Chotu-TTS: small, fast, streaming text-to-speech."""

from __future__ import annotations

from ._version import __version__

from .cli.hub import (
    get_config_path,
    get_ctts_model_path,
    get_ctts_voice_path,
    get_onnx_model_path,
    get_pt_model_path,
    get_vocab_path,
    get_voice_path,
)

__all__ = [
    "__version__",
    "CttsBackend",
    "OnnxBackend",
    "TorchBackend",
    "get_config_path",
    "get_ctts_model_path",
    "get_ctts_voice_path",
    "get_onnx_model_path",
    "get_pt_model_path",
    "get_vocab_path",
    "get_voice_path",
]


def __getattr__(name: str):
    if name == "CttsBackend":
        from .inference.ctts import CttsBackend

        return CttsBackend
    if name == "OnnxBackend":
        from .inference.onnx import OnnxBackend

        return OnnxBackend
    if name == "TorchBackend":
        from .inference.torch import TorchBackend

        return TorchBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
