"""Chotu TTS v0.5 Architecture: 1.12M Zero-Shot Multi-Speaker Streaming TTS.

Expands v0.4 with:
  - d_dec=192 (4 heads x 48d, dec_kv [4, 2, 1, 4, 40, 48])
  - film_hidden=64, lora_rank=16
  - voc_mid_dim=240, noise_bank_len=8192
  - Exact 1,120,043 ONNX params, < 1.30 MB INT8-ALL, 0 ConvInteger.
"""

from __future__ import annotations

from dataclasses import dataclass

from chotu_tts.models.v04 import (
    ChotuV04Config,
    ChotuV04Model,
    ChotuV04Predictor,
    ChotuV04Vocoder,
    StreamingChotuV04TTS,
)


@dataclass
class ChotuV05Config(ChotuV04Config):
    """Configuration for Chotu TTS v0.5 (1.12M ONNX params, d_dec=192, 1.30 MB INT8)."""

    dec_dim: int = 192
    film_hidden: int = 64
    lora_rank: int = 16
    voc_mid_dim: int = 240
    noise_bank_len: int = 8192


StreamingChotuV05TTS = StreamingChotuV04TTS


class ChotuV05Model(ChotuV04Model):
    """Chotu TTS v0.5 model (1,120,043 ONNX params, d_dec=192, WeSpeaker 256d zero-shot)."""

    def __init__(self, config: ChotuV05Config | None = None) -> None:
        super().__init__(config=config or ChotuV05Config())


__all__ = [
    "ChotuV05Config",
    "ChotuV05Model",
    "ChotuV04Predictor",
    "ChotuV04Vocoder",
    "StreamingChotuV05TTS",
]
