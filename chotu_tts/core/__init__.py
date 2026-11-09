"""Core shared primitives for Chotu TTS (G2P, XSA, DSP, MASAligner, WeSpeaker, ONNX Opt)."""

from __future__ import annotations

from chotu_tts.core.g2p import (
    ID_TO_PHONEME,
    PAD_ID,
    VOCAB,
    VOCAB_SIZE,
    WORD_OVERRIDES,
    espeak_to_misaki,
    normalize_text,
    phonemes_to_ids,
    text_to_ids,
    text_to_phonemes,
)

__all__ = [
    "VOCAB",
    "ID_TO_PHONEME",
    "VOCAB_SIZE",
    "PAD_ID",
    "WORD_OVERRIDES",
    "normalize_text",
    "espeak_to_misaki",
    "text_to_phonemes",
    "phonemes_to_ids",
    "text_to_ids",
]
