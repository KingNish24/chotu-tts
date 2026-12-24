from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .vi_g2p import is_vietnamese_voice, phonemize_vi, region_of


def is_british_voice(voice: str) -> bool:
    # HF convention: bf_* / bm_* are British voices.
    return voice.startswith(("bf_", "bm_"))


@lru_cache(maxsize=2)
def _get_g2p(british: bool):
    try:
        import uccharan  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Text-to-phoneme dependency missing. Install with `pip install chotu-tts[onnx]` "
            "(or add uccharan)."
        ) from e

    lang = "en-gb" if british else "en-us"

    def phonemize(text: str) -> str:
        return uccharan.phonemize(text, lang, profile="kokoro")

    return phonemize


def text_to_phoneme_ids(text: str, vocab_path: str | Path, voice: str) -> list[int]:
    """Convert text to Chotu v0.3 phoneme IDs (BOS + phonemes + EOS)."""
    text = " ".join(text.strip().split())
    if not text:
        raise ValueError("Text is empty.")

    vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    if is_vietnamese_voice(voice):
        if "ɗ" not in vocab:
            raise ValueError("Vietnamese voices need the vocab.json exported with the Vietnamese model.")
        ipa = phonemize_vi(text, region_of(voice))
    else:
        ipa = _get_g2p(is_british_voice(voice))(text)

    ids: list[int] = [0]  # BOS
    for ch in ipa:
        if ch in vocab:
            ids.append(int(vocab[ch]))
    ids.append(0)  # EOS

    if len(ids) <= 2:
        raise ValueError(
            "No phonemes were produced for the input text. "
            "Check that the text language matches the voice."
        )
    return ids
