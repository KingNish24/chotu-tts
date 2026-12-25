from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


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


@lru_cache(maxsize=4)
def _load_vocab(vocab_path: str) -> dict[str, int]:
    return json.loads(Path(vocab_path).read_text(encoding="utf-8"))


def text_to_phoneme_ids(text: str, vocab_path: str | Path, voice: str) -> list[int]:
    """Convert text to Chotu v0.3 phoneme IDs (BOS + phonemes + EOS)."""
    text = " ".join(text.strip().split())
    if not text:
        raise ValueError("Text is empty.")

    vocab = _load_vocab(str(vocab_path))
    g2p = _get_g2p(is_british_voice(voice))
    ipa = g2p(text)

    ids: list[int] = [0]  # BOS
    for ch in ipa:
        if ch in vocab:
            ids.append(int(vocab[ch]))
    ids.append(0)  # EOS

    if len(ids) <= 2:
        raise ValueError(
            "No phonemes were produced for the input text. "
            "Check the text language/content (English expected for v0.3)."
        )
    return ids
