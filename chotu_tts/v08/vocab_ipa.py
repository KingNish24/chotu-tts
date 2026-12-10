"""Universal IPA vocabulary (256 slots) and multilingual eSpeak-NG G2P for Chotu TTS v0.8.

Preserves 100% of v0.1-v0.7 Kokoro/Misaki token IDs (`0..178`), appends the exact 45 extra IPA
symbols discovered by probing all 140 eSpeak-NG voices (`179..223`), reserves `224..254` as spare
slots, and uses `255` as `PAD_ID_V08`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Mapping

from chotu_tts.core.g2p import VOCAB as BASE_VOCAB
from chotu_tts.core.g2p import normalize_text, text_to_phonemes

VOCAB_SIZE_V08: int = 256
PAD_ID_V08: int = 255
NUM_LANGS_V08: int = 32
UNIVERSAL_LANG_ID: int = 0

# Exact 18 Tier-2 core languages (lang_id 1..18; lang_id=0 is universal zero-shot fallback)
TIER2_LANGS: tuple[str, ...] = (
    "en",
    "es",
    "fr",
    "de",
    "it",
    "pt",
    "nl",
    "pl",
    "hi",
    "bn",
    "ta",
    "te",
    "mr",
    "ur",
    "ru",
    "ar",
    "tr",
    "ko",
)

LANG_TO_ID: dict[str, int] = {
    "universal": UNIVERSAL_LANG_ID,
    **{lang: idx for idx, lang in enumerate(TIER2_LANGS, start=1)},
}
ID_TO_LANG: dict[int, str] = {v: k for k, v in LANG_TO_ID.items()}

# Short ISO / regional code -> eSpeak-NG voice code
ESPEAK_LANG_MAP: dict[str, str] = {
    "en": "en-us",
    "en-us": "en-us",
    "en-gb": "en-gb",
    "es": "es",
    "es-419": "es-419",
    "fr": "fr-fr",
    "fr-fr": "fr-fr",
    "de": "de",
    "it": "it",
    "pt": "pt-br",
    "pt-br": "pt-br",
    "pt-pt": "pt",
    "nl": "nl",
    "pl": "pl",
    "hi": "hi",
    "bn": "bn",
    "ta": "ta",
    "te": "te",
    "mr": "mr",
    "ur": "ur",
    "gu": "gu",
    "kn": "kn",
    "ml": "ml",
    "pa": "pa",
    "ne": "ne",
    "ru": "ru",
    "uk": "uk",
    "ar": "ar",
    "tr": "tr",
    "ko": "ko",
    "ja": "ja",
    "zh": "cmn",
    "zh-cn": "cmn",
    "cmn": "cmn",
    "yue": "yue",
    "vi": "vi",
    "id": "id",
    "ms": "ms",
    "th": "th",
    "sv": "sv",
    "da": "da",
    "nb": "nb",
    "fi": "fi",
    "cs": "cs",
    "ro": "ro",
    "hu": "hu",
    "el": "el",
    "he": "he",
    "fa": "fa",
    "sw": "sw",
}

# Exact 45 missing eSpeak-NG IPA symbols covering 100% of all 140 eSpeak-NG voices
# Appended at IDs 179..223 (preserving base Kokoro/Misaki IDs 0..178 intact).
EXTRA_IPA_45: tuple[str, ...] = tuple(
    "#+-12456NXZ[`g"
    "\u00a1\u00bf\u00e4\u0127\u0257\u0258\u026b\u026c\u026d\u0271\u0275"
    "\u0280\u0289\u028d\u028f\u0290\u0291\u0295\u02e4\u030a\u031d\u031e"
    "\u0329\u032a\u032f\u033a\u033b\u0361\u03a6\u03b5\u207f"
)

_ESPEAK_LIB_CONFIGURED: bool = False
_ESPEAK_BACKEND_CACHE: dict[str, object] = {}


def build_universal_ipa_vocab(base_vocab: Mapping[str, int] | None = None) -> dict[str, int]:
    """Build the 256-slot v0.8 Universal IPA vocabulary.

    Preserves all existing IDs `0..178` from `base_vocab` (defaults to `chotu_tts.core.g2p.VOCAB`),
    appends `EXTRA_IPA_45` starting at ID `179..223`, leaves `224..254` spare, and reserves
    `255` as `PAD_ID_V08`.
    """
    vocab: dict[str, int] = dict(BASE_VOCAB if base_vocab is None else base_vocab)
    next_id = 179
    used_ids = set(vocab.values())
    for sym in EXTRA_IPA_45:
        if sym in vocab:
            continue
        while next_id in used_ids:
            next_id += 1
        if next_id >= PAD_ID_V08:
            raise ValueError(
                f"Universal IPA vocab overflow: next_id={next_id} reached PAD_ID_V08={PAD_ID_V08}"
            )
        vocab[sym] = next_id
        used_ids.add(next_id)
        next_id += 1
    return vocab


def load_universal_ipa_vocab(vocab_path: str | Path | None = None) -> dict[str, int]:
    """Load a base `vocab.json` (e.g. `v04_data/vocab.json`) and extend it to v0.8 Universal IPA."""
    if vocab_path is None:
        return build_universal_ipa_vocab(None)
    raw = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    base = {str(k): int(v) for k, v in raw.items()}
    return build_universal_ipa_vocab(base)


UNIVERSAL_IPA_VOCAB: dict[str, int] = build_universal_ipa_vocab()
UNIVERSAL_ID_TO_IPA: dict[int, str] = {v: k for k, v in UNIVERSAL_IPA_VOCAB.items()}


def normalize_lang_code(lang: str | None) -> str:
    """Normalize a language tag to a lowercase short code (e.g. `'en-US' -> 'en'`)."""
    if not lang:
        return "universal"
    code = lang.strip().lower().replace("_", "-")
    if code in LANG_TO_ID:
        return code
    short = code.split("-", 1)[0]
    if short in LANG_TO_ID:
        return short
    return code


def get_lang_id(lang: str | None) -> int:
    """Return the v0.8 language ID (`1..18` for Tier-2 core languages, `0` for universal/zero-shot)."""
    if not lang:
        return UNIVERSAL_LANG_ID
    code = lang.strip().lower().replace("_", "-")
    if code in LANG_TO_ID:
        return LANG_TO_ID[code]
    short = code.split("-", 1)[0]
    return LANG_TO_ID.get(short, UNIVERSAL_LANG_ID)


def resolve_espeak_lang(lang: str | None) -> str:
    """Map a short language code (`en`, `fr`, `pt`, `zh`, ...) to an eSpeak-NG voice name."""
    if not lang:
        return "en-us"
    code = lang.strip().lower().replace("_", "-")
    if code in ESPEAK_LANG_MAP:
        return ESPEAK_LANG_MAP[code]
    short = code.split("-", 1)[0]
    return ESPEAK_LANG_MAP.get(short, code)


def _configure_espeak_loader() -> None:
    global _ESPEAK_LIB_CONFIGURED
    if _ESPEAK_LIB_CONFIGURED:
        return
    try:
        import espeakng_loader  # type: ignore[import-not-found]
        from phonemizer.backend.espeak.wrapper import EspeakWrapper  # type: ignore[import-not-found]

        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        if hasattr(EspeakWrapper, "set_data_path"):
            EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    except Exception:
        pass
    _ESPEAK_LIB_CONFIGURED = True


def _get_espeak_backend(voice: str):
    if voice in _ESPEAK_BACKEND_CACHE:
        return _ESPEAK_BACKEND_CACHE[voice]
    _configure_espeak_loader()
    from phonemizer.backend import EspeakBackend  # type: ignore[import-not-found]

    backend = EspeakBackend(
        language=voice,
        preserve_punctuation=True,
        with_stress=True,
        language_switch="remove-flags",
    )
    _ESPEAK_BACKEND_CACHE[voice] = backend
    return backend


def espeak_phonemize_universal(text: str, lang: str = "en-us") -> str:
    """Phonemize text into Universal IPA using `espeakng_loader` + `phonemizer`."""
    norm = normalize_text(text)
    if not norm:
        return ""
    voice = resolve_espeak_lang(lang)
    try:
        backend = _get_espeak_backend(voice)
        out = backend.phonemize([norm], strip=True)
        ipa = out[0] if out else ""
        return re.sub(r"\s+", " ", ipa).strip()
    except ImportError as exc:
        if voice.startswith("en"):
            return text_to_phonemes(norm, british=(voice == "en-gb"))
        raise ImportError(
            f"Multilingual G2P for lang={lang!r} requires `phonemizer` and `espeakng-loader`."
        ) from exc


def ipa_to_universal_ids(
    ipa: str,
    vocab: Mapping[str, int] | None = None,
) -> list[int]:
    """Map an IPA string to v0.8 Universal IPA token IDs (`0..254`)."""
    table = UNIVERSAL_IPA_VOCAB if vocab is None else vocab
    return [table[ch] for ch in ipa if ch in table]


def text_to_universal_ids(
    text: str,
    lang: str = "en",
    vocab: Mapping[str, int] | None = None,
    use_misaki_for_en: bool = False,
) -> list[int]:
    """Convert text in any eSpeak-NG language to v0.8 Universal IPA token IDs.

    For English (`en`, `en-us`, `en-gb`), defaults to `chotu_tts.core.g2p.text_to_phonemes`
    (Misaki/Chotu mapping) so existing `v04_data` IDs `0..178` remain 100% compatible.
    All non-English languages use `espeak_phonemize_universal`.
    """
    norm = normalize_text(text)
    if not norm:
        return []
    code = lang.strip().lower().replace("_", "-") if lang else "en"
    if use_misaki_for_en and (code == "en" or code.startswith("en-")):
        ipa = text_to_phonemes(norm, british=(code == "en-gb"))
    else:
        ipa = espeak_phonemize_universal(norm, lang=code)
    return ipa_to_universal_ids(ipa, vocab=vocab)


__all__ = [
    "VOCAB_SIZE_V08",
    "PAD_ID_V08",
    "NUM_LANGS_V08",
    "UNIVERSAL_LANG_ID",
    "TIER2_LANGS",
    "LANG_TO_ID",
    "ID_TO_LANG",
    "ESPEAK_LANG_MAP",
    "EXTRA_IPA_45",
    "UNIVERSAL_IPA_VOCAB",
    "UNIVERSAL_ID_TO_IPA",
    "build_universal_ipa_vocab",
    "load_universal_ipa_vocab",
    "normalize_lang_code",
    "get_lang_id",
    "resolve_espeak_lang",
    "espeak_phonemize_universal",
    "ipa_to_universal_ids",
    "text_to_universal_ids",
]
