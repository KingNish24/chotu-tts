"""Chotu TTS v0.8 Multilingual components: Universal IPA vocabulary, language IDs, and G2P."""

from __future__ import annotations

from chotu_tts.v08.vocab_ipa import (
    ESPEAK_LANG_MAP,
    EXTRA_IPA_45,
    ID_TO_LANG,
    LANG_TO_ID,
    NUM_LANGS_V08,
    PAD_ID_V08,
    TIER2_LANGS,
    UNIVERSAL_ID_TO_IPA,
    UNIVERSAL_IPA_VOCAB,
    UNIVERSAL_LANG_ID,
    VOCAB_SIZE_V08,
    build_universal_ipa_vocab,
    espeak_phonemize_universal,
    get_lang_id,
    ipa_to_universal_ids,
    load_universal_ipa_vocab,
    normalize_lang_code,
    resolve_espeak_lang,
    text_to_universal_ids,
)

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
