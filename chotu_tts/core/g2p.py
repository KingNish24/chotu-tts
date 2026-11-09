"""Kokoro / Chotu IPA vocabulary, text normalization, and G2P utilities.

Uses `misaki` when installed, with a clean rule-based IPA fallback so tests,
CLI commands, and offline scripts never crash when `misaki` is unavailable.
"""

from __future__ import annotations

import re
from typing import Mapping

VOCAB_SIZE = 179
PAD_ID = 178

# Exact 114-token Kokoro / Chotu IPA vocabulary (from KingNish/Chotu-TTS-v0.5/vocab.json)
VOCAB: dict[str, int] = {
    ";": 1,
    ":": 2,
    ",": 3,
    ".": 4,
    "!": 5,
    "?": 6,
    "—": 9,
    "…": 10,
    '"': 11,
    "(": 12,
    ")": 13,
    "“": 14,
    "”": 15,
    " ": 16,
    "̃": 17,
    "ʣ": 18,
    "ʥ": 19,
    "ʦ": 20,
    "ʨ": 21,
    "ᵝ": 22,
    "ꭧ": 23,
    "A": 24,
    "I": 25,
    "O": 31,
    "Q": 33,
    "S": 35,
    "T": 36,
    "W": 39,
    "Y": 41,
    "ᵊ": 42,
    "a": 43,
    "b": 44,
    "c": 45,
    "d": 46,
    "e": 47,
    "f": 48,
    "h": 50,
    "i": 51,
    "j": 52,
    "k": 53,
    "l": 54,
    "m": 55,
    "n": 56,
    "o": 57,
    "p": 58,
    "q": 59,
    "r": 60,
    "s": 61,
    "t": 62,
    "u": 63,
    "v": 64,
    "w": 65,
    "x": 66,
    "y": 67,
    "z": 68,
    "ɑ": 69,
    "ɐ": 70,
    "ɒ": 71,
    "æ": 72,
    "β": 75,
    "ɔ": 76,
    "ɕ": 77,
    "ç": 78,
    "ɖ": 80,
    "ð": 81,
    "ʤ": 82,
    "ə": 83,
    "ɚ": 85,
    "ɛ": 86,
    "ɜ": 87,
    "ɟ": 90,
    "ɡ": 92,
    "ɥ": 99,
    "ɨ": 101,
    "ɪ": 102,
    "ʝ": 103,
    "ɯ": 110,
    "ɰ": 111,
    "ŋ": 112,
    "ɳ": 113,
    "ɲ": 114,
    "ɴ": 115,
    "ø": 116,
    "ɸ": 118,
    "θ": 119,
    "œ": 120,
    "ɹ": 123,
    "ɾ": 125,
    "ɻ": 126,
    "ʁ": 128,
    "ɽ": 129,
    "ʂ": 130,
    "ʃ": 131,
    "ʈ": 132,
    "ʧ": 133,
    "ʊ": 135,
    "ʋ": 136,
    "ʌ": 138,
    "ɣ": 139,
    "ɤ": 140,
    "χ": 142,
    "ʎ": 143,
    "ʒ": 147,
    "ʔ": 148,
    "ˈ": 156,
    "ˌ": 157,
    "ː": 158,
    "ʰ": 162,
    "ʲ": 164,
    "↓": 169,
    "→": 171,
    "↗": 172,
    "↘": 173,
    "ᵻ": 177,
}

ID_TO_PHONEME: dict[int, str] = {v: k for k, v in VOCAB.items()}

# Custom pronunciation overrides in Chotu/Misaki IPA
WORD_OVERRIDES: dict[str, str] = {
    "chotu": "ʧˈOtu",
}

_ESPEAK_TO_MISAKI: tuple[tuple[str, str], ...] = (
    ("ʔˌn̩", "ʔn"),
    ("ʔn̩", "ʔn"),
    ("aɪ", "I"),
    ("aʊ", "W"),
    ("dʒ", "ʤ"),
    ("eɪ", "A"),
    ("e", "A"),
    ("tʃ", "ʧ"),
    ("ɔɪ", "Y"),
    ("ʲo", "jo"),
    ("ʲə", "jə"),
    ("ʲ", ""),
    ("ɚ", "əɹ"),
    ("r", "ɹ"),
    ("x", "k"),
    ("ç", "k"),
    ("ɬ", "l"),
    ("̃", ""),
)

_FALLBACK_LEXICON: dict[str, str] = {
    "a": "ɐ",
    "an": "æn",
    "the": "ðə",
    "is": "ɪz",
    "are": "ɑɹ",
    "was": "wʌz",
    "were": "wɜɹ",
    "this": "ðˈɪs",
    "that": "ðˈæt",
    "with": "wˈɪð",
    "from": "fɹˈʌm",
    "for": "fɔɹ",
    "and": "ænd",
    "or": "ɔɹ",
    "but": "bʌt",
    "not": "nˈɑt",
    "you": "jˈu",
    "your": "jˈɔɹ",
    "we": "wˈi",
    "they": "ðˈA",
    "he": "hˈi",
    "she": "ʃˈi",
    "it": "ɪt",
    "to": "tu",
    "of": "ʌv",
    "in": "ɪn",
    "on": "ɑn",
    "at": "æt",
    "by": "bˈI",
    "hello": "həlˈO",
    "hi": "hˈI",
    "world": "wˈɜɹld",
    "voice": "vˈYs",
    "speech": "spˈiʧ",
    "audio": "ˈɔdiO",
    "model": "mˈɑdᵊl",
    "tiny": "tˈIni",
    "fast": "fˈæst",
    "cpu": "sˌipˌijˈu",
    "tts": "tˌitˌiˈɛs",
    "chotu": "ʧˈOtu",
}

_FALLBACK_DIGRAPHS: tuple[tuple[str, str], ...] = (
    ("tion", "ʃən"),
    ("sion", "ʒən"),
    ("ch", "ʧ"),
    ("sh", "ʃ"),
    ("th", "θ"),
    ("ph", "f"),
    ("ng", "ŋ"),
    ("ck", "k"),
    ("qu", "kw"),
    ("ee", "i"),
    ("oo", "u"),
    ("ou", "W"),
    ("ow", "O"),
    ("ai", "A"),
    ("ay", "A"),
    ("oi", "Y"),
    ("oy", "Y"),
    ("ar", "ɑɹ"),
    ("er", "ɜɹ"),
    ("ir", "ɜɹ"),
    ("or", "ɔɹ"),
    ("ur", "ɜɹ"),
)

_FALLBACK_CHAR_MAP: dict[str, str] = {
    "a": "æ",
    "b": "b",
    "c": "k",
    "d": "d",
    "e": "ɛ",
    "f": "f",
    "g": "ɡ",
    "h": "h",
    "i": "ɪ",
    "j": "ʤ",
    "k": "k",
    "l": "l",
    "m": "m",
    "n": "n",
    "o": "ɑ",
    "p": "p",
    "q": "k",
    "r": "ɹ",
    "s": "s",
    "t": "t",
    "u": "ʌ",
    "v": "v",
    "w": "w",
    "x": "ks",
    "y": "j",
    "z": "z",
}

_MISAKI_G2P_CACHE: dict[bool, object] = {}


def normalize_text(text: str) -> str:
    """Apply Chotu/Kokoro text normalization (quotes, punctuation, whitespace, abbreviations)."""
    if not text:
        return ""
    s = text.replace("`", "'").replace("’", "'").replace("‘", "'")
    s = s.replace("“", '"').replace("”", '"')
    s = s.replace("、", ", ").replace("。", ". ").replace("！", "! ")
    s = s.replace("，", ", ").replace("：", ": ").replace("；", "; ").replace("？", "? ")
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\bD[Rr]\.(?= [A-Z])", "Doctor", s)
    s = re.sub(r"\b(?:Mr\.|MR\.(?= [A-Z]))", "Mister", s)
    s = re.sub(r"\b(?:Ms\.|MS\.(?= [A-Z]))", "Miss", s)
    s = re.sub(r"\b(?:Mrs\.|MRS\.(?= [A-Z]))", "Mrs", s)
    s = re.sub(r"\betc\.(?! [A-Z])", "etc", s, flags=re.IGNORECASE)
    return s.strip()


def espeak_to_misaki(ipa: str) -> str:
    """Convert raw eSpeak-NG IPA symbols to Chotu/Misaki IPA conventions."""
    ps = ipa
    for src, dst in _ESPEAK_TO_MISAKI:
        ps = ps.replace(src, dst)
    ps = re.sub(r"(\S)̩", r"ᵊ\1", ps).replace("̩", "")
    ps = re.sub(r"əl(?=[\s;:,.!?—…\"“”()]|$)", "ᵊl", ps)
    ps = re.sub(r"ɐ(?![\s;:,.!?—…\"“”()]|$)", "ə", ps)
    ps = ps.replace("oʊ", "O").replace("ɜːɹ", "ɜɹ").replace("ɜː", "ɜɹ")
    ps = ps.replace("ɪə", "iə").replace("ː", "").replace("o", "ɔ")
    return ps.replace("ɾ", "T").replace("ʔ", "t")


def _get_misaki_g2p(british: bool = False):
    if british in _MISAKI_G2P_CACHE:
        return _MISAKI_G2P_CACHE[british]
    try:
        from misaki import en  # type: ignore[import-not-found]

        fallback = None
        try:
            from misaki import espeak  # type: ignore[import-not-found]

            fallback = espeak.EspeakFallback(british=british)
        except Exception:
            fallback = None
        g2p = en.G2P(trf=False, british=british, fallback=fallback)
    except Exception:
        g2p = None
    _MISAKI_G2P_CACHE[british] = g2p
    return g2p


def _fallback_word_to_ipa(word: str) -> str:
    low = word.lower()
    if low in WORD_OVERRIDES:
        return WORD_OVERRIDES[low]
    if low in _FALLBACK_LEXICON:
        return _FALLBACK_LEXICON[low]

    out: list[str] = []
    i = 0
    n = len(low)
    while i < n:
        matched = False
        for dg, ph in _FALLBACK_DIGRAPHS:
            if low.startswith(dg, i):
                out.append(ph)
                i += len(dg)
                matched = True
                break
        if matched:
            continue
        ch = low[i]
        if ch in _FALLBACK_CHAR_MAP:
            out.append(_FALLBACK_CHAR_MAP[ch])
        i += 1
    ipa = "".join(out)
    if ipa and len(low) >= 3 and "ˈ" not in ipa:
        ipa = "ˈ" + ipa
    return ipa


def _fallback_text_to_phonemes(text: str) -> str:
    tokens = re.findall(r"[A-Za-z']+|[;:,.!?—…\"()]+|\s+", text)
    parts: list[str] = []
    for tok in tokens:
        if tok.isspace():
            parts.append(" ")
        elif re.fullmatch(r"[A-Za-z']+", tok):
            clean = tok.replace("'", "")
            if clean:
                parts.append(_fallback_word_to_ipa(clean))
        else:
            parts.append("".join(ch for ch in tok if ch in VOCAB))
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _apply_overrides_and_convert(text: str, converter) -> str:
    if not WORD_OVERRIDES:
        return converter(text)
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in WORD_OVERRIDES) + r")\b",
        flags=re.IGNORECASE,
    )
    if not pattern.search(text):
        return converter(text)

    parts: list[str] = []
    last = 0
    for m in pattern.finditer(text):
        before = text[last : m.start()]
        if before.strip():
            lead = " " if before[0].isspace() else ""
            trail = " " if before[-1].isspace() else ""
            parts.append(lead + converter(before) + trail)
        elif before:
            parts.append(" ")
        parts.append(WORD_OVERRIDES[m.group(0).lower()])
        last = m.end()
    tail = text[last:]
    if tail.strip():
        lead = " " if tail[0].isspace() else ""
        parts.append(lead + converter(tail))
    elif tail:
        parts.append(" ")
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def text_to_phonemes(text: str, british: bool = False) -> str:
    """Convert English text into Chotu/Misaki IPA string with custom overrides."""
    norm = normalize_text(text)
    if not norm:
        return ""

    g2p = _get_misaki_g2p(british=british)
    if g2p is not None:

        def _conv(seg: str) -> str:
            ps, _ = g2p(seg.strip())
            return ps or ""

        return _apply_overrides_and_convert(norm, _conv)

    return _fallback_text_to_phonemes(norm)


def phonemes_to_ids(ipa: str, vocab: Mapping[str, int] | None = None) -> list[int]:
    """Map an IPA string to integer token IDs in the Chotu/Kokoro vocabulary."""
    table = VOCAB if vocab is None else vocab
    return [table[ch] for ch in ipa if ch in table]


def text_to_ids(
    text: str,
    british: bool = False,
    vocab: Mapping[str, int] | None = None,
) -> list[int]:
    """Convert plain English text directly into Chotu phoneme token IDs."""
    ipa = text_to_phonemes(text, british=british)
    return phonemes_to_ids(ipa, vocab=vocab)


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
