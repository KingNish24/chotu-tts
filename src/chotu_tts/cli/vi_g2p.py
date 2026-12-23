"""Vietnamese (plus light English code-switching) text to phonemes.

Each Vietnamese syllable carries one tone token (``1``-``6``) placed where the
stress mark would be, directly before the vowel. The streaming encoder therefore
knows the tone before it reaches the vowel, and sequences do not get longer.

Tones: 1 ngang, 2 huyen, 3 hoi, 4 nga, 5 sac, 6 nang. Northern and Southern
contours share these tokens; the voice vector supplies the regional realisation.
"""
from __future__ import annotations

import re
import unicodedata

VI_TONES = "123456"
# Unused rows of the released v0.3 embedding table, so the model shape is unchanged.
VI_EXTRA_VOCAB = {"1": 7, "2": 8, "3": 26, "4": 27, "5": 28, "6": 29, "ɗ": 30, "ɓ": 32}

_CONTOURS = {
    "north": {"˧": "1", "˨˩": "2", "˧˩˨": "3", "˧ˀ˥": "4", "˨˦": "5", "˨˩ʔ": "6"},
    "south": {"˧": "1", "˨˩": "2", "˨˩˦": "3", "˧˥": "5", "˨˩˨": "6"},
}
_LANG = {"north": "vi", "south": "vi-vn-x-south"}
_TONED = re.compile(r"[ˈˌ]([^\sˈˌ˥˦˧˨˩]*)([˥˦˧˨˩][˥˦˧˨˩ˀ]*ʔ?)")
_VI_SYLLABLE = re.compile(
    r"^(ngh|ng|nh|gh|gi|kh|ph|qu|th|tr|ch|[bcdghklmnprstvx])?"
    r"(uye|oai|oay|uay|uya|ieu|yeu|uoi|uou|oeo|oao|"
    r"ie|ye|uo|ua|ia|oa|oe|ue|uy|ai|ao|au|ay|eo|eu|iu|oi|ui|uu|[aeiouy])"
    r"(ng|nh|ch|[cmnpt])?$"
)
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")


def is_english_word(word: str) -> bool:
    """ASCII word that cannot be spelled as a Vietnamese syllable."""
    return word.isascii() and not _VI_SYLLABLE.match(word.lower())


def region_of(voice: str) -> str:
    """Voice names are ``vn_*`` (Northern) or ``vs_*`` (Southern)."""
    return "south" if voice.startswith("vs_") else "north"


def is_vietnamese_voice(voice: str) -> bool:
    return voice.startswith(("vn_", "vs_"))


def normalize_vi(text: str) -> str:
    import uccharan

    text = unicodedata.normalize("NFC", " ".join(text.split()))
    return uccharan.normalize(text, "vi").text


def _tone_sub(region: str):
    table = _CONTOURS[region]

    def sub(m: re.Match) -> str:
        return table[m.group(2)] + m.group(1)

    return sub


def _keep_southern_v(text: str, ipa: str) -> str:
    """Keep /v/ apart from /j/ (vi vs. di), as current Southern speech does."""
    words, phones = text.split(), ipa.split()
    if len(words) != len(phones):
        return ipa
    return " ".join(
        re.sub("j", "v", p, count=1) if re.match(r"\W*v", w, re.IGNORECASE) else p
        for w, p in zip(words, phones)
    )


def phonemize_vi(text: str, region: str = "north", *, normalized: bool = False) -> str:
    import uccharan

    if not normalized:
        text = normalize_vi(text)

    # Split into runs of Vietnamese and English words; punctuation stays put.
    runs: list[tuple[bool, str]] = []
    cur, start = False, 0
    for m in _WORD.finditer(text):
        eng = is_english_word(m.group())
        if eng != cur:
            if text[start:m.start()].strip():
                runs.append((cur, text[start:m.start()]))
                start = m.start()
            cur = eng
    if text[start:].strip():
        runs.append((cur, text[start:]))

    out = []
    for eng, chunk in runs:
        if eng:
            out.append(uccharan.phonemize(chunk.strip(), "en-us", profile="kokoro"))
        else:
            ipa = uccharan.phonemize(chunk.strip(), _LANG[region], improved=True)
            ipa = _TONED.sub(_tone_sub(region), ipa)
            out.append(_keep_southern_v(chunk, ipa) if region == "south" else ipa)
    joined = " ".join(p.strip() for p in out if p.strip())
    return re.sub(r"\s+([,.!?;:…])", r"\1", joined)
