"""Split eSpeak IPA strings into base phonemes + stress/tone feature ids."""

from __future__ import annotations

STRESS_TO_ID = {"ˈ": 4, "ˌ": 2, "'": 4, ",": 2}  # IPA marks, then eSpeak mnemonics
TONE_TO_ID = {"˥": 1, "˦": 2, "˧": 3, "˨": 4, "˩": 5}


def split_prosody(ipa: str) -> tuple[str, list[int], list[int]]:
    """Return ``(base_ipa, stress_ids, tone_ids)``.

    Stress ids follow eSpeak's stress levels (0 none, 2 secondary, 4 primary)
    and are attached to the *next* base phoneme. Tone marks are attached to the
    *preceding* base phoneme (they follow the vowel they belong to in eSpeak
    output).
    """
    base: list[str] = []
    stress: list[int] = []
    tone: list[int] = []
    pending_stress = 0
    pending_tone = 0
    for ch in ipa:
        if ch in STRESS_TO_ID:
            pending_stress = max(pending_stress, STRESS_TO_ID[ch])
            continue
        if ch in TONE_TO_ID:
            if base:
                tone[-1] = TONE_TO_ID[ch]
            else:
                pending_tone = TONE_TO_ID[ch]
            continue
        base.append(ch)
        stress.append(pending_stress)
        tone.append(pending_tone)
        pending_stress = 0
        pending_tone = 0
    return "".join(base), stress, tone
