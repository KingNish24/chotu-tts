"""On-the-fly eSpeak NG synthetic utterances with exact phoneme labels.

The text pool comes from an existing JSONL (e.g. FLEURS labels), so nothing is
stored except the generated audio in memory for the current batch.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from chotu_tts.cli.espeak_durations import (
    set_parameters,
    shutdown,
    synthesize_with_durations,
)
from chotu_tts.models.v04_ipa.prosody import STRESS_TO_ID, TONE_TO_ID, split_prosody
from training.aligner import _resample_antialiased

ESPEAK_ALIASES = {"fr": "fr-fr"}


def load_text_pool(path: str | Path) -> dict[str, list[str]]:
    """Group texts by language from a JSONL file with `lang` and `text` fields."""
    pool: dict[str, list[str]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        lang, text = row.get("lang"), (row.get("text") or "").strip()
        if lang and text:
            pool.setdefault(str(lang), []).append(text)
    return pool


class ESpeakStream:
    """Synthesize text with eSpeak NG and return (24 kHz wav, CTC target, IPA)."""

    def __init__(
        self,
        text_pool: dict[str, list[str]],
        char_to_id: dict[str, int],
        sample_rate: int = 24000,
        seed: int = 0,
        max_seconds: float = 20.0,
        rate: int = 175,
        pitch: int = 50,
    ) -> None:
        self.pool = {k: v for k, v in text_pool.items() if v}
        if not self.pool:
            raise ValueError("Empty text pool")
        self.langs = sorted(self.pool)
        self.char_to_id = char_to_id
        self.sample_rate = sample_rate
        self.max_seconds = max_seconds
        self.rng = random.Random(seed)
        set_parameters(rate=rate, pitch=pitch)

    def sample(self, lang: str | None = None):
        """Return ``(wav, target ids, base IPA, 80 Hz durations, lead 80 Hz frames)``."""
        lang = lang or self.rng.choice(self.langs)
        text = self.rng.choice(self.pool[lang])
        try:
            audio, sr, segs = synthesize_with_durations(text, ESPEAK_ALIASES.get(lang, lang))
        except Exception:
            return None
        if not segs:
            return None

        ipa = "".join(s["phoneme"] for s in segs)
        base, _, _ = split_prosody(ipa)
        char_durs: list[float] = []
        for seg in segs:
            chars = seg["phoneme"]
            if not chars:
                continue
            share = float(seg["dur_frames"]) / len(chars)
            char_durs.extend([share] * len(chars))
        base_durs = [
            d
            for ch, d in zip(ipa, char_durs)
            if ch not in STRESS_TO_ID and ch not in TONE_TO_ID
        ]

        target: list[int] = []
        target_durs: list[float] = []
        for ch, d in zip(base, base_durs):
            if ch in self.char_to_id:
                target.append(self.char_to_id[ch])
                target_durs.append(d)
        if not target:
            return None

        wav = _resample_antialiased(audio, sr, self.sample_rate)
        if self.max_seconds > 0:
            wav = wav[: int(self.max_seconds * self.sample_rate)]
        if wav.size == 0:
            return None
        lead80 = next(
            (seg["start_ms"] * 80.0 / 1000.0 for seg in segs if seg["phoneme"]), 0.0
        )
        return wav.astype(np.float32), target, base, target_durs, lead80

    def close(self) -> None:
        shutdown()
