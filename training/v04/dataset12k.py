"""Dataset for the v04-12k direct-waveform prototype.

Reads a manifest with rows ``{file|audio_path, text, voice|voice_id, dur?}``,
phonemizes text to v04 IPA ids (eSpeak-ng, stress/tone split into features),
assigns per-phoneme durations that sum to the 80 Hz frame count of the
*resampled 12 kHz* waveform, and resamples audio on the fly with polyphase
FIR (``scipy.signal.resample_poly`` via ``resample12k``).

Duration proportions come from eSpeak-ng phoneme events (relative timing of
its own synthesis, rescaled to the real utterance length) when the shared
library is available, otherwise uniform — adequate for the hours-long
single-speaker prototype; a learned aligner replaces this later.
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from chotu_tts.models.v04.prosody import split_prosody
from training.v04.resample12k import HOP_12K, TARGET_SR, resample_polyphase, scaled_durations

VOCAB_V04_PATH = Path(__file__).resolve().parents[2] / "data" / "vocab_v04.json"


@dataclass
class Sample12k:
    ids: np.ndarray  # int64 [P] incl. BOS/EOS
    stress: np.ndarray  # int64 [P]
    tone: np.ndarray  # int64 [P]
    durs: np.ndarray  # int64 [P] summing to frames
    wav: np.ndarray  # float32 [frames*150] at 12 kHz
    spk_id: int
    frames: int


def load_vocab(path: str | Path = VOCAB_V04_PATH) -> dict[str, int]:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


# ---------------------------------------------------------------------------
# eSpeak-ng IPA (binary preferred; uccharan fallback)
# ---------------------------------------------------------------------------

def _ipa_via_binary(text: str, lang: str) -> str:
    """espeak-ng IPA for the whole text.

    espeak splits output into one line per clause at punctuation (`,` `.` `?`
    `;`), so all lines must be joined — taking only the first line silently
    drops everything after the first clause.
    """
    out = subprocess.run(
        ["espeak-ng", "--ipa=3", "-q", "-v", lang, text],
        capture_output=True, text=True, timeout=60, check=False,
    )
    lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    return " ".join(lines)


def _ipa_via_uccharan(text: str, lang: str) -> str:
    import uccharan  # type: ignore

    return uccharan.phonemize(text, lang, profile="espeak-ipa")


def phonemize_ipa(text: str, lang: str = "en-us") -> str:
    text = " ".join(text.strip().split())
    if not text:
        raise ValueError("Text is empty.")
    try:
        ipa = _ipa_via_binary(text, lang)
    except Exception:
        ipa = _ipa_via_uccharan(text, lang)
    if not ipa:
        ipa = _ipa_via_uccharan(text, lang)
    return ipa


def ipa_to_ids(ipa: str, vocab: dict[str, int]) -> tuple[list[int], list[int], list[int], list[str]]:
    """IPA string -> (ids, stress, tone, kept_chars), BOS/EOS wrapped."""
    base, stress, tone = split_prosody(ipa)
    ids: list[int] = [vocab["BOS"]]
    stress_o: list[int] = [0]
    tone_o: list[int] = [0]
    kept: list[str] = []
    for ch, s, t in zip(base, stress, tone):
        idx = vocab.get(ch)
        if idx is None:
            continue
        ids.append(idx)
        stress_o.append(int(s))
        tone_o.append(int(t))
        kept.append(ch)
    ids.append(vocab["EOS"])
    stress_o.append(0)
    tone_o.append(0)
    return ids, stress_o, tone_o, kept


# ---------------------------------------------------------------------------
# eSpeak relative duration proportions (optional, ctypes on libespeak-ng)
# ---------------------------------------------------------------------------

_ESPEAK_LOCK = threading.Lock()
_ESPEAK_LIB: ctypes.CDLL | None = None
_ESPEAK_TRIED = False


class _EventId(ctypes.Union):
    _fields_ = [("number", ctypes.c_int), ("name", ctypes.c_char_p), ("string", ctypes.c_char * 8)]


class _Event(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("unique_identifier", ctypes.c_uint),
        ("text_position", ctypes.c_int),
        ("length", ctypes.c_int),
        ("audio_position", ctypes.c_int),
        ("sample", ctypes.c_int),
        ("user_data", ctypes.c_void_p),
        ("id", _EventId),
    ]


_EVENT_PHONEME = 7
_EVENT_MSG_TERMINATED = 6
_SYNTH_CB = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.POINTER(_Event)
)


def _espeak_lib() -> ctypes.CDLL | None:
    global _ESPEAK_LIB, _ESPEAK_TRIED
    if _ESPEAK_TRIED:
        return _ESPEAK_LIB
    _ESPEAK_TRIED = True
    candidates = []
    try:
        import espeakng_loader  # type: ignore

        candidates.append(str(espeakng_loader.get_library_path()))
    except Exception:
        pass
    candidates += ["libespeak-ng.so.1", "libespeak-ng.so", "/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1"]
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
            lib.espeak_Initialize.restype = ctypes.c_int
            lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
            lib.espeak_SetVoiceByName.restype = ctypes.c_int
            if hasattr(lib, "espeak_SetSynthCallback"):
                lib.espeak_SetSynthCallback.argtypes = [_SYNTH_CB]
                lib.espeak_SetSynthCallback.restype = ctypes.c_int
            lib.espeak_Synth.argtypes = [
                ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint, ctypes.c_int,
                ctypes.c_uint, ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint), ctypes.c_void_p,
            ]
            lib.espeak_Synth.restype = ctypes.c_int
            lib.espeak_Synchronize.argtypes = []
            data_candidates = [
                "/usr/lib/x86_64-linux-gnu/espeak-ng-data",
                "/usr/share/espeak-ng-data",
                "/usr/lib/espeak-ng-data",
            ]
            try:
                import espeakng_loader  # type: ignore

                data_candidates.insert(0, str(espeakng_loader.get_data_path()))
            except Exception:
                pass
            for data_path in data_candidates:
                parent = str(Path(data_path).parent)
                # espeak_Initialize wants the dir containing espeak-ng-data,
                # except the loader path which already points at it.
                for base in dict.fromkeys([parent, data_path]):
                    if lib.espeak_Initialize(1, 0, base.encode(), 0x0001 | 0x0002) > 0:
                        _ESPEAK_LIB = lib
                        return lib
        except Exception:
            continue
    return None


def espeak_relative_durations(text: str, lang: str = "en-us") -> list[float] | None:
    """Per-phoneme relative durations (ms) from eSpeak events, or None.

    Walks the event array by index (``ev[i].type != 0`` terminator) exactly
    like the proven multilingual ``espeak_durations`` module; pointer-chasing
    with ``cast`` segfaults because the array is not null-terminated by a
    single MSG_TERMINATED entry per callback chunk in the way assumed here.
    """
    lib = _espeak_lib()
    if lib is None:
        return None
    events: list[tuple[str, int]] = []
    end_ms = [0]

    def _cb(wav: Any, numsamples: Any, ev: Any) -> int:
        i = 0
        while ev[i].type != 0:
            e = ev[i]
            if e.type == _EVENT_PHONEME:
                raw = bytes(e.id.string).split(b"\x00", 1)[0]
                events.append((raw.decode("utf-8", "replace"), int(e.audio_position)))
            elif e.type == 1:  # _EVENT_WORD: boundary marker -> pause/space
                events.append(("", int(e.audio_position)))
            elif e.type == _EVENT_MSG_TERMINATED:
                end_ms[0] = int(e.audio_position)
            i += 1
        return 0

    with _ESPEAK_LOCK:
        cb = _SYNTH_CB(_cb)
        lib.espeak_SetVoiceByName(lang.encode())
        lib.espeak_SetSynthCallback(cb)
        payload = text.encode("utf-8")
        status = lib.espeak_Synth(payload, len(payload), 0, 1, 0, 1, None, None)
        if status != 0:
            return None
        lib.espeak_Synchronize()
    if not events:
        return None
    durs: list[float] = []
    for i, (name, start) in enumerate(events):
        end = events[i + 1][1] if i + 1 < len(events) else start + 50
        durs.append(float(max(10, end - start)) if name else 80.0)
    # Trim leading/trailing empties like the multilingual module.
    while events and not events[0][0]:
        events.pop(0); durs.pop(0)
    while events and not events[-1][0]:
        events.pop(); durs.pop()
    return durs or None


# ---------------------------------------------------------------------------
# Sample loading
# ---------------------------------------------------------------------------

def _read_wav_12k(path: str | Path) -> np.ndarray:
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return resample_polyphase(np.asarray(wav, dtype=np.float32), int(sr), TARGET_SR)


def _duration_bases(text: str, kept_chars: list[str], lang: str) -> np.ndarray:
    rel = espeak_relative_durations(text, lang)
    if rel is not None and len(rel) == len(kept_chars):
        return np.array([2.0, *rel, 2.0], dtype=np.float64)
    # eSpeak events sometimes merge/split; fall back to uniform per kept char.
    return np.ones(len(kept_chars) + 2, dtype=np.float64)


def load_sample_12k(
    row: dict[str, Any],
    data_dir: str | Path,
    vocab: dict[str, int],
    lang: str = "en-us",
    use_espeak_durations: bool = True,
) -> Sample12k | None:
    fname = row.get("file") or row.get("audio_path") or row.get("path")
    if not fname:
        return None
    fpath = Path(fname)
    if not fpath.is_absolute():
        cand = Path(data_dir) / fname
        if not cand.exists():
            cand = Path(data_dir) / "wav" / Path(fname).name
        fpath = cand
    if not fpath.exists():
        return None
    wav12 = _read_wav_12k(fpath)
    text = str(row.get("text", "")).strip()
    if not text or wav12.size < HOP_12K:
        return None
    try:
        ipa = phonemize_ipa(text, lang)
    except Exception:
        return None
    ids, stress, tone, kept = ipa_to_ids(ipa, vocab)
    if len(ids) < 3:
        return None
    frames = max(len(ids), int(wav12.size) // HOP_12K)
    bases = _duration_bases(text, kept, lang) if use_espeak_durations else np.ones(len(ids))
    if bases.size != len(ids):
        bases = np.ones(len(ids), dtype=np.float64)
    durs = scaled_durations(bases, frames)
    wav = wav12[: frames * HOP_12K]
    if wav.size < frames * HOP_12K:
        wav = np.pad(wav, (0, frames * HOP_12K - wav.size))
    spk = int(row.get("voice_id", row.get("spk_id", 0)))
    return Sample12k(
        ids=np.asarray(ids, dtype=np.int64),
        stress=np.asarray(stress, dtype=np.int64),
        tone=np.asarray(tone, dtype=np.int64),
        durs=durs,
        wav=wav.astype(np.float32),
        spk_id=spk,
        frames=int(frames),
    )


def build_batch(samples: list[Sample12k], pad_id: int, device: str = "cpu") -> dict[str, Any]:
    import torch

    max_p = max(len(s.ids) for s in samples)
    max_t = max(s.frames for s in samples)
    bsz = len(samples)
    ids = torch.full((bsz, max_p), pad_id, dtype=torch.long)
    stress = torch.zeros((bsz, max_p), dtype=torch.long)
    tone = torch.zeros((bsz, max_p), dtype=torch.long)
    p_mask = torch.zeros((bsz, max_p), dtype=torch.float32)
    durs = torch.zeros((bsz, max_p), dtype=torch.long)
    spk = torch.zeros((bsz,), dtype=torch.long)
    wav = torch.zeros((bsz, max_t * HOP_12K), dtype=torch.float32)
    f_mask = torch.zeros((bsz, max_t), dtype=torch.float32)
    for i, s in enumerate(samples):
        p = len(s.ids)
        ids[i, :p] = torch.from_numpy(s.ids)
        stress[i, :p] = torch.from_numpy(s.stress)
        tone[i, :p] = torch.from_numpy(s.tone)
        p_mask[i, :p] = 1.0
        durs[i, :p] = torch.from_numpy(s.durs)
        spk[i] = s.spk_id
        wav[i, : s.wav.size] = torch.from_numpy(s.wav)
        f_mask[i, : s.frames] = 1.0
    to = lambda t: t.to(device)  # noqa: E731
    return {
        "ids": to(ids), "stress": to(stress), "tone": to(tone), "p_mask": to(p_mask),
        "durs": to(durs), "spk": to(spk), "wav": to(wav), "f_mask": to(f_mask),
        "max_t": max_t,
    }
