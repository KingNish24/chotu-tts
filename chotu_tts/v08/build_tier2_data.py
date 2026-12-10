"""Chotu TTS v0.8 Tier 2 Multilingual Data Builder & 10K-Speaker GLOBE_V2 Extractor.

Streams zero-auth open Hugging Face datasets (`streaming=True`, zero giant parquet cache on disk)
for the 17 non-English Tier 2 languages (`en` reuses existing `v04_data` + `v07_mcep48`), plus
optional `--build-globe10k` streaming up to 10,000 speakers from `MushanW/GLOBE_V2`.

Verified open zero-auth studio sources (>=22 kHz):
  - EU 7 (`es, fr, de, it, pt, nl, pl`): `ylacombe/cml-tts` (24 kHz)
  - Indic 5 (`hi, bn, ta, te, mr`): `SPRINGLab/IndicTTS-{Hindi,_Bengali,_Tamil,_Marathi}`, `arpit-tiwari/syspin-telugu-tts`
  - Global 4 (`ru, ar, tr, ko`): `davidguzmanr/CSS10-Multilingual-LJSpeech` (`Russian`), `NeoBoy/arabic-tts-wav-24k`,
    `Anilosan15/Turkish_TTS_Data`, `Bingsu/KSS_Dataset`
  - Fallback-only (`ur`): `google/fleurs` (`ur_pk`)

Each language shard `<out-dir>/<lang>/` is resumable (skipped when `DONE` exists) and stores:
  - `audio.ogg.bin`, `audio_offsets.npy`, `audio_lens.npy`, `pcm_lens.npy`
  - `mcep48.npy` (`float16`, `[total_frames, 48]`), `log_f0.npy`, `voicing.npy`, `bap.npy`, `frame_offsets.npy`
  - `ids.npy`, `phoneme_offsets.npy`, `speaker_id.npy`, `split.npy`
  - `clip_embs.npy`, `spk_embs.npy`, optional `alkove_clip_embs.npy`, `meta.json`, `DONE`
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from chotu_tts.core.dsp import FS, HOP, N_BAP
from chotu_tts.train.data import (
    VOICE_DIM,
    bin_to_npy,
    extract_acoustic_features,
    extract_wespeaker_emb,
    load_wespeaker_session,
)
from chotu_tts.v06.extract_globe_refs import (
    ALKOVE_DIM,
    GLOBE_REPO,
    SR_16K,
    compute_mean_voiced_lf0_16k,
    configure_cpu_threads,
    decode_audio_16k,
    discover_train_shards,
    discover_val_test_shards,
    encode_ogg_16k,
    ensure_wespeaker_onnx,
    extract_alkove_emb_16k,
    extract_wespeaker_emb_16k,
    get_rss_mb,
    load_alkove_timbre,
    select_diverse_unseen_indices,
    trim_memory,
)
from chotu_tts.v07.extract_mcep48 import N_MCEP_V07, extract_mcep48_clip
from chotu_tts.v08.vocab_ipa import (
    PAD_ID_V08,
    TIER2_LANGS,
    VOCAB_SIZE_V08,
    build_universal_ipa_vocab,
    get_lang_id,
    load_universal_ipa_vocab,
    text_to_universal_ids,
)

TIER2_NON_EN_LANGS: tuple[str, ...] = tuple(lang for lang in TIER2_LANGS if lang != "en")

# Verified open zero-auth HF sources for all 17 non-English Tier 2 languages
CML_TTS_REPO = "ylacombe/cml-tts"
CML_TTS_CONFIGS: dict[str, str] = {
    "es": "spanish",
    "fr": "french",
    "de": "german",
    "it": "italian",
    "pt": "portuguese",
    "nl": "dutch",
    "pl": "polish",
}

STUDIO_TTS_SOURCES: dict[str, tuple[str, str | None, str, tuple[str, ...], tuple[str, ...]]] = {
    "hi": ("SPRINGLab/IndicTTS-Hindi", None, "train", ("text", "transcript"), ("gender", "speaker_id", "speaker")),
    "bn": ("SPRINGLab/IndicTTS_Bengali", None, "train", ("text", "transcript"), ("gender", "speaker_id", "speaker")),
    "ta": ("SPRINGLab/IndicTTS_Tamil", None, "train", ("text", "transcript"), ("gender", "speaker_id", "speaker")),
    "te": (
        "arpit-tiwari/syspin-telugu-tts",
        None,
        "train",
        ("sentence", "text", "transcript"),
        ("speaker_id", "speaker", "gender"),
    ),
    "mr": ("SPRINGLab/IndicTTS_Marathi", None, "train", ("text", "transcript"), ("gender", "speaker_id", "speaker")),
    "ru": (
        "davidguzmanr/CSS10-Multilingual-LJSpeech",
        "Russian",
        "train",
        ("text", "transcript", "normalized_text"),
        ("speaker", "speaker_id"),
    ),
    "ar": (
        "NeoBoy/arabic-tts-wav-24k",
        None,
        "train",
        ("text", "transcription", "transcript"),
        ("speaker", "speaker_id", "gender"),
    ),
    "tr": ("Anilosan15/Turkish_TTS_Data", None, "train", ("text", "transcript"), ("speaker", "speaker_id")),
    "ko": (
        "Bingsu/KSS_Dataset",
        None,
        "train",
        ("expanded_script", "original_script", "text"),
        ("speaker", "speaker_id"),
    ),
}

FLEURS_REPO = "google/fleurs"
FLEURS_CONFIGS: dict[str, str] = {
    "hi": "hi_in",
    "bn": "bn_in",
    "ta": "ta_in",
    "te": "te_in",
    "mr": "mr_in",
    "ur": "ur_pk",
    "ru": "ru_ru",
    "ar": "ar_eg",
    "tr": "tr_tr",
    "ko": "ko_kr",
}

INDICTTS_REPOS: dict[str, str] = {
    "hi": "SPRINGLab/IndicTTS-Hindi",
    "bn": "SPRINGLab/IndicTTS-Bengali",
    "ta": "SPRINGLab/IndicTTS-Tamil",
    "te": "SPRINGLab/IndicTTS-Telugu",
    "mr": "SPRINGLab/IndicTTS-Marathi",
}


def resample_to_24k(wav: np.ndarray, sr: int) -> np.ndarray:
    """Convert audio array to mono 24 kHz float32."""
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    x = x.ravel()
    sr_i = int(sr)
    if sr_i <= 0:
        raise ValueError(f"Invalid sample rate: {sr}")
    if sr_i != FS:
        g = math.gcd(sr_i, FS)
        x = resample_poly(x, FS // g, sr_i // g).astype(np.float32)
    return np.asarray(x, dtype=np.float32).ravel()


def resample_24k_to_16k(pcm_24k: np.ndarray) -> np.ndarray:
    """Resample 24 kHz float32 PCM to 16 kHz float32."""
    return resample_poly(np.asarray(pcm_24k, dtype=np.float32).ravel(), 2, 3).astype(np.float32)


def encode_ogg_vorbis_compact(pcm_f32: np.ndarray, sr: int = FS, quality: float = 0.2) -> bytes:
    """Encode float32 PCM to compact OGG/Vorbis bytes (~15-20 MB/hr at quality ~0.2)."""
    buf = io.BytesIO()
    comp_level = float(np.clip(1.0 - float(quality), 0.0, 1.0))
    try:
        sf.write(buf, pcm_f32, sr, format="OGG", subtype="VORBIS", compression_level=comp_level)
    except TypeError:
        buf = io.BytesIO()
        sf.write(buf, pcm_f32, sr, format="OGG", subtype="VORBIS")
    return buf.getvalue()


def trim_silence_24k(
    pcm_24k: np.ndarray,
    frame: int = 240,
    top_db: float = 40.0,
    margin: int = 2400,
) -> np.ndarray:
    """Trim leading/trailing silence using 10ms RMS energy (-40 dB below peak) with 100ms margin."""
    x = np.asarray(pcm_24k, dtype=np.float32).ravel()
    if x.size < frame:
        return x
    peak = float(np.max(np.abs(x)))
    if not math.isfinite(peak) or peak <= 1e-8:
        return np.empty(0, dtype=np.float32)

    n_frames = x.size // frame
    frames = x[: n_frames * frame].reshape(n_frames, frame)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    thresh = peak * (10.0 ** (-float(top_db) / 20.0))
    active = np.flatnonzero(frame_rms >= thresh)
    if active.size == 0:
        return np.empty(0, dtype=np.float32)

    start = max(0, int(active[0]) * frame - int(margin))
    end = min(int(x.size), (int(active[-1]) + 1) * frame + int(margin))
    return x[start:end]


def _decode_hf_audio_field(aud_obj: Any) -> tuple[np.ndarray, int] | None:
    """Extract `(pcm_float32, sr)` from a Hugging Face `datasets` / parquet audio dict/bytes."""
    if aud_obj is None:
        return None
    if isinstance(aud_obj, (bytes, bytearray, memoryview)):
        try:
            wav, sr = sf.read(io.BytesIO(bytes(aud_obj)), dtype="float32")
            return np.asarray(wav, dtype=np.float32), int(sr)
        except Exception:
            return None
    if isinstance(aud_obj, dict):
        if aud_obj.get("array") is not None and aud_obj.get("sampling_rate"):
            return np.asarray(aud_obj["array"], dtype=np.float32), int(aud_obj["sampling_rate"])
        raw_bytes = aud_obj.get("bytes")
        if raw_bytes:
            try:
                wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                return np.asarray(wav, dtype=np.float32), int(sr)
            except Exception:
                return None
        path = aud_obj.get("path")
        if path and Path(path).is_file():
            try:
                wav, sr = sf.read(str(path), dtype="float32")
                return np.asarray(wav, dtype=np.float32), int(sr)
            except Exception:
                return None
    return None


def _try_load_alkove() -> Any | None:
    try:
        return load_alkove_timbre()
    except Exception:
        return None


def _clear_hf_cache_if_large(max_gb: float = 1.5) -> None:
    """Clean HF datasets/hub cache dir if it exceeds `max_gb` to preserve tight SSH disk."""
    cache_root = Path.home() / ".cache" / "huggingface" / "datasets"
    if not cache_root.is_dir():
        return
    total_bytes = sum(p.stat().st_size for p in cache_root.rglob("*") if p.is_file())
    if total_bytes > int(max_gb * (1024**3)):
        shutil.rmtree(cache_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Modular Shard Writer (V04Dataset-compatible + mcep48 float16)
# ---------------------------------------------------------------------------


class Tier2ShardWriter:
    """Streaming disk-safe shard writer for a single Tier 2 language.

    Writes `audio.ogg.bin`, `mcep48.npy` (float16), `log_f0.npy`, `voicing.npy`, `bap.npy`,
    `ids.npy`, offsets, speaker/split arrays, optional WeSpeaker & Alkove embeddings,
    `meta.json`, and `DONE` marker.
    """

    def __init__(
        self,
        lang: str,
        out_dir: Path,
        vocab: Mapping[str, int],
        ws_sess: Any | None = None,
        alkove_timbre: Any | None = None,
        ogg_quality: float = 0.2,
        min_sec: float = 1.5,
        max_sec: float = 12.0,
        eval_frac: float = 0.02,
        max_hours_per_speaker: float = 0.0,
    ) -> None:
        self.lang = str(lang)
        self.lang_id = get_lang_id(self.lang)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.vocab = vocab
        self.ws_sess = ws_sess
        self.alkove_timbre = alkove_timbre
        self.ogg_quality = float(ogg_quality)
        self.min_sec = float(min_sec)
        self.max_sec = float(max_sec)
        self.eval_frac = float(eval_frac)
        self.max_hours_per_speaker = float(max_hours_per_speaker)

        self._ogg_path = self.out_dir / "audio.ogg.bin"
        self._mcep48_bin = self.out_dir / "_mcep48.f16.bin"
        self._lf0_bin = self.out_dir / "_log_f0.f32.bin"
        self._voi_bin = self.out_dir / "_voicing.f32.bin"
        self._bap_bin = self.out_dir / "_bap.f32.bin"
        self._ids_bin = self.out_dir / "_ids.i32.bin"

        self._ogg_f = open(self._ogg_path, "wb")
        self._mcep48_f = open(self._mcep48_bin, "wb")
        self._lf0_f = open(self._lf0_bin, "wb")
        self._voi_f = open(self._voi_bin, "wb")
        self._bap_f = open(self._bap_bin, "wb")
        self._ids_f = open(self._ids_bin, "wb")

        self.ogg_cursor = 0
        self.total_frames = 0
        self.total_phonemes = 0
        self.total_samples = 0

        self.audio_offsets: list[int] = []
        self.audio_lens: list[int] = []
        self.pcm_lens: list[int] = []
        self.frame_offsets: list[int] = [0]
        self.phoneme_offsets: list[int] = [0]
        self.speaker_ids: list[int] = []
        self.speaker_name_to_id: dict[str, int] = {}
        self._spk_samples: dict[str, int] = {}
        self.clip_embs: list[np.ndarray] = []
        self.alkove_embs: list[np.ndarray] = []

        # Running stats on voiced F0 & MCEP48
        self._lf0_sum = 0.0
        self._lf0_sq = 0.0
        self._lf0_cnt = 0
        self._mcep48_sum = np.zeros(N_MCEP_V07, dtype=np.float64)
        self._mcep48_sq = np.zeros(N_MCEP_V07, dtype=np.float64)

        self._closed = False

    @property
    def n_clips(self) -> int:
        return len(self.audio_offsets)

    @property
    def hours(self) -> float:
        return self.total_samples / float(FS * 3600)

    def add_clip(
        self,
        pcm_24k: np.ndarray,
        text: str,
        speaker_key: str | None = None,
        phoneme_ids: Sequence[int] | None = None,
    ) -> bool:
        """Validate, phonemize, extract DSP/MCEP48/embeddings, and append 1 clip."""
        if self._closed:
            raise RuntimeError("Tier2ShardWriter is already finalized/closed.")

        spk_k = (speaker_key or "").strip()
        if (
            self.max_hours_per_speaker > 0.0
            and spk_k
            and (self._spk_samples.get(spk_k, 0) / float(FS * 3600)) >= self.max_hours_per_speaker
        ):
            return False

        x = np.asarray(pcm_24k, dtype=np.float32).ravel()
        if x.size == 0 or not bool(np.all(np.isfinite(x))):
            return False

        # Trim leading/trailing silence (10ms RMS, -40 dB below peak, 100ms margin)
        x = trim_silence_24k(x, frame=240, top_db=40.0, margin=2400)
        dur_s = len(x) / float(FS)
        if dur_s < self.min_sec or dur_s > self.max_sec:
            return False

        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        if not math.isfinite(rms) or rms < 0.008:
            return False
        # Normalize clip RMS to -20 dBFS (0.10) to align Tier 2 mcep0 with LibriTTS-R, then peak-limit
        x = (x * np.float32(0.10 / rms)).astype(np.float32, copy=False)
        peak = float(np.max(np.abs(x)))
        if peak > 0.95:
            x = (x * np.float32(0.95 / peak)).astype(np.float32, copy=False)

        if phoneme_ids is not None:
            ids = [int(i) for i in phoneme_ids if 0 <= int(i) < PAD_ID_V08]
        else:
            ids = text_to_universal_ids(text, lang=self.lang, vocab=self.vocab)
        if len(ids) < 2:
            return False

        feats = extract_acoustic_features(x, sr=FS, hop=HOP)
        lf0 = np.asarray(feats["log_f0"], dtype=np.float32).ravel()
        voi = np.asarray(feats["voicing"], dtype=np.float32).ravel()
        bap = np.asarray(feats["bap"], dtype=np.float32)
        t_len = int(len(lf0))
        if t_len < len(ids) or t_len < 10:
            return False
        if bap.shape != (t_len, N_BAP):
            return False

        mcep48 = extract_mcep48_clip(x, t_len=t_len, log_f0=lf0, voicing=voi)
        if mcep48.shape != (t_len, N_MCEP_V07) or not bool(np.all(np.isfinite(mcep48))):
            return False
        if not bool(np.all(np.isfinite(lf0))) or not bool(np.all(np.isfinite(voi))):
            return False

        # Optional WeSpeaker (256-d) & Alkove (192-d) embeddings
        if self.ws_sess is not None:
            ws_e = extract_wespeaker_emb(self.ws_sess, x, sr=FS)
            if ws_e is None or not bool(np.all(np.isfinite(ws_e))):
                ws_e = np.zeros((VOICE_DIM,), dtype=np.float32)
        else:
            ws_e = np.zeros((VOICE_DIM,), dtype=np.float32)

        if self.alkove_timbre is not None:
            x16 = resample_24k_to_16k(x)
            alk_e = extract_alkove_emb_16k(self.alkove_timbre, x16)
            if alk_e is None:
                alk_e = np.zeros((ALKOVE_DIM,), dtype=np.float32)
            self.alkove_embs.append(alk_e)

        # Write compact OGG Vorbis
        ogg_bytes = encode_ogg_vorbis_compact(x, sr=FS, quality=self.ogg_quality)
        self._ogg_f.write(ogg_bytes)
        self.audio_offsets.append(self.ogg_cursor)
        self.audio_lens.append(len(ogg_bytes))
        self.ogg_cursor += len(ogg_bytes)
        self.pcm_lens.append(len(x))
        self.total_samples += len(x)

        # Write binary feature streams
        mcep48_f16 = np.clip(mcep48, -65000.0, 65000.0).astype(np.float16)
        self._mcep48_f.write(mcep48_f16.tobytes())
        self._lf0_f.write(lf0.astype(np.float32).tobytes())
        self._voi_f.write(voi.astype(np.float32).tobytes())
        self._bap_f.write(bap.astype(np.float32).tobytes())
        ids_arr = np.asarray(ids, dtype=np.int32)
        self._ids_f.write(ids_arr.tobytes())

        self.total_frames += t_len
        self.total_phonemes += len(ids)
        self.frame_offsets.append(self.total_frames)
        self.phoneme_offsets.append(self.total_phonemes)

        spk_str = (speaker_key or f"{self.lang}_clip_{self.n_clips}").strip()
        if spk_str not in self.speaker_name_to_id:
            self.speaker_name_to_id[spk_str] = len(self.speaker_name_to_id)
        self.speaker_ids.append(self.speaker_name_to_id[spk_str])
        self._spk_samples[spk_str] = self._spk_samples.get(spk_str, 0) + len(x)
        self.clip_embs.append(ws_e.astype(np.float32))

        vm = voi > 0.5
        if int(vm.sum()) > 0:
            v_lf0 = lf0[vm].astype(np.float64)
            self._lf0_sum += float(v_lf0.sum())
            self._lf0_sq += float((v_lf0 * v_lf0).sum())
            self._lf0_cnt += int(vm.sum())
        m64 = mcep48.astype(np.float64)
        self._mcep48_sum += m64.sum(axis=0)
        self._mcep48_sq += (m64 * m64).sum(axis=0)
        return True

    def close_streams(self) -> None:
        if self._closed:
            return
        for fh in (self._ogg_f, self._mcep48_f, self._lf0_f, self._voi_f, self._bap_f, self._ids_f):
            try:
                fh.close()
            except Exception:
                pass
        self._closed = True

    def finalize(self, seed: int = 42) -> dict[str, Any]:
        """Convert temporary streams to `.npy` files, compute speaker centroids, write `meta.json` & `DONE`."""
        self.close_streams()
        n = self.n_clips
        if n == 0:
            raise RuntimeError(f"[{self.lang}] No valid clips collected; cannot finalize shard.")

        bin_to_npy(self._mcep48_bin, self.out_dir / "mcep48.npy", np.float16, (self.total_frames, N_MCEP_V07))
        bin_to_npy(self._lf0_bin, self.out_dir / "log_f0.npy", np.float32, (self.total_frames,))
        bin_to_npy(self._voi_bin, self.out_dir / "voicing.npy", np.float32, (self.total_frames,))
        bin_to_npy(self._bap_bin, self.out_dir / "bap.npy", np.float32, (self.total_frames, N_BAP))
        bin_to_npy(self._ids_bin, self.out_dir / "ids.npy", np.int32, (self.total_phonemes,))

        spk_arr = np.asarray(self.speaker_ids, dtype=np.int32)
        n_spks = len(self.speaker_name_to_id)

        # Split: 0 = train, 2 = held-out eval (~2% of clips, at least 1 if n >= 5)
        split = np.zeros(n, dtype=np.int32)
        if n >= 5 and self.eval_frac > 0.0:
            rng = np.random.default_rng(seed + self.lang_id)
            n_eval = max(1, min(n - 1, int(round(n * self.eval_frac))))
            eval_idx = rng.choice(n, size=n_eval, replace=False)
            split[eval_idx] = 2

        clip_embs_arr = np.stack(self.clip_embs, axis=0).astype(np.float32)
        spk_embs_arr = np.zeros((n_spks, VOICE_DIM), dtype=np.float32)
        for sid in range(n_spks):
            mask = spk_arr == sid
            if np.any(mask):
                c = clip_embs_arr[mask].mean(axis=0)
                norm = float(np.linalg.norm(c))
                if norm > 1e-6:
                    spk_embs_arr[sid] = (c / norm).astype(np.float32)

        np.save(self.out_dir / "audio_offsets.npy", np.asarray(self.audio_offsets, dtype=np.int64))
        np.save(self.out_dir / "audio_lens.npy", np.asarray(self.audio_lens, dtype=np.int64))
        np.save(self.out_dir / "pcm_lens.npy", np.asarray(self.pcm_lens, dtype=np.int64))
        np.save(self.out_dir / "frame_offsets.npy", np.asarray(self.frame_offsets, dtype=np.int64))
        np.save(self.out_dir / "phoneme_offsets.npy", np.asarray(self.phoneme_offsets, dtype=np.int64))
        np.save(self.out_dir / "speaker_id.npy", spk_arr)
        np.save(self.out_dir / "split.npy", split)
        np.save(self.out_dir / "clip_embs.npy", clip_embs_arr)
        np.save(self.out_dir / "spk_embs.npy", spk_embs_arr)
        if self.alkove_embs and len(self.alkove_embs) == n:
            np.save(self.out_dir / "alkove_clip_embs.npy", np.stack(self.alkove_embs, axis=0).astype(np.float32))

        lf0_mean = self._lf0_sum / max(self._lf0_cnt, 1) if self._lf0_cnt > 0 else math.log(180.0)
        lf0_var = max(self._lf0_sq / max(self._lf0_cnt, 1) - lf0_mean * lf0_mean, 1e-4) if self._lf0_cnt > 0 else 0.1
        lf0_std = math.sqrt(lf0_var)
        m48_mean = self._mcep48_sum / max(self.total_frames, 1)
        m48_std = np.sqrt(np.maximum(self._mcep48_sq / max(self.total_frames, 1) - m48_mean * m48_mean, 1e-6))

        meta: dict[str, Any] = {
            "version": "v0.8",
            "lang": self.lang,
            "lang_id": int(self.lang_id),
            "sample_rate": FS,
            "hop": HOP,
            "n_mcep": N_MCEP_V07,
            "n_bap": N_BAP,
            "vocab_size": VOCAB_SIZE_V08,
            "pad_id": PAD_ID_V08,
            "n_clips": int(n),
            "n_train": int((split == 0).sum()),
            "n_unseen_eval": int((split == 2).sum()),
            "n_speakers": int(n_spks),
            "hours": round(float(self.hours), 4),
            "total_frames": int(self.total_frames),
            "total_phonemes": int(self.total_phonemes),
            "ogg_bytes": int(self.ogg_cursor),
            "has_wespeaker": bool(self.ws_sess is not None),
            "has_alkove": bool(self.alkove_embs and len(self.alkove_embs) == n),
            "global_stats": {
                "log_f0_mean": round(float(lf0_mean), 5),
                "log_f0_std": round(float(lf0_std), 5),
                "mcep48_mean": [round(float(v), 5) for v in m48_mean],
                "mcep48_std": [round(float(v), 5) for v in m48_std],
            },
        }
        (self.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (self.out_dir / "DONE").write_text(f"ok n_clips={n} hours={meta['hours']}\n", encoding="utf-8")
        return meta


# ---------------------------------------------------------------------------
# Streaming HF Dataset Iterators (Zero Giant Parquet Downloads)
# ---------------------------------------------------------------------------


def _load_hf_stream(repo_id: str, config_name: str | None = None, split: str = "train") -> Any:
    from datasets import Audio, load_dataset  # type: ignore[import-not-found]

    base_kwargs: dict[str, Any] = {"split": split, "streaming": True}
    ds = None
    last_exc: Exception | None = None
    attempts: list[dict[str, Any]] = [
        dict(base_kwargs),
        # Auto-converted parquet branch avoids deprecated dataset scripts (e.g. google/fleurs on datasets>=4)
        {**base_kwargs, "revision": "refs/convert/parquet"},
    ]
    for kw in attempts:
        try:
            if config_name is not None:
                ds = load_dataset(repo_id, config_name, **kw)
            else:
                ds = load_dataset(repo_id, **kw)
            break
        except Exception as exc:
            last_exc = exc

    if ds is None:
        assert last_exc is not None
        raise last_exc

    # Disable datasets' built-in audio decoder to avoid torchcodec dependency on headless CPU/SSH boxes;
    # `_decode_hf_audio_field` decodes raw bytes directly via `soundfile`.
    try:
        ds = ds.cast_column("audio", Audio(decode=False))
    except Exception:
        pass
    return ds


def _discover_hf_parquet_shards(
    repo_id: str,
    config_name: str | None = None,
    split: str = "train",
) -> tuple[list[str], str | None]:
    """List matching `.parquet` shards on HF Hub (`main` first, then `refs/convert/parquet`)."""
    from huggingface_hub import HfApi

    api = HfApi()
    split_l = split.lower()
    cfg_prefix = f"{config_name.lower()}/" if config_name else None

    for rev in (None, "refs/convert/parquet"):
        try:
            all_files = api.list_repo_files(repo_id, repo_type="dataset", revision=rev)
        except Exception:
            continue
        matched: list[str] = []
        for fpath in all_files:
            fl = fpath.lower()
            if not fl.endswith(".parquet"):
                continue
            if cfg_prefix is not None and not fl.startswith(cfg_prefix):
                continue
            fname = fl.rsplit("/", 1)[-1]
            in_split_dir = f"/{split_l}/" in fl or fl.startswith(f"{split_l}/")
            is_split_file = (
                fname.startswith(f"{split_l}-")
                or fname.startswith(f"{split_l}_")
                or fname == f"{split_l}.parquet"
            )
            if in_split_dir or is_split_file:
                matched.append(fpath)
        if matched:
            matched.sort()
            if len(matched) >= 2:
                half = (len(matched) + 1) // 2
                interleaved: list[str] = []
                for i in range(half):
                    interleaved.append(matched[i])
                    if i + half < len(matched):
                        interleaved.append(matched[i + half])
                matched = interleaved
            return matched, rev
    return [], None


def _iter_hf_rows(
    repo_id: str,
    config_name: str | None = None,
    split: str = "train",
    columns: Sequence[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream rows with low RAM via PyArrow parquet row-groups, falling back to `datasets` only if needed."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    try:
        pa.set_memory_pool(pa.system_memory_pool())
    except Exception:
        pass

    shards, rev = _discover_hf_parquet_shards(repo_id, config_name=config_name, split=split)
    if shards:
        with tempfile.TemporaryDirectory(prefix="tier2_pq_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            for shard in shards:
                local_shard = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=shard,
                        repo_type="dataset",
                        revision=rev,
                        local_dir=str(tmp_path),
                    )
                )
                try:
                    pf = pq.ParquetFile(str(local_shard), pre_buffer=False, buffer_size=65536)
                    avail_cols = set(pf.schema_arrow.names)
                    read_cols = [c for c in columns if c in avail_cols] if columns else list(pf.schema_arrow.names)
                    if not read_cols:
                        del pf
                        continue
                    for batch in pf.iter_batches(batch_size=8, columns=read_cols, use_threads=False):
                        col_arrays = {c: batch.column(i) for i, c in enumerate(read_cols)}
                        n_rows = batch.num_rows
                        for ri in range(n_rows):
                            yield {c: col_arrays[c][ri].as_py() for c in read_cols}
                        del col_arrays, batch
                        trim_memory()
                    del pf
                finally:
                    try:
                        local_shard.unlink(missing_ok=True)
                    except Exception:
                        pass
                    trim_memory()
        return

    # Fallback to `datasets` streaming only if parquet listing returns nothing
    ds = _load_hf_stream(repo_id, config_name=config_name, split=split)
    for idx, row in enumerate(ds):
        yield dict(row)
        if (idx + 1) % 256 == 0:
            trim_memory()


def _iter_fleurs_targz_examples(lang: str, cfg_name: str) -> Iterator[tuple[np.ndarray, str, str]]:
    """Stream `google/fleurs` directly from `.tsv` + `.tar.gz` (~10 MB RAM, zero giant Parquet row-groups)."""
    import tarfile

    from huggingface_hub import hf_hub_download

    for split_name in ("train", "dev", "test"):
        with tempfile.TemporaryDirectory(prefix=f"fleurs_{lang}_") as tmp_dir:
            try:
                tsv_path = Path(
                    hf_hub_download(
                        repo_id=FLEURS_REPO,
                        filename=f"data/{cfg_name}/{split_name}.tsv",
                        repo_type="dataset",
                        local_dir=tmp_dir,
                    )
                )
                tar_path = Path(
                    hf_hub_download(
                        repo_id=FLEURS_REPO,
                        filename=f"data/{cfg_name}/audio/{split_name}.tar.gz",
                        repo_type="dataset",
                        local_dir=tmp_dir,
                    )
                )
            except Exception:
                continue

            meta_map: dict[str, tuple[str, str]] = {}
            with open(tsv_path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 3:
                        continue
                    rec_id = parts[0].strip()
                    fname = Path(parts[1].strip()).name
                    text = (parts[2] or (parts[3] if len(parts) > 3 else "")).strip()
                    if fname and text:
                        meta_map[fname] = (text, rec_id or fname)

            try:
                with tarfile.open(str(tar_path), "r|gz") as tf:
                    for member in tf:
                        if not member.isfile():
                            continue
                        fname = Path(member.name).name
                        entry = meta_map.get(fname)
                        if entry is None:
                            continue
                        text, spk = entry
                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        raw = fobj.read()
                        try:
                            wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
                        except Exception:
                            continue
                        if wav.ndim > 1:
                            wav = wav.mean(axis=1)
                        yield resample_to_24k(wav, int(sr)), text, f"fleurs_{lang}_{spk}"
            finally:
                try:
                    tar_path.unlink(missing_ok=True)
                    tsv_path.unlink(missing_ok=True)
                except Exception:
                    pass
                trim_memory()


def iter_tier2_lang_examples(
    lang: str,
    include_indictts: bool = True,
) -> Iterator[tuple[np.ndarray, str, str]]:
    """Yield `(pcm_24k, text, speaker_key)` by low-RAM streaming for `lang`."""
    if lang in CML_TTS_CONFIGS:
        cfg_name = CML_TTS_CONFIGS[lang]
        cols = ("audio", "transcript", "text", "client_id", "speaker_id")
        for idx, row in enumerate(_iter_hf_rows(CML_TTS_REPO, config_name=cfg_name, split="train", columns=cols)):
            dec = _decode_hf_audio_field(row.get("audio"))
            if dec is None:
                continue
            wav, sr = dec
            text = str(row.get("transcript") or row.get("text") or "").strip()
            if not text:
                continue
            spk = str(row.get("client_id") or row.get("speaker_id") or f"{lang}_cml_{idx}").strip()
            yield resample_to_24k(wav, sr), text, f"cml_{lang}_{spk}"
        return

    if lang in STUDIO_TTS_SOURCES:
        repo_id, cfg_name, split_name, text_cols, spk_cols = STUDIO_TTS_SOURCES[lang]
        cols = ("audio", *text_cols, *spk_cols)
        for row in _iter_hf_rows(repo_id, config_name=cfg_name, split=split_name, columns=cols):
            dec = _decode_hf_audio_field(row.get("audio"))
            if dec is None:
                continue
            wav, sr = dec
            text = ""
            for tc in text_cols:
                val = row.get(tc)
                if val is not None and str(val).strip():
                    text = str(val).strip()
                    break
            if not text:
                continue
            spk = "spk0"
            for sc in spk_cols:
                val = row.get(sc)
                if val is not None and str(val).strip():
                    spk = str(val).strip()
                    break
            yield resample_to_24k(wav, sr), text, f"studio_{lang}_{spk}"
        return

    if lang in FLEURS_CONFIGS:
        cfg_name = FLEURS_CONFIGS[lang]
        yield from _iter_fleurs_targz_examples(lang, cfg_name)

        if include_indictts and lang in INDICTTS_REPOS:
            repo = INDICTTS_REPOS[lang]
            ind_cols = ("audio", "text", "transcript", "gender", "speaker_id", "speaker")
            try:
                for idx, row in enumerate(_iter_hf_rows(repo, config_name=None, split="train", columns=ind_cols)):
                    dec = _decode_hf_audio_field(row.get("audio"))
                    if dec is None:
                        continue
                    wav, sr = dec
                    text = str(row.get("text") or row.get("transcript") or "").strip()
                    if not text:
                        continue
                    spk = str(row.get("gender") or row.get("speaker_id") or row.get("speaker") or "spk0").strip()
                    yield resample_to_24k(wav, sr), text, f"indictts_{lang}_{spk}"
            except Exception as exc:
                print(f"[{lang}] Optional IndicTTS supplement {repo} skipped: {exc}", flush=True)
        return

    raise ValueError(f"Unsupported Tier 2 language: {lang!r}. Expected one of {TIER2_NON_EN_LANGS}")


def build_lang_shard(
    lang: str,
    out_dir: Path,
    vocab: Mapping[str, int],
    hours_per_lang: float = 6.0,
    ws_sess: Any | None = None,
    alkove_timbre: Any | None = None,
    include_indictts: bool = True,
    ogg_quality: float = 0.2,
    min_sec: float = 1.5,
    max_sec: float = 12.0,
    seed: int = 42,
    max_hours_per_speaker: float = 0.0,
) -> dict[str, Any]:
    """Stream and build one resumable Tier 2 language shard `<out_dir>/<lang>/`."""
    lang_dir = out_dir / lang
    done_path = lang_dir / "DONE"
    meta_path = lang_dir / "meta.json"
    if done_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(
            f"[tier2:{lang}] Skipping (DONE exists: n_clips={meta.get('n_clips')}, hours={meta.get('hours')})",
            flush=True,
        )
        return meta

    t0 = time.perf_counter()
    print(
        f"[tier2:{lang}] Streaming target={hours_per_lang:.2f}h -> {lang_dir} (RSS={get_rss_mb():.1f}MB)",
        flush=True,
    )
    writer = Tier2ShardWriter(
        lang=lang,
        out_dir=lang_dir,
        vocab=vocab,
        ws_sess=ws_sess,
        alkove_timbre=alkove_timbre,
        ogg_quality=ogg_quality,
        min_sec=min_sec,
        max_sec=max_sec,
        max_hours_per_speaker=max_hours_per_speaker,
    )
    try:
        for pcm_24k, text, spk_key in iter_tier2_lang_examples(lang, include_indictts=include_indictts):
            added = writer.add_clip(pcm_24k, text, speaker_key=spk_key)
            if added and writer.n_clips % 250 == 0:
                dt = max(time.perf_counter() - t0, 1e-6)
                print(
                    f"  [tier2:{lang}] clips={writer.n_clips} hours={writer.hours:.2f}/{hours_per_lang:.2f} "
                    f"({writer.n_clips / dt:.1f} clip/s) | ogg={writer.ogg_cursor / (1024 * 1024):.1f}MB | "
                    f"RSS={get_rss_mb():.1f}MB",
                    flush=True,
                )
                trim_memory()
            if writer.hours >= hours_per_lang:
                break
        meta = writer.finalize(seed=seed)
    except Exception:
        writer.close_streams()
        raise

    _clear_hf_cache_if_large(max_gb=1.0)
    trim_memory()
    print(
        f"[tier2:{lang}] DONE in {time.perf_counter() - t0:.1f}s | clips={meta['n_clips']} "
        f"hours={meta['hours']:.2f}h spks={meta['n_speakers']} "
        f"ogg={meta['ogg_bytes'] / (1024 * 1024):.1f}MB | RSS={get_rss_mb():.1f}MB",
        flush=True,
    )
    return meta


# ---------------------------------------------------------------------------
# 10K-Speaker GLOBE_V2 Streaming Builder (Exact globe_refs_4k Format)
# ---------------------------------------------------------------------------


def build_globe_10k_refs(
    out_dir: Path,
    max_speakers: int = 10000,
    wespeaker_onnx: Path | None = None,
    min_sec: float = 2.5,
    max_sec: float = 8.0,
    unseen_speakers: int = 30,
    threads: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Stream `MushanW/GLOBE_V2` val+test (preserving exact 30 unseen eval speakers) + train shards up to 10K speakers."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    done_path = out_dir / "DONE"
    meta_path = out_dir / "meta.json"
    if done_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(
            f"[globe10k] Skipping (DONE exists: speakers={meta.get('num_speakers')})",
            flush=True,
        )
        return meta

    t0 = time.perf_counter()
    configure_cpu_threads(threads)
    out_dir.mkdir(parents=True, exist_ok=True)

    ws_path = ensure_wespeaker_onnx(out_dir, wespeaker_onnx=wespeaker_onnx)
    ws_sess = load_wespeaker_session(ws_path, threads=threads)
    alkove_timbre = _try_load_alkove()

    val_test_shards = discover_val_test_shards()
    # Discover up to 40 train shards (164 total in GLOBE_V2; ~20-30 shards easily cover 10K unique speakers)
    train_shards = discover_train_shards(40)
    shards = [*val_test_shards, *train_shards]
    n_val_test_shards = len(val_test_shards)

    print(
        f"[globe10k] Streaming up to {max_speakers} speakers from {GLOBE_REPO} "
        f"({n_val_test_shards} val/test + up to {len(train_shards)} train shards) | "
        f"alkove={'YES' if alkove_timbre is not None else 'NO'} | RSS={get_rss_mb():.1f}MB",
        flush=True,
    )

    ogg_path = out_dir / "audio_16k.ogg.bin"
    ogg_cursor = 0
    audio_offsets: list[int] = []
    audio_lens: list[int] = []
    pcm_lens_16k: list[int] = []
    ws_embs: list[np.ndarray] = []
    alk_embs: list[np.ndarray] = []
    lf0_means: list[float] = []
    speaker_ids: list[str] = []
    raw_accents: list[str] = []
    seen_speakers: set[str] = set()
    accent_counts: collections.Counter[str] = collections.Counter()
    n_val_test_speakers = 0

    with tempfile.TemporaryDirectory(prefix="globe10k_shard_") as tmp_dir, open(ogg_path, "wb") as ogg_f:
        tmp_path = Path(tmp_dir)
        for shard_idx, shard in enumerate(shards, start=1):
            if len(seen_speakers) >= max_speakers:
                break
            local_shard = Path(
                hf_hub_download(
                    repo_id=GLOBE_REPO,
                    filename=shard,
                    repo_type="dataset",
                    local_dir=str(tmp_path),
                )
            )
            pf = pq.ParquetFile(str(local_shard))
            for rg in range(pf.num_row_groups):
                if len(seen_speakers) >= max_speakers:
                    break
                tbl = pf.read_row_group(rg, columns=["audio", "speaker_id", "accent", "duration"])
                aud_col = tbl["audio"]
                spk_col = tbl["speaker_id"]
                acc_col = tbl["accent"]
                dur_col = tbl["duration"]

                for ri in range(tbl.num_rows):
                    if len(seen_speakers) >= max_speakers:
                        break
                    spk_raw = str(spk_col[ri].as_py() or "").strip()
                    if not spk_raw or spk_raw in seen_speakers:
                        continue

                    meta_dur = dur_col[ri].as_py()
                    if meta_dur is not None:
                        md = float(meta_dur)
                        if md < min_sec - 0.15 or md > max_sec + 0.15:
                            continue

                    aud_obj = aud_col[ri].as_py()
                    if not aud_obj or not aud_obj.get("bytes"):
                        continue

                    x16 = decode_audio_16k(aud_obj["bytes"])
                    if x16 is None:
                        continue
                    dur_s = len(x16) / float(SR_16K)
                    if dur_s < min_sec or dur_s > max_sec:
                        continue
                    rms = float(np.sqrt(np.mean(x16 * x16)))
                    if not math.isfinite(rms) or rms < 0.01:
                        continue
                    peak = float(np.max(np.abs(x16)))
                    if peak > 0.99:
                        x16 = x16 * (0.95 / peak)

                    lf0_m = compute_mean_voiced_lf0_16k(x16)
                    if lf0_m is None:
                        continue
                    ws_e = extract_wespeaker_emb_16k(ws_sess, x16)
                    if ws_e is None:
                        continue
                    if alkove_timbre is not None:
                        alk_e = extract_alkove_emb_16k(alkove_timbre, x16)
                        if alk_e is None:
                            continue
                    else:
                        alk_e = np.zeros((ALKOVE_DIM,), dtype=np.float32)

                    ogg_bytes = encode_ogg_16k(x16)
                    ogg_f.write(ogg_bytes)
                    audio_offsets.append(ogg_cursor)
                    audio_lens.append(len(ogg_bytes))
                    ogg_cursor += len(ogg_bytes)
                    pcm_lens_16k.append(len(x16))

                    ws_embs.append(ws_e)
                    alk_embs.append(alk_e)
                    lf0_means.append(lf0_m)
                    raw_acc = str(acc_col[ri].as_py() or "").strip() or "unknown"
                    speaker_ids.append(spk_raw)
                    raw_accents.append(raw_acc)
                    seen_speakers.add(spk_raw)
                    accent_counts[raw_acc] += 1

                    if len(seen_speakers) % 500 == 0:
                        dt = max(time.perf_counter() - t0, 1e-6)
                        print(
                            f"  [globe10k] speakers={len(seen_speakers)}/{max_speakers} "
                            f"accents={len(accent_counts)} ({len(seen_speakers) / dt:.1f} spk/s) | "
                            f"ogg={ogg_cursor / (1024 * 1024):.1f}MB | RSS={get_rss_mb():.1f}MB",
                            flush=True,
                        )
                del tbl
            del pf
            if shard_idx <= n_val_test_shards:
                n_val_test_speakers = len(speaker_ids)
            # Delete downloaded parquet shard immediately to keep disk usage near 0
            try:
                if local_shard.is_file():
                    local_shard.unlink()
            except OSError:
                pass
            trim_memory()

    n_spks = len(speaker_ids)
    if n_spks == 0:
        raise RuntimeError("No valid speakers extracted from GLOBE_V2!")

    unseen_pool_accents = raw_accents[:n_val_test_speakers] if n_val_test_speakers > 0 else raw_accents
    unseen_idx = select_diverse_unseen_indices(unseen_pool_accents, n_unseen=unseen_speakers, seed=seed)
    split = np.zeros(n_spks, dtype=np.int32)
    if unseen_idx:
        split[np.asarray(unseen_idx, dtype=np.int64)] = 2

    np.save(out_dir / "audio_offsets.npy", np.asarray(audio_offsets, dtype=np.int64))
    np.save(out_dir / "audio_lens.npy", np.asarray(audio_lens, dtype=np.int64))
    np.save(out_dir / "pcm_lens_16k.npy", np.asarray(pcm_lens_16k, dtype=np.int64))
    np.save(out_dir / "ws_embs.npy", np.stack(ws_embs, axis=0).astype(np.float32))
    np.save(out_dir / "alkove_embs.npy", np.stack(alk_embs, axis=0).astype(np.float32))
    np.save(out_dir / "lf0_means.npy", np.asarray(lf0_means, dtype=np.float32))
    np.save(out_dir / "split.npy", split)

    unseen_accents = collections.Counter(raw_accents[i] for i in unseen_idx)
    meta = {
        "source_repo": GLOBE_REPO,
        "max_speakers": int(max_speakers),
        "sample_rate": SR_16K,
        "num_speakers": n_spks,
        "num_val_test_speakers": int(n_val_test_speakers),
        "num_train_speakers": int((split == 0).sum()),
        "num_unseen_speakers": int((split == 2).sum()),
        "num_unique_accents": len(accent_counts),
        "accents": dict(sorted(accent_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "unseen_speaker_indices": unseen_idx,
        "unseen_accents": dict(sorted(unseen_accents.items(), key=lambda kv: (-kv[1], kv[0]))),
        "speaker_ids": speaker_ids,
        "speaker_accents": raw_accents,
        "ogg_bytes": int(ogg_cursor),
        "has_alkove": bool(alkove_timbre is not None),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    done_path.write_text(f"ok num_speakers={n_spks}\n", encoding="utf-8")
    print(
        f"[globe10k] DONE in {meta['elapsed_s']:.1f}s | speakers={n_spks} "
        f"(train={meta['num_train_speakers']}, unseen={meta['num_unseen_speakers']}) | "
        f"ogg={ogg_cursor / (1024 * 1024):.1f}MB",
        flush=True,
    )
    return meta


def run_dry_run_check(out_dir: Path | None = None) -> dict[str, Any]:
    """Run a local 2-clip synthetic shard writer check without network/HF access."""
    vocab = build_universal_ipa_vocab()
    with tempfile.TemporaryDirectory(prefix="chotu_v08_dryrun_") as tmp_dir:
        root = Path(out_dir) if out_dir is not None else Path(tmp_dir)
        lang_dir = root / "es"
        writer = Tier2ShardWriter(lang="es", out_dir=lang_dir, vocab=vocab, min_sec=0.5, max_sec=10.0)
        rng = np.random.default_rng(42)
        t = np.arange(int(2.0 * FS), dtype=np.float32) / float(FS)
        for i in range(2):
            f0 = 150.0 + 40.0 * i
            pcm = (0.18 * np.sin(2.0 * np.pi * f0 * t) + 0.05 * np.sin(4.0 * np.pi * f0 * t) + 0.005 * rng.standard_normal(len(t))).astype(np.float32)
            ok = writer.add_clip(pcm, text="hola mundo", speaker_key=f"spk_{i}", phoneme_ids=[12, 24, 35, 18, 42, 15, 29, 8])
            if not ok:
                raise RuntimeError(f"Dry-run clip {i} rejected unexpectedly")
        meta = writer.finalize(seed=42)
        m48 = np.load(lang_dir / "mcep48.npy", mmap_mode="r")
        shape, dtype = m48.shape, m48.dtype
        del m48
        if dtype != np.float16 or shape[1] != N_MCEP_V07:
            raise RuntimeError(f"Unexpected mcep48 shape/dtype: {shape} {dtype}")
        if not (lang_dir / "DONE").is_file():
            raise RuntimeError("Missing DONE marker")
        return meta


def _parse_langs(langs_arg: str) -> list[str]:
    raw = langs_arg.strip().lower()
    if raw in ("all", ""):
        return list(TIER2_NON_EN_LANGS)
    if raw in ("none", "skip"):
        return []
    out: list[str] = []
    for item in raw.split(","):
        code = item.strip()
        if not code or code == "en":
            continue
        if code not in TIER2_NON_EN_LANGS:
            raise ValueError(f"Unknown Tier 2 language {code!r}; valid: {TIER2_NON_EN_LANGS}")
        if code not in out:
            out.append(code)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build Chotu TTS v0.8 Tier 2 Multilingual Data + 10K GLOBE_V2 Refs.")
    ap.add_argument("--out-dir", type=Path, default=Path("/root/tiny_dsp_tts/data/v08_tier2"))
    ap.add_argument("--v04-dir", type=Path, default=Path("/root/tiny_dsp_tts/data/v04_data"))
    ap.add_argument("--globe-out-dir", type=Path, default=Path("/root/tiny_dsp_tts/data/globe_refs_10k"))
    ap.add_argument("--hours-per-lang", type=float, default=6.0)
    ap.add_argument("--max-hours-per-speaker", type=float, default=0.0, help="Optional per-speaker hour cap (0 = disabled)")
    ap.add_argument("--globe-speakers", type=int, default=10000)
    ap.add_argument("--langs", type=str, default="all", help="'all', 'none', or comma-separated codes")
    ap.add_argument("--build-globe10k", action="store_true", help="Stream and build 10K-speaker GLOBE_V2 bank")
    ap.add_argument("--no-indictts", action="store_true", help="Disable IndicTTS supplement for Indic langs")
    ap.add_argument("--wespeaker-onnx", type=Path, default=None)
    ap.add_argument("--ogg-quality", type=float, default=0.2)
    ap.add_argument("--min-sec", type=float, default=1.5)
    ap.add_argument("--max-sec", type=float, default=12.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run-check", action="store_true", help="Run local 2-clip synthetic shard check and exit")
    args = ap.parse_args(argv)

    if args.dry_run_check:
        meta = run_dry_run_check()
        print(f"[dry-run] PASS | lang={meta['lang']} clips={meta['n_clips']} frames={meta['total_frames']}", flush=True)
        return

    configure_cpu_threads(args.threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Save 256-slot Universal IPA vocab into --out-dir
    v04_vocab_path = args.v04_dir / "vocab.json"
    vocab = load_universal_ipa_vocab(v04_vocab_path if v04_vocab_path.is_file() else None)
    vocab_out = args.out_dir / "vocab_ipa256.json"
    vocab_out.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[tier2] Saved Universal IPA vocab ({len(vocab)} entries) -> {vocab_out}", flush=True)

    langs = _parse_langs(args.langs)
    ws_onnx = args.wespeaker_onnx
    if ws_onnx is None and (args.v04_dir / "voxceleb_resnet34_LM.onnx").is_file():
        ws_onnx = args.v04_dir / "voxceleb_resnet34_LM.onnx"

    if langs:
        ws_path = ensure_wespeaker_onnx(args.out_dir, wespeaker_onnx=ws_onnx)
        ws_sess = load_wespeaker_session(ws_path, threads=args.threads)
        alkove_timbre = _try_load_alkove()
        print(
            f"[tier2] Building {len(langs)} languages ({args.hours_per_lang:.1f}h/lang) | "
            f"alkove={'YES' if alkove_timbre is not None else 'NO'}",
            flush=True,
        )
        for lang in langs:
            build_lang_shard(
                lang=lang,
                out_dir=args.out_dir,
                vocab=vocab,
                hours_per_lang=args.hours_per_lang,
                ws_sess=ws_sess,
                alkove_timbre=alkove_timbre,
                include_indictts=not args.no_indictts,
                ogg_quality=args.ogg_quality,
                min_sec=args.min_sec,
                max_sec=args.max_sec,
                seed=args.seed,
                max_hours_per_speaker=args.max_hours_per_speaker,
            )

    if args.build_globe10k:
        build_globe_10k_refs(
            out_dir=args.globe_out_dir,
            max_speakers=args.globe_speakers,
            wespeaker_onnx=ws_onnx,
            threads=args.threads,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()


__all__ = [
    "TIER2_NON_EN_LANGS",
    "CML_TTS_CONFIGS",
    "STUDIO_TTS_SOURCES",
    "FLEURS_CONFIGS",
    "INDICTTS_REPOS",
    "Tier2ShardWriter",
    "build_lang_shard",
    "build_globe_10k_refs",
    "run_dry_run_check",
    "main",
]
