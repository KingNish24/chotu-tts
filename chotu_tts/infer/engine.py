"""High-level ChotuTTS inference engine."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from chotu_tts.infer.hub import (
    download_model,
    load_voice_embedding,
    normalize_version,
)
from chotu_tts.infer.streaming import SAMPLE_RATE, StreamingSynthesizer


class ChotuTTS:
    """High-level text-to-speech interface for Chotu-TTS ONNX models (v0.1..v0.5)."""

    def __init__(
        self,
        version: str = "v0.5",
        quant: str = "int8_all",
        model_path: str | Path | None = None,
        providers: list[str] | None = None,
        num_threads: int | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.version = normalize_version(version)
        self.quant = quant
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.model_path = download_model(
            version=self.version,
            quant=self.quant,
            model_path=model_path,
            cache_dir=self.cache_dir,
        )
        self.synthesizer = StreamingSynthesizer(
            model_path=self.model_path,
            version=self.version,
            providers=providers,
            num_threads=num_threads,
            sample_rate=SAMPLE_RATE,
        )
        self.sample_rate = self.synthesizer.sample_rate
        self._voice_cache: dict[str, np.ndarray] = {}

    def _text_to_ids(self, text: str) -> np.ndarray:
        from chotu_tts.core.g2p import text_to_ids

        ids = text_to_ids(text)
        return np.asarray(ids, dtype=np.int64)

    def _resolve_voice(
        self,
        voice: str | np.ndarray | None = None,
        voice_path: str | Path | None = None,
    ) -> np.ndarray | None:
        if self.synthesizer.voice_dim == 0:
            return None
        if isinstance(voice, np.ndarray):
            return np.asarray(voice, dtype=np.float32)

        cache_key = f"{voice or ''}|{voice_path or ''}"
        if cache_key in self._voice_cache:
            return self._voice_cache[cache_key]

        emb = load_voice_embedding(
            version=self.version,
            voice=voice,
            voice_path=voice_path,
            cache_dir=self.cache_dir,
        )
        if emb is not None:
            self._voice_cache[cache_key] = emb
        return emb

    def stream(
        self,
        text: str,
        voice: str | np.ndarray | None = None,
        voice_path: str | Path | None = None,
        speed: float = 1.0,
        **kwargs: Any,
    ) -> Iterator[np.ndarray]:
        """Stream float32 24 kHz audio chunks for input text."""
        ids = self._text_to_ids(text)
        voice_vec = self._resolve_voice(voice=voice, voice_path=voice_path)
        yield from self.synthesizer.stream_ids(
            ids,
            voice_vec=voice_vec,
            speed=speed,
            **kwargs,
        )

    def speak(
        self,
        text: str,
        voice: str | np.ndarray | None = None,
        voice_path: str | Path | None = None,
        speed: float = 1.0,
        **kwargs: Any,
    ) -> tuple[np.ndarray, int]:
        """Synthesize full utterance and return `(audio_f32, sample_rate)`."""
        chunks = list(
            self.stream(
                text,
                voice=voice,
                voice_path=voice_path,
                speed=speed,
                **kwargs,
            )
        )
        audio = (
            np.concatenate(chunks, axis=0).astype(np.float32)
            if chunks
            else np.zeros(0, dtype=np.float32)
        )
        return audio, self.sample_rate

    @staticmethod
    def save_wav(path: str | Path, audio: np.ndarray, sr: int = SAMPLE_RATE) -> Path:
        """Write a 1D float32 audio array to a 16-bit mono PCM WAV file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        x = np.asarray(audio, dtype=np.float64).reshape(-1)
        if x.size > 0 and not np.all(np.isfinite(x)):
            raise ValueError(f"Cannot save non-finite audio to {out_path}")

        peak = float(np.max(np.abs(x))) if x.size > 0 else 0.0
        if peak > 0.99:
            x = x * (0.99 / peak)

        pcm = np.clip(np.round(x * 32767.0), -32768, 32767).astype("<i2")
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm.tobytes())
        return out_path

    def benchmark(
        self,
        text: str = "Hi, I am Chotu, a tiny streaming text to speech model running locally on CPU.",
        runs: int = 3,
        voice: str | np.ndarray | None = None,
        voice_path: str | Path | None = None,
        speed: float = 1.0,
        warmup: int = 1,
    ) -> dict[str, float]:
        """Benchmark TTFA, latency, and real-time factor over multiple runs."""
        ids = self._text_to_ids(text)
        voice_vec = self._resolve_voice(voice=voice, voice_path=voice_path)

        for _ in range(max(0, warmup)):
            self.synthesizer.synthesize_ids(ids, voice_vec=voice_vec, speed=speed)

        ttfas: list[float] = []
        totals: list[float] = []
        rtfs: list[float] = []
        audio_sec = 0.0

        n_runs = max(1, int(runs))
        for _ in range(n_runs):
            _, stats = self.synthesizer.synthesize_ids(ids, voice_vec=voice_vec, speed=speed)
            ttfas.append(stats.ttfa_ms)
            totals.append(stats.total_ms)
            rtfs.append(stats.rtf)
            audio_sec = stats.audio_sec

        mean_rtf = float(np.mean(rtfs))
        return {
            "runs": float(n_runs),
            "ttfa_ms_mean": float(np.mean(ttfas)),
            "ttfa_ms_min": float(np.min(ttfas)),
            "total_ms_mean": float(np.mean(totals)),
            "audio_sec": float(audio_sec),
            "rtf_mean": mean_rtf,
            "rtfx_mean": 1.0 / max(mean_rtf, 1e-9) if audio_sec > 0 else 0.0,
        }
