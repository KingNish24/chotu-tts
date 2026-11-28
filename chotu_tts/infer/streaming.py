"""Stateful streaming ONNX Runtime synthesizer for Chotu-TTS v0.1 through v0.5."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

SAMPLE_RATE = 24000

_ORT_DTYPE_MAP: dict[str, Any] = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(bool)": np.bool_,
}

_NON_STATE_INPUTS: frozenset[str] = frozenset(
    {
        "phoneme_chunk",
        "input_ids",
        "voice_vec",
        "voice",
        "speaker_emb",
        "speaker_id",
        "commit_len",
        "speed",
        "num_dec_loops",
        "tok_start",
        "tok_end",
        "frame_start",
        "frame_end",
    }
)

_VOICE_INPUT_NAMES: tuple[str, ...] = ("voice_vec", "voice", "speaker_emb")
_AUDIO_OUTPUT_NAMES: tuple[str, ...] = ("audio_chunk", "waveform", "audio")


@dataclass
class StreamStats:
    """Latency and throughput metrics from a streaming synthesis pass."""

    ttfa_ms: float = 0.0
    total_ms: float = 0.0
    audio_sec: float = 0.0
    rtf: float = 0.0
    rtfx: float = 0.0
    n_chunks: int = 0
    chunk_latencies_ms: list[float] = field(default_factory=list)


class StreamingSynthesizer:
    """Streaming ONNX Runtime engine auto-adapting across Chotu-TTS v0.1..v0.5."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        session: Any | None = None,
        version: str | None = None,
        providers: list[str] | None = None,
        num_threads: int | None = None,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        if session is None and model_path is None:
            raise ValueError("Provide either model_path or an initialized ONNX Runtime session.")

        self.model_path = Path(model_path) if model_path is not None else None
        self.version = version
        self.sample_rate = int(sample_rate)
        self.last_stats = StreamStats()

        if session is not None:
            self.session = session
        else:
            import onnxruntime as ort

            so = ort.SessionOptions()
            if num_threads is not None and num_threads > 0:
                so.intra_op_num_threads = int(num_threads)
                so.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=so,
                providers=providers or ["CPUExecutionProvider"],
            )

        self.input_meta: dict[str, Any] = {inp.name: inp for inp in self.session.get_inputs()}
        self.output_meta: dict[str, Any] = {out.name: out for out in self.session.get_outputs()}
        self.output_names: list[str] = [out.name for out in self.session.get_outputs()]

        self.is_v1_protocol: bool = "input_ids" in self.input_meta and "kv1_cache_in" in self.input_meta
        self.voice_input_name: str | None = next(
            (name for name in _VOICE_INPUT_NAMES if name in self.input_meta),
            None,
        )
        self.audio_output_name: str = next(
            (name for name in _AUDIO_OUTPUT_NAMES if name in self.output_meta),
            self.output_names[0] if self.output_names else "audio_chunk",
        )
        self.has_speed_input: bool = "speed" in self.input_meta
        self.state_input_names: list[str] = [
            name for name in self.input_meta if name not in _NON_STATE_INPUTS
        ]
        self.state_output_map: dict[str, str] = self._build_state_output_map()

    @property
    def voice_dim(self) -> int:
        """Expected voice/speaker embedding dimension, or 0 for single-speaker models."""
        if self.voice_input_name is None:
            return 0
        shape = getattr(self.input_meta[self.voice_input_name], "shape", None) or []
        if shape:
            last = shape[-1]
            if isinstance(last, int) and last > 0:
                return last
        return 256

    def _build_state_output_map(self) -> dict[str, str]:
        """Map ONNX output tensor names back to next-step state input names."""
        state_set = set(self.state_input_names)
        mapping: dict[str, str] = {}
        for out_name in self.output_names:
            if out_name.startswith("new_") and out_name[4:] in state_set:
                mapping[out_name] = out_name[4:]
            elif out_name.endswith("_out") and f"{out_name[:-4]}_in" in state_set:
                mapping[out_name] = f"{out_name[:-4]}_in"
            elif out_name in state_set:
                mapping[out_name] = out_name
        return mapping

    def init_states(self) -> dict[str, np.ndarray]:
        """Allocate zero-initialized streaming state tensors from ONNX input metadata."""
        states: dict[str, np.ndarray] = {}
        for name in self.state_input_names:
            meta = self.input_meta[name]
            dtype = _ORT_DTYPE_MAP.get(getattr(meta, "type", "tensor(float)"), np.float32)
            raw_shape = getattr(meta, "shape", ()) or ()
            resolved: list[int] = []
            for dim in raw_shape:
                if isinstance(dim, int) and dim >= 0:
                    resolved.append(dim)
                elif self.is_v1_protocol and name in ("kv1_cache_in", "kv2_cache_in"):
                    resolved.append(0)
                else:
                    resolved.append(1)

            if name == "f0_prev2_in":
                states[name] = np.full(resolved or [1, 4], 140.0, dtype=np.float32)
            else:
                states[name] = np.zeros(resolved, dtype=dtype)
        return states

    def _prepare_voice(self, voice_vec: np.ndarray | None) -> np.ndarray | None:
        if self.voice_input_name is None:
            return None
        dim = self.voice_dim
        if voice_vec is None:
            return np.zeros((1, dim), dtype=np.float32)
        arr = np.asarray(voice_vec, dtype=np.float32).reshape(1, -1)
        if dim > 0 and arr.shape[1] != dim:
            raise ValueError(
                f"Voice embedding dim mismatch: model expects {dim}, got {arr.shape[1]}."
            )
        return arr

    def stream_ids(
        self,
        phoneme_ids: np.ndarray | list[int],
        *,
        voice_vec: np.ndarray | None = None,
        speed: float = 1.0,
        first_chunk_commit: int = 4,
        first_chunk_halo: int = 4,
        chunk_size: int = 64,
        halo: int = 8,
        num_dec_loops: int = 4,
    ) -> Iterator[np.ndarray]:
        """Yield 1D float32 24 kHz audio chunks for a phoneme ID sequence."""
        ids = np.asarray(phoneme_ids, dtype=np.int64).reshape(-1)
        if ids.size == 0:
            self.last_stats = StreamStats()
            return

        if self.is_v1_protocol:
            yield from self._stream_v1(ids, speed=speed, num_dec_loops=num_dec_loops)
        else:
            yield from self._stream_v2(
                ids,
                voice_vec=voice_vec,
                speed=speed,
                first_chunk_commit=first_chunk_commit,
                first_chunk_halo=first_chunk_halo,
                chunk_size=chunk_size,
                halo=halo,
            )

    def _stream_v2(
        self,
        ids: np.ndarray,
        *,
        voice_vec: np.ndarray | None,
        speed: float,
        first_chunk_commit: int,
        first_chunk_halo: int,
        chunk_size: int,
        halo: int,
    ) -> Iterator[np.ndarray]:
        total_tokens = int(ids.size)
        states = self.init_states()
        voice_arr = self._prepare_voice(voice_vec)
        phoneme_key = "phoneme_chunk" if "phoneme_chunk" in self.input_meta else "input_ids"
        audio_idx = self.output_names.index(self.audio_output_name)

        chunk_latencies: list[float] = []
        total_samples = 0
        pos = 0
        chunk_idx = 0
        t_start = time.perf_counter()
        ttfa_ms = 0.0

        while pos < total_tokens:
            c_size = first_chunk_commit if chunk_idx == 0 else chunk_size
            c_halo = first_chunk_halo if chunk_idx == 0 else halo
            commit = min(c_size, total_tokens - pos)
            end = min(total_tokens, pos + commit + c_halo)

            feed: dict[str, np.ndarray] = {
                phoneme_key: ids[pos:end][None, :],
                **states,
            }
            if "commit_len" in self.input_meta:
                feed["commit_len"] = np.array([commit], dtype=np.int64)
            if self.voice_input_name is not None and voice_arr is not None:
                feed[self.voice_input_name] = voice_arr
            if self.has_speed_input:
                feed["speed"] = np.array([float(speed)], dtype=np.float32)

            t0 = time.perf_counter()
            outputs = self.session.run(self.output_names, feed)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            chunk_latencies.append(elapsed_ms)

            if chunk_idx == 0:
                ttfa_ms = (time.perf_counter() - t_start) * 1000.0

            for out_name, out_val in zip(self.output_names, outputs):
                target_state = self.state_output_map.get(out_name)
                if target_state is not None:
                    states[target_state] = out_val

            chunk = np.asarray(outputs[audio_idx], dtype=np.float32).reshape(-1)
            chunk = np.clip(chunk, -1.0, 1.0)
            total_samples += int(chunk.size)
            pos += commit
            chunk_idx += 1
            yield chunk

        total_ms = float(sum(chunk_latencies))
        audio_sec = total_samples / float(self.sample_rate)
        rtf = (total_ms / 1000.0) / max(audio_sec, 1e-9)
        self.last_stats = StreamStats(
            ttfa_ms=ttfa_ms,
            total_ms=total_ms,
            audio_sec=audio_sec,
            rtf=rtf,
            rtfx=1.0 / max(rtf, 1e-9) if audio_sec > 0 else 0.0,
            n_chunks=len(chunk_latencies),
            chunk_latencies_ms=chunk_latencies,
        )

    def _stream_v1(
        self,
        ids: np.ndarray,
        *,
        speed: float,
        num_dec_loops: int,
    ) -> Iterator[np.ndarray]:
        """Wait-2 sliding-window streaming loop for Chotu-TTS v0.1 ONNX graphs."""
        if ids[0] != 0 or ids[-1] != 0:
            ids = np.concatenate([[0], ids, [0]]).astype(np.int64)
        total_tokens = int(ids.size)
        states = self.init_states()
        out_idx = {name: i for i, name in enumerate(self.output_names)}
        audio_idx = out_idx[self.audio_output_name]

        speed_arr = np.array([float(speed)], dtype=np.float32)
        loops_arr = np.array([max(1, min(10, int(num_dec_loops)))], dtype=np.int64)

        chunk_latencies: list[float] = []
        total_samples = 0
        tok_a = 0
        f_local = 0
        chunk_idx = 0
        t_start = time.perf_counter()
        ttfa_ms = 0.0

        while tok_a < total_tokens:
            step_frames = 4 + chunk_idx * 16
            min_tokens = 4 if chunk_idx == 0 else int(np.ceil((f_local + step_frames + 6) / 1.5))
            win_tokens = min(256, max(4 + chunk_idx * 8, min_tokens))
            tok_b = min(total_tokens, tok_a + win_tokens)

            win_s = max(0, tok_a - 16)
            win_ids = ids[win_s:tok_b][None, :]
            rel_start = tok_a - win_s
            rel_end = tok_b - win_s
            is_last_window = tok_b >= total_tokens

            feed: dict[str, np.ndarray] = {
                "input_ids": win_ids,
                "speed": speed_arr,
                "num_dec_loops": loops_arr,
                "tok_start": np.array([rel_start], dtype=np.int64),
                "tok_end": np.array([rel_end], dtype=np.int64),
                "frame_start": np.array([f_local], dtype=np.int64),
                "frame_end": np.array([f_local + step_frames], dtype=np.int64),
                **states,
            }

            t0 = time.perf_counter()
            outputs = self.session.run(self.output_names, feed)
            chunk_latencies.append((time.perf_counter() - t0) * 1000.0)
            if chunk_idx == 0:
                ttfa_ms = (time.perf_counter() - t_start) * 1000.0

            # Slice stateful caches for next step
            if "kv1_cache_out" in out_idx:
                kv1 = outputs[out_idx["kv1_cache_out"]]
                w_keep = min(64, kv1.shape[-2])
                states["kv1_cache_in"] = np.ascontiguousarray(kv1[..., -w_keep:, :])
            if "kv2_cache_out" in out_idx:
                kv2 = outputs[out_idx["kv2_cache_out"]]
                w_keep = min(64, kv2.shape[-2])
                states["kv2_cache_in"] = np.ascontiguousarray(kv2[..., -w_keep:, :])
            if "conv_cache_out" in out_idx:
                conv = outputs[out_idx["conv_cache_out"]]
                states["conv_cache_in"] = np.ascontiguousarray(conv[:, :, -4:, :])
            if "f0_hz" in out_idx:
                f0 = np.asarray(outputs[out_idx["f0_hz"]], dtype=np.float32).reshape(-1)
                if f0.size >= 4:
                    states["f0_prev2_in"] = f0[-4:].reshape(1, 4)
            if "c_subframes" in out_idx:
                csf = np.asarray(outputs[out_idx["c_subframes"]], dtype=np.float32).reshape(-1)
                if csf.size > 0:
                    states["c0_in"] = np.array([csf[-1]], dtype=np.float32)

            chunk = np.asarray(outputs[audio_idx], dtype=np.float32).reshape(-1)
            chunk = np.clip(chunk, -1.0, 1.0)
            total_samples += int(chunk.size)
            chunk_idx += 1
            yield chunk

            if "dur_frames" in out_idx:
                durs = np.asarray(outputs[out_idx["dur_frames"]], dtype=np.int64).reshape(-1)
                win_frames = int(np.sum(durs))
                f_local += step_frames
                if f_local >= win_frames or is_last_window and f_local >= max(win_frames, 1):
                    tok_a = tok_b
                    f_local = 0
            else:
                tok_a = tok_b
                f_local = 0

        total_ms = float(sum(chunk_latencies))
        audio_sec = total_samples / float(self.sample_rate)
        rtf = (total_ms / 1000.0) / max(audio_sec, 1e-9)
        self.last_stats = StreamStats(
            ttfa_ms=ttfa_ms,
            total_ms=total_ms,
            audio_sec=audio_sec,
            rtf=rtf,
            rtfx=1.0 / max(rtf, 1e-9) if audio_sec > 0 else 0.0,
            n_chunks=len(chunk_latencies),
            chunk_latencies_ms=chunk_latencies,
        )

    def synthesize_ids(
        self,
        phoneme_ids: np.ndarray | list[int],
        *,
        voice_vec: np.ndarray | None = None,
        speed: float = 1.0,
        **kwargs: Any,
    ) -> tuple[np.ndarray, StreamStats]:
        """Run full streaming synthesis and return concatenated float32 audio + stats."""
        chunks = list(
            self.stream_ids(phoneme_ids, voice_vec=voice_vec, speed=speed, **kwargs)
        )
        audio = (
            np.concatenate(chunks, axis=0).astype(np.float32)
            if chunks
            else np.zeros(0, dtype=np.float32)
        )
        return audio, self.last_stats
