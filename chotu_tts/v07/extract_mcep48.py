"""Offline 24 kHz 48-MCEP extractor for Chotu TTS v0.7.

Reads packed `v04_data` (`audio.ogg.bin`, `audio_offsets.npy`, `audio_lens.npy`,
`frame_offsets.npy`, `split.npy`) and extracts exact 48-dim log-mel-cepstral
coefficients matching `chotu_tts.core.dsp.extract_features` STFT/window/warp
geometry and exact per-clip frame counts `frame_offsets[i+1] - frame_offsets[i]`.

Outputs to `--out-dir`:
  - `mcep48.npy` (`float16`, shape `[total_frames, 48]`, ~139 MB, zero-RAM mmap friendly)
  - `mcep48_stats.json` (`mean[48]`, `std[48]` computed on `train` split only)
"""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import soundfile as sf

from chotu_tts.core.dsp import (
    FS,
    HOP,
    N_BINS_1024,
    N_FFT_1024,
    OVERLAP_1024,
    _estimate_f0_autocorr,
    make_cola_sqrt_window,
    make_mel_basis,
)

N_MCEP_V07 = 48

_W_COLA_SQRT_1024 = make_cola_sqrt_window(N_FFT_1024, HOP)
_WIN_RMS_SQRT_1024 = float(np.sqrt(np.mean(_W_COLA_SQRT_1024**2)))
_PHI_SYN_1024_48, _W_ANA_1024_48 = make_mel_basis(N_BINS_1024, N_MCEP_V07, FS)


def extract_mcep48_clip(
    pcm_f32: np.ndarray,
    t_len: int | None = None,
    log_f0: np.ndarray | None = None,
    voicing: np.ndarray | None = None,
) -> np.ndarray:
    """Extract 40 Hz 48-MCEP features `[t_len, 48]` from 24 kHz mono PCM.

    Matches `chotu_tts.core.dsp.extract_features` STFT framing, Tukey-sqrt window,
    F0-adaptive power smoothing, and Mel-warped cosine analysis basis (`n_mcep=48`).
    """
    x = np.asarray(pcm_f32, dtype=np.float32).ravel()
    if t_len is None:
        t_len = max(1, (len(x) + HOP - 1) // HOP)
    t_len = int(t_len)
    if t_len <= 0:
        return np.zeros((0, N_MCEP_V07), dtype=np.float32)

    pad_left = OVERLAP_1024 // 2
    target_len = t_len * HOP + OVERLAP_1024
    x_pad = np.zeros(target_len, dtype=np.float32)
    n_copy = min(len(x), target_len - pad_left)
    if n_copy > 0:
        x_pad[pad_left : pad_left + n_copy] = x[:n_copy]

    stride = x_pad.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        x_pad, shape=(t_len, N_FFT_1024), strides=(HOP * stride, stride)
    )
    win_frames = frames * _W_COLA_SQRT_1024[None, :]

    if log_f0 is not None and voicing is not None and len(log_f0) >= t_len and len(voicing) >= t_len:
        v_arr = np.asarray(voicing[:t_len], dtype=np.float32)
        f0_arr = np.exp(np.clip(np.asarray(log_f0[:t_len], dtype=np.float32), 3.5, 6.5))
        f0_arr = np.where(v_arr > 0.5, f0_arr, 0.0).astype(np.float32)
    else:
        f0_arr, v_arr = _estimate_f0_autocorr(win_frames, fs=FS)

    spec = np.fft.rfft(win_frames, n=N_FFT_1024, axis=1)
    power = (spec.real**2 + spec.imag**2) / (N_FFT_1024 * (_WIN_RMS_SQRT_1024**2) + 1e-12)

    df = FS / N_FFT_1024
    log_env = np.empty((t_len, N_BINS_1024), dtype=np.float32)
    kernel_5 = np.ones(5, dtype=np.float32) / 5.0
    kernel_cache: dict[int, np.ndarray] = {5: kernel_5}

    for t in range(t_len):
        pt = power[t]
        if v_arr[t] > 0.5 and f0_arr[t] > 45.0:
            w_bins = max(3, int(round(float(f0_arr[t]) / df)))
            if w_bins % 2 == 0:
                w_bins += 1
            kernel = kernel_cache.get(w_bins)
            if kernel is None:
                kernel = np.ones(w_bins, dtype=np.float32) / float(w_bins)
                kernel_cache[w_bins] = kernel
            p_smooth = np.convolve(np.pad(pt, w_bins // 2, mode="edge"), kernel, mode="valid")
        else:
            p_smooth = np.convolve(np.pad(pt, 2, mode="edge"), kernel_5, mode="valid")
        log_env[t] = 0.5 * np.log(np.maximum(p_smooth, 1e-10))

    mcep48 = (log_env @ _W_ANA_1024_48).astype(np.float32)
    return mcep48


def _read_ogg_clip(ogg_f: Any, a_off: int, a_len: int) -> np.ndarray:
    ogg_f.seek(a_off)
    raw = ogg_f.read(a_len)
    wav, _sr = sf.read(io.BytesIO(raw), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return np.asarray(wav, dtype=np.float32).ravel()


def extract_mcep48_dataset(
    data_dir: str | Path,
    out_dir: str | Path,
    log_every: int = 500,
) -> dict[str, Any]:
    """Extract 48-MCEP for all clips in `data_dir` and write `mcep48.npy` + `mcep48_stats.json`."""
    t0 = time.perf_counter()
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    audio_offsets = np.load(data_path / "audio_offsets.npy")
    audio_lens = np.load(data_path / "audio_lens.npy")
    frame_offsets = np.load(data_path / "frame_offsets.npy")
    split = np.load(data_path / "split.npy")

    log_f0_path = data_path / "log_f0.npy"
    voicing_path = data_path / "voicing.npy"
    log_f0_mm = np.load(log_f0_path, mmap_mode="r") if log_f0_path.is_file() else None
    voicing_mm = np.load(voicing_path, mmap_mode="r") if voicing_path.is_file() else None

    n_clips = int(len(audio_offsets))
    total_frames = int(frame_offsets[-1])
    if len(frame_offsets) != n_clips + 1:
        raise ValueError(
            f"frame_offsets length ({len(frame_offsets)}) != n_clips + 1 ({n_clips + 1})"
        )

    mcep48_path = out_path / "mcep48.npy"
    mcep48_mm = np.lib.format.open_memmap(
        mcep48_path, mode="w+", dtype=np.float16, shape=(total_frames, N_MCEP_V07)
    )

    train_sum = np.zeros(N_MCEP_V07, dtype=np.float64)
    train_sq_sum = np.zeros(N_MCEP_V07, dtype=np.float64)
    train_frames = 0

    print(
        f"[mcep48] Extracting {n_clips} clips ({total_frames:,} frames) from {data_path} -> {out_path} "
        f"(cached_f0={'YES' if log_f0_mm is not None and voicing_mm is not None else 'NO'})",
        flush=True,
    )

    with open(data_path / "audio.ogg.bin", "rb") as ogg_f:
        for ci in range(n_clips):
            f0 = int(frame_offsets[ci])
            f1 = int(frame_offsets[ci + 1])
            t_len = f1 - f0
            pcm = _read_ogg_clip(ogg_f, int(audio_offsets[ci]), int(audio_lens[ci]))

            lf0_clip = log_f0_mm[f0:f1] if log_f0_mm is not None else None
            voi_clip = voicing_mm[f0:f1] if voicing_mm is not None else None
            mcep48 = extract_mcep48_clip(pcm, t_len=t_len, log_f0=lf0_clip, voicing=voi_clip)

            mcep48_f16 = np.clip(mcep48, -65000.0, 65000.0).astype(np.float16)
            mcep48_mm[f0:f1] = mcep48_f16

            if int(split[ci]) == 0 and t_len > 0:
                m64 = mcep48.astype(np.float64)
                train_sum += m64.sum(axis=0)
                train_sq_sum += (m64 * m64).sum(axis=0)
                train_frames += t_len

            if log_every > 0 and ((ci + 1) % log_every == 0 or (ci + 1) == n_clips):
                dt = time.perf_counter() - t0
                rate = (ci + 1) / max(dt, 1e-6)
                eta_s = (n_clips - (ci + 1)) / max(rate, 1e-6)
                print(
                    f"[mcep48] {ci + 1:5d}/{n_clips} clips ({100.0 * (ci + 1) / max(n_clips, 1):5.1f}%) | "
                    f"{rate:.1f} clip/s | elapsed={dt:.1f}s | eta={eta_s:.1f}s",
                    flush=True,
                )

    mcep48_mm.flush()
    del mcep48_mm

    if train_frames <= 0:
        raise RuntimeError("No train-split frames found (split == 0); cannot compute stats.")

    mean = train_sum / float(train_frames)
    var = np.maximum(train_sq_sum / float(train_frames) - mean * mean, 1e-8)
    std = np.sqrt(var)

    # Stream-verify final memmap for exact shape and zero NaN/Inf values
    verify_mm = np.load(mcep48_path, mmap_mode="r")
    if verify_mm.shape != (total_frames, N_MCEP_V07) or verify_mm.dtype != np.float16:
        raise RuntimeError(
            f"Unexpected mcep48.npy shape/dtype: {verify_mm.shape} {verify_mm.dtype}"
        )
    chunk_sz = 65536
    for pos in range(0, total_frames, chunk_sz):
        blk = verify_mm[pos : pos + chunk_sz]
        if not bool(np.all(np.isfinite(blk))):
            raise RuntimeError(f"Non-finite values detected in mcep48.npy near frame {pos}")
    del verify_mm

    stats: dict[str, Any] = {
        "n_mcep": N_MCEP_V07,
        "n_clips": n_clips,
        "total_frames": total_frames,
        "train_frames": int(train_frames),
        "dtype": "float16",
        "size_bytes": int(mcep48_path.stat().st_size),
        "mean": [round(float(v), 6) for v in mean],
        "std": [round(float(v), 6) for v in std],
    }
    stats_path = out_path / "mcep48_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(
        f"[mcep48] DONE in {elapsed:.1f}s | shape=({total_frames}, {N_MCEP_V07}) float16 "
        f"({stats['size_bytes'] / (1024 * 1024):.1f} MB) | NaN/Inf=0 | stats -> {stats_path}",
        flush=True,
    )
    return stats


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Extract 24 kHz 48-MCEP float16 memmap + train-split stats for Chotu TTS v0.7."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/root/tiny_dsp_tts/data/v04_data"),
        help="Input v04_data directory",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/root/tiny_dsp_tts/data/v07_mcep48"),
        help="Output directory for mcep48.npy and mcep48_stats.json",
    )
    parser.add_argument("--log-every", type=int, default=500, help="Progress log interval in clips")
    args = parser.parse_args(argv)
    extract_mcep48_dataset(args.data_dir, args.out_dir, log_every=args.log_every)


if __name__ == "__main__":
    main()


__all__ = [
    "N_MCEP_V07",
    "extract_mcep48_clip",
    "extract_mcep48_dataset",
    "main",
]
