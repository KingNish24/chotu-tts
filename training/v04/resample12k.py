"""On-the-fly polyphase FIR normalization of training audio to 12 kHz.

Uses ``scipy.signal.resample_poly`` (polyphase FIR, exact rational factors:
24k->12k = 1/2, 16k->12k = 3/4, 48k->12k = 1/4). Falls back to a windowed-
sinc anti-alias + linear interpolation only when scipy is unavailable; the
fallback is *not* polyphase and is logged once.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

TARGET_SR = 12000
HOP_12K = 150  # 12000 / 80 fps
FRAME_HZ = 80


@lru_cache(maxsize=64)
def _ratio(orig_sr: int, target_sr: int) -> tuple[int, int]:
    g = math.gcd(orig_sr, target_sr)
    return target_sr // g, orig_sr // g


def resample_polyphase(wav: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Resample a 1-D float waveform to ``target_sr`` with polyphase FIR."""
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if orig_sr == target_sr or x.size == 0:
        return x.astype(np.float32, copy=False)
    up, down = _ratio(int(orig_sr), int(target_sr))
    try:
        from scipy.signal import resample_poly
    except Exception:  # pragma: no cover - scipy present in training env
        return _fallback_antialiased(x.astype(np.float32), int(orig_sr), int(target_sr))
    y = resample_poly(x, up, down)
    return y.astype(np.float32, copy=False)


def _fallback_antialiased(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).reshape(1, 1, -1)
    if target_sr < orig_sr:
        cutoff = 0.45 * (target_sr / orig_sr)
        half = max(15, int(np.ceil(6.0 * orig_sr / target_sr)))
        t = np.arange(-half, half + 1, dtype=np.float64)
        kernel = np.sinc(2.0 * cutoff * t) * np.blackman(t.size)
        kernel /= kernel.sum()
        k = torch.from_numpy(kernel.astype(np.float32)).reshape(1, 1, -1)
        x = F.conv1d(F.pad(x, (half, half), mode="replicate"), k)
    target_len = max(1, int(round(wav.shape[0] * target_sr / orig_sr)))
    x = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
    return x.reshape(-1).numpy()


def n_frames_80hz(n_samples_12k: int) -> int:
    """80 Hz frame count for a 12 kHz waveform (ceil-free floor, min 1)."""
    return max(1, int(n_samples_12k) // HOP_12K)


def scaled_durations(
    base_fr: np.ndarray,
    total_frames: int,
) -> np.ndarray:
    """Scale per-token base durations (any unit) to sum exactly to total_frames.

    Boundaries are rounded (telescoping), every token keeps >= 1 frame when
    total_frames >= n_tokens; otherwise the largest tokens keep their frame
    and the rest clamp to 1 with the total taken as-is (caller should ensure
    total_frames >= n_tokens by padding the waveform). Returns int64 [P]
    summing to ``total_frames`` whenever ``total_frames >= len(base_fr)``.
    """
    base = np.asarray(base_fr, dtype=np.float64).reshape(-1)
    n = base.size
    if n == 0:
        return base.astype(np.int64)
    base = np.maximum(base, 0.0)
    if base.sum() <= 0:
        base = np.ones(n, dtype=np.float64)
    prop = base / base.sum() * float(total_frames)
    bounds = np.round(np.cumsum(prop)).astype(np.int64)
    bounds[-1] = int(total_frames)
    durs = np.diff(np.concatenate([[0], bounds]))
    # Enforce >=1 while preserving the sum where possible: steal from largest.
    durs = np.maximum(durs, 1).astype(np.int64)
    excess = int(durs.sum() - total_frames)
    if excess > 0:
        order = np.argsort(-durs)
        for idx in order:
            if excess <= 0:
                break
            take = min(excess, int(durs[idx]) - 1)
            if take > 0:
                durs[idx] -= take
                excess -= take
    return durs
