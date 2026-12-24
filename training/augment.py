"""Label-preserving augmentation for the frame-level phoneme aligner.

All time-domain edits update the token spans, so frame and boundary labels are
rebuilt from the final spans instead of drifting.
"""

from __future__ import annotations

import math
import unicodedata

import numpy as np
import torch
import torchaudio

FRAME_RATE = 80


def is_silence(ch: str) -> bool:
    return ch.isspace() or unicodedata.category(ch).startswith("P")


def segments_to_spans(
    segs: list[dict], tok_to_id: dict[str, int], t_len: int, frame_rate: int = FRAME_RATE
) -> tuple[list[tuple[int, int, int]], set[str]]:
    """eSpeak segments -> merged (class, start_frame, end_frame) spans."""
    pieces: list[tuple[int, int, int]] = []
    unknown: set[str] = set()
    for seg in segs:
        chars = seg["phoneme"]
        if not chars:
            continue
        f0 = int(round(seg["start_ms"] * frame_rate / 1000))
        f1 = int(round(seg["end_ms"] * frame_rate / 1000))
        if f1 <= f0:
            continue
        n = len(chars)
        for k, ch in enumerate(chars):
            a = f0 + (f1 - f0) * k // n
            b = f0 + (f1 - f0) * (k + 1) // n
            cls = 0 if is_silence(ch) else tok_to_id.get(ch, 0)
            if cls == 0 and not is_silence(ch):
                unknown.add(ch)
            pieces.append((cls, a, b))

    merged: list[tuple[int, int, int]] = []
    for c, a, b in pieces:
        a, b = max(0, min(a, t_len)), max(0, min(b, t_len))
        if b <= a:
            continue
        if merged and c == 0 and merged[-1][0] == 0 and a <= merged[-1][2] + 1:
            merged[-1] = (0, merged[-1][1], max(b, merged[-1][2]))
        else:
            merged.append((c, a, b))

    full: list[tuple[int, int, int]] = []
    pos = 0
    for c, a, b in merged:
        if a > pos:
            full.append((0, pos, a))
        a = max(a, pos)
        if b > a:
            full.append((c, a, b))
        pos = max(pos, b)
    if pos < t_len:
        full.append((0, pos, t_len))
    return full, unknown


def labels_from_spans(spans: list[tuple[int, int, int]], t_len: int):
    labels = np.zeros(t_len, dtype=np.int16)
    bnd = np.zeros(t_len, dtype=np.uint8)
    merged: list[tuple[int, int, int]] = []
    for c, a, b in spans:
        a, b = max(0, min(a, t_len)), max(0, min(b, t_len))
        if b <= a:
            continue
        if merged and c == 0 and merged[-1][0] == 0 and a <= merged[-1][2] + 1:
            merged[-1] = (0, merged[-1][1], max(b, merged[-1][2]))
        else:
            merged.append((c, a, b))
    if not merged:
        merged = [(0, 0, t_len)]
    for c, a, b in merged:
        labels[a:b] = c
        bnd[max(0, a - 1) : min(t_len, a + 2)] = 1
    token_ids = np.array([c for c, _, _ in merged], dtype=np.int16)
    starts = np.array([a for _, a, _ in merged], dtype=np.int32)
    ends = np.array([b for _, _, b in merged], dtype=np.int32)
    optional = (token_ids == 0).astype(np.uint8)
    return labels, bnd, token_ids, starts, ends, optional


def _fade(x: torch.Tensor, n: int = 40) -> torch.Tensor:
    if x.numel() < 2 * n:
        return x
    w = torch.linspace(0.0, 1.0, n)
    y = x.clone()
    y[:n] *= w
    y[-n:] *= w.flip(0)
    return y


@torch.no_grad()
def stretch_segment(x: torch.Tensor, factor: float, n_fft: int = 512, hop: int = 128) -> torch.Tensor:
    """Pitch-preserving time stretch of a 1-D segment."""
    if abs(factor - 1.0) < 1e-3 or x.numel() < n_fft:
        return x
    target_len = max(1, int(round(x.numel() * factor)))
    pad = max(0, n_fft - x.numel())
    xp = torch.nn.functional.pad(x, (pad // 2, pad - pad // 2))
    win = torch.hann_window(n_fft)
    spec = torch.stft(xp, n_fft, hop, window=win, return_complex=True)
    phase_advance = torch.linspace(0, math.pi * hop, spec.shape[0])[..., None]
    stretched = torchaudio.functional.phase_vocoder(
        spec, rate=1.0 / factor, phase_advance=phase_advance
    )
    out = torch.istft(stretched, n_fft, hop, window=win)
    if out.numel() < target_len:
        out = torch.nn.functional.pad(out, (0, target_len - out.numel()))
    return out[:target_len]


def _splice(wav: torch.Tensor, s: int, e: int, new_seg: torch.Tensor) -> torch.Tensor:
    return torch.cat([wav[:s], _fade(new_seg), wav[e:]])


def augment_clip(
    wav: torch.Tensor,
    spans: list[tuple[int, int, int]],
    sr: int,
    rng: np.random.Generator,
    speed_range: tuple[float, float] = (0.9, 1.1),
    stretch_range: tuple[float, float] = (0.8, 1.5),
    max_stretch: int = 2,
    pause_range: tuple[float, float] = (0.5, 2.0),
    snr_range: tuple[float, float] = (10.0, 40.0),
    gain_db: float = 4.0,
) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
    """Randomly stretch phones/pauses, perturb speed, add noise and gain."""
    spf = sr // FRAME_RATE
    spans = [(c, a * spf, b * spf) for c, a, b in spans]
    wav = wav.clone()

    speed = float(rng.uniform(*speed_range))
    if abs(speed - 1.0) > 1e-3:
        wav = stretch_segment(wav, speed)
        spans = [(c, int(round(s * speed)), int(round(e * speed))) for c, s, e in spans]

    phone_idx = [i for i, (c, s, e) in enumerate(spans) if c != 0 and e - s > spf]
    rng.shuffle(phone_idx)
    for i in sorted(phone_idx[:max_stretch], reverse=True):
        c, s, e = spans[i]
        factor = float(rng.uniform(*stretch_range))
        new_seg = stretch_segment(wav[s:e], factor)
        delta = new_seg.numel() - (e - s)
        wav = _splice(wav, s, e, new_seg)
        spans[i] = (c, s, s + new_seg.numel())
        for j in range(i + 1, len(spans)):
            cj, sj, ej = spans[j]
            spans[j] = (cj, sj + delta, ej + delta)

    pause_idx = [i for i, (c, s, e) in enumerate(spans) if c == 0 and e - s > spf]
    rng.shuffle(pause_idx)
    for i in sorted(pause_idx[:1], reverse=True):
        c, s, e = spans[i]
        factor = float(rng.uniform(*pause_range))
        new_seg = stretch_segment(wav[s:e], factor)
        delta = new_seg.numel() - (e - s)
        wav = _splice(wav, s, e, new_seg)
        spans[i] = (c, s, s + new_seg.numel())
        for j in range(i + 1, len(spans)):
            cj, sj, ej = spans[j]
            spans[j] = (cj, sj + delta, ej + delta)

    snr = float(rng.uniform(*snr_range))
    rms = torch.sqrt(torch.mean(wav**2) + 1e-12)
    noise = torch.randn_like(wav)
    wav = wav + noise * (rms / (10 ** (snr / 20.0)))

    gain = 10 ** (float(rng.uniform(-gain_db, gain_db)) / 20.0)
    wav = wav * gain

    out_spans = [
        (c, int(round(s / spf)), int(round(e / spf))) for c, s, e in spans
    ]
    return wav, out_spans
