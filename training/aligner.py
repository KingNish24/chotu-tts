"""Character-level CTC aligner for eSpeak phoneme sequences.

The aligner is trained on eSpeak-synthesized audio (exact phoneme labels) and
can later be fine-tuned on real speech with eSpeak transcripts as weak labels.
Its forced-alignment path turns emissions into one duration per IPA char,
which is exactly what the duration head consumes.

Reuses the Conformer block and mel filterbank from the v0.4 code.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chotu_tts.models.v04_ipa.predictor import ConformerBlock
from training.spectral_losses import mel_filterbank

IGNORE = {"BOS", "EOS", "PAD"}


def min_ctc_length(ids: Sequence[int]) -> int:
    """Minimum input frame count required by CTC for ``ids``.

    CTC needs one blank frame between every pair of adjacent identical tokens.
    """
    if len(ids) == 0:
        return 0
    return len(ids) + sum(1 for a, b in zip(ids, ids[1:]) if a == b)


def _resample_antialiased(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1-D float32 audio with windowed-sinc anti-aliasing on downsample."""
    if wav.size == 0 or orig_sr == target_sr:
        return wav.astype(np.float32, copy=False)
    x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).reshape(1, 1, -1)
    if target_sr < orig_sr:
        cutoff = 0.45 * (target_sr / orig_sr)  # normalized to orig_sr (Nyquist = 0.5)
        half = max(15, int(np.ceil(6.0 * orig_sr / target_sr)))
        t = np.arange(-half, half + 1, dtype=np.float64)
        sinc = np.sinc(2.0 * cutoff * t)
        window = np.blackman(t.size)
        kernel = sinc * window
        kernel /= kernel.sum()
        k = torch.from_numpy(kernel.astype(np.float32)).reshape(1, 1, -1)
        x = F.pad(x, (half, half), mode="replicate")
        x = F.conv1d(x, k)
    target_len = max(1, int(round(wav.shape[0] * target_sr / orig_sr)))
    x = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
    return x.reshape(-1).numpy()


def load_wav(path: str | Path, target_sr: int = 16000) -> np.ndarray:
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        wav = _resample_antialiased(wav, sr, target_sr)
    return wav


class LogMel(nn.Module):
    def __init__(self, sample_rate: int = 16000, n_fft: int = 400, hop: int = 160, n_mels: int = 80):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("window", torch.hann_window(n_fft))
        self.register_buffer("fb", mel_filterbank(sample_rate, n_fft, n_mels))

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """[B, N] waveform -> [B, T, n_mels] log-mel."""
        spec = torch.stft(
            wav, self.n_fft, hop_length=self.hop, window=self.window, return_complex=True
        ).abs()
        mel = torch.matmul(self.fb, spec)  # [B, M, T]
        return torch.log(mel.clamp(min=1e-5)).transpose(1, 2)


class ConformerCTCModel(nn.Module):
    """Conv frontend (stride-2/4 subsampling) + Conformer blocks + CTC head."""

    def __init__(
        self,
        vocab_size: int,
        dim: int = 144,
        heads: int = 4,
        layers: int = 4,
        kernel_size: int = 15,
        n_mels: int = 80,
        subsample: int = 4,
    ) -> None:
        super().__init__()
        if subsample not in (2, 4):
            raise ValueError(f"subsample must be 2 or 4, got {subsample}")
        self.subsample = subsample
        stride2 = 2 if subsample == 4 else 1
        self.frontend = nn.Sequential(
            nn.Conv1d(n_mels, dim, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(dim, dim, kernel_size=5, stride=stride2, padding=2),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [ConformerBlock(dim, heads, kernel_size) for _ in range(layers)]
        )
        self.out = nn.Linear(dim, vocab_size)

    def out_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        return torch.div(lengths + (self.subsample - 1), self.subsample, rounding_mode="floor")

    def forward(self, mel: torch.Tensor, lengths: torch.Tensor, return_hidden: bool = False):
        """mel [B, T, M] -> (logits [B, T//subsample, V], out lengths[, hidden])."""
        h = mel.transpose(1, 2)  # [B, M, T]
        h = self.frontend(h).transpose(1, 2)  # [B, T/subsample, dim]
        pad_mask = None
        out_len = self.out_lengths(lengths)
        if not bool((lengths == lengths[0]).all()):
            pad_mask = (
                torch.arange(h.shape[1], device=h.device)[None, :]
                < out_len[:, None]
            ).to(h.dtype)
        for blk in self.blocks:
            h = blk(h, mask=pad_mask)
        logits = self.out(h)
        if return_hidden:
            return logits, out_len, h
        return logits, out_len


# -- CTC forced alignment (Viterbi) ---------------------------------------
def ctc_forced_align(
    log_probs: torch.Tensor, targets: torch.Tensor, blank: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align ``targets`` to ``log_probs`` [T, V].

    Returns ``(durations [S] in frames, path [T] of target indices or -1)``.
    """
    t_len, _ = log_probs.shape
    s_len = targets.numel()
    if s_len == 0:
        return torch.zeros(0, dtype=torch.long), torch.full((t_len,), -1, dtype=torch.long)
    ext = torch.full((2 * s_len + 1,), blank, dtype=torch.long)
    ext[1::2] = targets

    neg = torch.finfo(log_probs.dtype).min
    dp = torch.full((t_len, ext.numel()), neg)
    back = torch.zeros((t_len, ext.numel()), dtype=torch.long)
    dp[0, 0] = log_probs[0, ext[0]]
    if ext.numel() > 1:
        dp[0, 1] = log_probs[0, ext[1]]

    for t in range(1, t_len):
        prev = dp[t - 1]
        stay = prev
        step1 = torch.cat([torch.full((1,), neg), prev[:-1]])
        step2 = torch.cat([torch.full((2,), neg), prev[:-2]])
        allow_skip = torch.zeros_like(ext, dtype=torch.bool)
        allow_skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
        step2 = torch.where(allow_skip, step2, torch.full_like(step2, neg))
        stacked = torch.stack([stay, step1, step2], dim=0)
        best, arg = stacked.max(dim=0)
        dp[t] = best + log_probs[t, ext]
        back[t] = arg

    final = int(torch.argmax(dp[-1, -2:]).item()) + ext.numel() - 2
    durations = torch.zeros(s_len, dtype=torch.long)
    path = torch.full((t_len,), -1, dtype=torch.long)
    s = final
    for t in range(t_len - 1, -1, -1):
        if s % 2 == 1:
            path[t] = s // 2
        if t > 0:
            s -= int(back[t, s].item())

    for t in range(t_len):
        if path[t] >= 0:
            durations[path[t]] += 1
    return durations, path


def ctc_posteriors(log_probs: torch.Tensor, targets: torch.Tensor, blank: int = 0) -> torch.Tensor:
    """Per-state CTC log-posteriors [T, 2S+1] via forward-backward."""
    t_len, _ = log_probs.shape
    s_len = targets.numel()
    ext = torch.full((2 * s_len + 1,), blank, dtype=torch.long)
    ext[1::2] = targets
    n = ext.numel()
    neg = torch.finfo(log_probs.dtype).min

    allow_skip = torch.zeros(n, dtype=torch.bool)
    allow_skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])

    alpha = torch.full((t_len, n), neg)
    alpha[0, 0] = log_probs[0, ext[0]]
    if n > 1:
        alpha[0, 1] = log_probs[0, ext[1]]
    for t in range(1, t_len):
        prev = alpha[t - 1]
        cands = torch.stack(
            [
                prev,
                torch.cat([torch.full((1,), neg), prev[:-1]]),
                torch.where(
                    allow_skip,
                    torch.cat([torch.full((2,), neg), prev[:-2]]),
                    torch.full_like(prev, neg),
                ),
            ]
        )
        alpha[t] = torch.logsumexp(cands, dim=0) + log_probs[t, ext]

    beta = torch.full((t_len, n), neg)
    beta[-1, -1] = 0.0
    if n > 1:
        beta[-1, -2] = 0.0
    for t in range(t_len - 2, -1, -1):
        nxt = beta[t + 1] + log_probs[t + 1, ext]
        cands = torch.stack(
            [
                nxt,
                torch.cat([nxt[1:], torch.full((1,), neg)]),
                torch.cat(
                    [
                        torch.where(allow_skip[:-2], nxt[2:], torch.full_like(nxt[2:], neg)),
                        torch.full((2,), neg),
                    ]
                ),
            ]
        )
        beta[t] = torch.logsumexp(cands, dim=0)

    log_likelihood = torch.logsumexp(alpha[-1, -2:], dim=0)
    return alpha + beta - log_likelihood


def align_with_confidence(
    log_probs: torch.Tensor, targets: torch.Tensor, blank: int = 0
) -> dict:
    """Viterbi durations plus confidence scores from CTC marginals."""
    durations, path = ctc_forced_align(log_probs, targets, blank)
    post = ctc_posteriors(log_probs, targets, blank)
    frame_conf = post.max(dim=1).values.exp()
    per_target = []
    for i in range(targets.numel()):
        frames = (path == i).nonzero().flatten()
        if frames.numel():
            per_target.append(float(post[frames, 2 * i + 1].exp().mean()))
        else:
            per_target.append(0.0)
    return {
        "durations": durations,
        "path": path,
        "confidence": float(frame_conf.mean()),
        "per_target_confidence": per_target,
    }


def load_corpus_labels(paths: list[str | Path]) -> list[dict]:
    rows = []
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows
