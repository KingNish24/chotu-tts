"""Shared training losses, discriminators, optimizers, and memory utilities for Chotu TTS."""

from __future__ import annotations

import ctypes
import gc
import math
import os
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import resource
except ImportError:  # Windows
    resource = None  # type: ignore[assignment]


def get_rss_mb() -> float:
    """Return peak/current resident set size in MB (cross-platform)."""
    if resource is not None:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    try:
        import psutil  # type: ignore[import-not-found]

        return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def trim_memory() -> None:
    """Trigger GC and release unused glibc/pyarrow heap memory when available."""
    gc.collect()
    try:
        import pyarrow as pa  # type: ignore[import-not-found]

        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _make_mel_filterbank(
    sr: int = 24000,
    n_fft: int = 1024,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> torch.Tensor:
    """Compute Slaney-style triangular mel filterbank [n_mels, n_fft // 2 + 1]."""
    if fmax is None:
        fmax = sr / 2.0

    def hz_to_mel(f: np.ndarray | float) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    m_min, m_max = float(hz_to_mel(fmin)), float(hz_to_mel(fmax))
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    hz_pts = mel_to_hz(m_pts)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for i in range(n_mels):
        left, center, right = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        up = (fft_freqs - left) / max(center - left, 1e-8)
        down = (right - fft_freqs) / max(right - center, 1e-8)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
        norm = 2.0 / max(right - left, 1e-8)
        fb[i] *= norm
    return torch.from_numpy(fb.astype(np.float32))


class OvernightLoss(nn.Module):
    """Multi-resolution STFT + 80-bin Mel + high-band spectral loss used across v0.2–v0.5.

    Returns:
        (sc, mag, mel80, band, log_mag_512_pred, log_mag_512_gt, log_mag_1024_pred, log_mag_1024_gt)
    """

    def __init__(self, sr: int = 24000, n_mels: int = 80) -> None:
        super().__init__()
        self.sr = sr
        self.resolutions = (
            (512, 128, 512),
            (1024, 256, 1024),
            (2048, 512, 2048),
        )
        for n_fft, _, win_len in self.resolutions:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(win_len), persistent=False)
        self.register_buffer("mel_fb", _make_mel_filterbank(sr=sr, n_fft=1024, n_mels=n_mels), persistent=False)

    def _stft_mag(self, wav: torch.Tensor, n_fft: int, hop: int, win_len: int) -> torch.Tensor:
        win = getattr(self, f"win_{n_fft}").to(device=wav.device, dtype=wav.dtype)
        spec = torch.stft(wav, n_fft=n_fft, hop_length=hop, win_length=win_len, window=win, return_complex=True)
        return torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-7)

    def forward(
        self, pred_wav: torch.Tensor, gt_wav: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        n = min(pred_wav.shape[-1], gt_wav.shape[-1])
        pred_wav = pred_wav[..., :n]
        gt_wav = gt_wav[..., :n]

        sc_sum = pred_wav.new_zeros(())
        mag_sum = pred_wav.new_zeros(())
        lm512_p = lm512_t = lm1024_p = lm1024_t = pred_wav.new_zeros((1, 1, 1))
        mel80 = pred_wav.new_zeros(())
        band = pred_wav.new_zeros(())

        for n_fft, hop, win_len in self.resolutions:
            mp = self._stft_mag(pred_wav, n_fft, hop, win_len)
            mt = self._stft_mag(gt_wav, n_fft, hop, win_len)
            sc = torch.linalg.norm(mt - mp, dim=(-2, -1)) / (torch.linalg.norm(mt, dim=(-2, -1)) + 1e-5)
            lmp = torch.log(mp.clamp_min(1e-5))
            lmt = torch.log(mt.clamp_min(1e-5))
            sc_sum = sc_sum + sc.mean()
            mag_sum = mag_sum + F.l1_loss(lmp, lmt)

            if n_fft == 512:
                lm512_p, lm512_t = lmp, lmt
            elif n_fft == 1024:
                lm1024_p, lm1024_t = lmp, lmt
                mel_p = torch.log(torch.matmul(self.mel_fb.to(mp.device), mp).clamp_min(1e-5))
                mel_t = torch.log(torch.matmul(self.mel_fb.to(mt.device), mt).clamp_min(1e-5))
                mel80 = F.l1_loss(mel_p, mel_t)
                # High-frequency clarity band (3 kHz – 12 kHz)
                hi_bin = int(3000.0 / (self.sr / 2.0) * (n_fft // 2))
                band = F.l1_loss(lmp[:, hi_bin:, :], lmt[:, hi_bin:, :])

        n_res = float(len(self.resolutions))
        return sc_sum / n_res, mag_sum / n_res, mel80, band, lm512_p, lm512_t, lm1024_p, lm1024_t


def multi_res_stft_loss(pred_wav: torch.Tensor, gt_wav: torch.Tensor, sr: int = 24000) -> torch.Tensor:
    """Convenience functional wrapper returning combined SC + log-mag + mel80 loss."""
    crit = OvernightLoss(sr=sr).to(pred_wav.device)
    sc, mag, mel80, _, _, _, _, _ = crit(pred_wav, gt_wav)
    return sc + mag + 2.0 * mel80


class _Mel2DDisc(nn.Module):
    """Lightweight 2D spectral discriminator operating on log-magnitude STFT."""

    def __init__(self, channels: int = 32) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            [
                nn.Conv2d(1, channels, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2)),
                nn.Conv2d(channels, channels * 2, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2)),
                nn.Conv2d(channels * 2, channels * 2, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1)),
                nn.Conv2d(channels * 2, channels * 4, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1)),
            ]
        )
        self.head = nn.Conv2d(channels * 4, 1, kernel_size=(3, 3), stride=1, padding=1)

    def forward(self, log_mag: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = log_mag.unsqueeze(1)
        feats: list[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.2)
            feats.append(x)
        out = self.head(x)
        return out, feats


class _Wave1DDisc(nn.Module):
    """Lightweight strided 1D waveform discriminator."""

    def __init__(self, channels: int = 16) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(1, channels, kernel_size=15, stride=2, padding=7),
                nn.Conv1d(channels, channels * 2, kernel_size=21, stride=4, padding=10, groups=4),
                nn.Conv1d(channels * 2, channels * 4, kernel_size=21, stride=4, padding=10, groups=8),
                nn.Conv1d(channels * 4, channels * 4, kernel_size=5, stride=1, padding=2),
            ]
        )
        self.head = nn.Conv1d(channels * 4, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = wav.unsqueeze(1) if wav.ndim == 2 else wav
        feats: list[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.2)
            feats.append(x)
        out = self.head(x)
        return out, feats


class CombinedDiscriminators(nn.Module):
    """Fast multi-resolution 2D log-STFT + 1D waveform discriminator suite for CPU-friendly GAN training."""

    def __init__(self) -> None:
        super().__init__()
        self.disc_512 = _Mel2DDisc(channels=24)
        self.disc_1024 = _Mel2DDisc(channels=24)
        self.disc_wav = _Wave1DDisc(channels=16)

    def forward(
        self, wav: torch.Tensor, lm512: torch.Tensor, lm1024: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        o1, f1 = self.disc_512(lm512)
        o2, f2 = self.disc_1024(lm1024)
        o3, f3 = self.disc_wav(wav)
        return [o1, o2, o3], f1 + f2 + f3


class NorMuon(torch.optim.Optimizer):
    """Newton-Schulz orthogonalized momentum optimizer (NorMuon) for 2D weight matrices."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1.5e-4,
        beta1: float = 0.95,
        beta2: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
    ) -> None:
        defaults = dict(
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _newton_schulz(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
        a, b, c = 3.4445, -4.7750, 2.0315
        x = g.float()
        transposed = x.shape[0] > x.shape[1]
        if transposed:
            x = x.T
        x = x / (x.norm() + 1e-7)
        for _ in range(steps):
            a_mat = x @ x.T
            b_mat = b * a_mat + c * (a_mat @ a_mat)
            x = a * x + b_mat @ x
        return x.T if transposed else x

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1 = group["beta1"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.mul_(beta1).add_(g)
                upd = g.add(buf, alpha=beta1) if nesterov else buf
                if upd.ndim == 2 and min(upd.shape) > 1:
                    upd = self._newton_schulz(upd, steps=ns_steps).to(p.dtype)
                    scale = math.sqrt(max(1.0, upd.shape[0] / float(upd.shape[1])))
                    upd = upd * scale
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd, alpha=-lr)
        return loss


def load_utmos_bf16(
    hub_dir: str | Path | None = None,
    ckpt_path: str | Path | None = None,
) -> nn.Module | None:
    """Load UTMOS22Strong (bf16 if available) with mmap=True, returning None if not installed locally."""
    home = Path.home()
    hub_candidates = [
        Path(hub_dir) if hub_dir else None,
        home / ".cache" / "torch" / "hub" / "tarepan_SpeechMOS_v1.2.0",
    ]
    ckpt_candidates = [
        Path(ckpt_path) if ckpt_path else None,
        home / ".cache" / "torch" / "hub" / "checkpoints" / "utmos22_strong_bf16.pt",
        home / ".cache" / "torch" / "hub" / "checkpoints" / "utmos22_strong_step7459_v1.pt",
    ]
    resolved_hub = next((p for p in hub_candidates if p is not None and p.is_dir()), None)
    resolved_ckpt = next((p for p in ckpt_candidates if p is not None and p.is_file()), None)
    if resolved_hub is None or resolved_ckpt is None:
        return None
    if str(resolved_hub) not in sys.path:
        sys.path.insert(0, str(resolved_hub))
    try:
        from speechmos.utmos22.strong.model import UTMOS22Strong  # type: ignore[import-not-found]

        utmos = UTMOS22Strong()
        sd = torch.load(resolved_ckpt, map_location="cpu", mmap=True, weights_only=False)
        utmos.load_state_dict(sd, assign=True)
        del sd
        gc.collect()
        utmos.eval().requires_grad_(False)
        return utmos
    except Exception:
        return None


def _resample_24k_to_16k(wav_24k: torch.Tensor) -> torch.Tensor:
    """Differentiable 24 kHz -> 16 kHz linear resampling (exact 2:3 ratio)."""
    if wav_24k.ndim == 1:
        wav_24k = wav_24k.unsqueeze(0)
    n_out = max(1, int(round(wav_24k.shape[-1] * 16000.0 / 24000.0)))
    return F.interpolate(wav_24k.unsqueeze(1), size=n_out, mode="linear", align_corners=False).squeeze(1)


def forward_utmos_diff(utmos: nn.Module | None, wav_24k: torch.Tensor, sr: int = 16000) -> torch.Tensor:
    """Differentiable UTMOS forward pass on 24 kHz audio (returns dummy 4.0 if utmos is None)."""
    if utmos is None:
        return wav_24k.new_tensor(4.0)
    wav_16k = _resample_24k_to_16k(wav_24k)
    utmos_dtype = next(utmos.parameters()).dtype
    if utmos_dtype == torch.bfloat16:
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            return utmos(wav_16k.to(torch.bfloat16), sr).float().mean()
    return utmos(wav_16k.to(utmos_dtype), sr).float().mean()


@torch.no_grad()
def score_utmos_full_24k(utmos: nn.Module | None, wav_24k: torch.Tensor) -> float:
    """Score full 24 kHz utterance with UTMOS22Strong (returns 0.0 if utmos is None)."""
    if utmos is None:
        return 0.0
    wav_16k = _resample_24k_to_16k(wav_24k)
    utmos_dtype = next(utmos.parameters()).dtype
    if utmos_dtype == torch.bfloat16:
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            return float(utmos(wav_16k.to(torch.bfloat16), 16000).float().mean().item())
    return float(utmos(wav_16k.to(utmos_dtype), 16000).float().mean().item())
