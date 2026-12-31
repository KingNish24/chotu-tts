"""Waveform losses for the v04 direct-waveform head (no GAN).

Total = w_l1 * L1(wav) + w_mel * MelL1(log-mel) + w_stft * MultiScaleSTFT.
Mel filterbank and STFT windows are parameterized by sample rate so the
same code serves the 12 kHz prototype; defaults target 12 kHz / hop 150
frames but losses operate on full waveforms, so any length works.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> torch.Tensor:
    if fmax is None:
        fmax = sample_rate / 2.0
    fmax = min(fmax, sample_rate / 2.0)
    mel_min, mel_max = _hz_to_mel(torch.tensor(float(fmin))), _hz_to_mel(torch.tensor(float(fmax)))
    mel_pts = torch.linspace(float(mel_min), float(mel_max), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bins = torch.floor((n_fft + 1) * hz_pts / sample_rate).long().clamp(0, n_fft // 2)
    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for m in range(n_mels):
        left, center, right = int(bins[m]), int(bins[m + 1]), int(bins[m + 2])
        if center > left:
            fb[m, left:center] = (torch.arange(left, center).float() - left) / max(center - left, 1)
        if right > center:
            fb[m, center:right] = (right - torch.arange(center, right).float()) / max(right - center, 1)
    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels])
    fb *= enorm.unsqueeze(1)
    return fb


class MelSpectrogramLoss(nn.Module):
    def __init__(self, sample_rate: int = 12000, n_fft: int = 512, hop: int = 128, n_mels: int = 64):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("fb", mel_filterbank(sample_rate, n_fft, n_mels))
        self.register_buffer("window", torch.hann_window(n_fft))

    def _mel(self, wav: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(wav, self.n_fft, hop_length=self.hop, window=self.window, return_complex=True)
        power = spec.real.pow(2) + spec.imag.pow(2)
        mel = torch.matmul(self.fb.to(wav.dtype), power)
        return torch.log(mel.clamp(min=1e-5))

    def forward(self, fake: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        n = min(fake.shape[-1], real.shape[-1])
        if n < self.n_fft:
            return fake.new_zeros(())
        return F.l1_loss(self._mel(fake[..., :n]), self._mel(real[..., :n]))


class MultiScaleSTFTLoss(nn.Module):
    def __init__(self, ffts: tuple[int, ...] = (512, 1024, 2048)):
        super().__init__()
        self.ffts = ffts
        self._wins: dict[int, torch.Tensor] = {}
        for n in ffts:
            self.register_buffer(f"win_{n}", torch.hann_window(n))

    def _mag(self, wav: torch.Tensor, n_fft: int) -> torch.Tensor:
        win = getattr(self, f"win_{n_fft}").to(dtype=wav.dtype)
        spec = torch.stft(wav, n_fft, hop_length=n_fft // 4, window=win, return_complex=True)
        return spec.abs()

    def forward(self, fake: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        n = min(fake.shape[-1], real.shape[-1])
        total = fake.new_zeros(())
        used = 0
        for n_fft in self.ffts:
            if n < n_fft:
                continue
            f, r = self._mag(fake[..., :n], n_fft), self._mag(real[..., :n], n_fft)
            total = total + F.l1_loss(f, r) + F.l1_loss(torch.log(f.clamp(min=1e-7)), torch.log(r.clamp(min=1e-7)))
            used += 1
        return total / max(used, 1)


class WaveformLoss(nn.Module):
    """L1 + mel + multi-scale STFT on [B, S] waveforms with optional mask."""

    def __init__(
        self,
        sample_rate: int = 12000,
        w_l1: float = 1.0,
        w_mel: float = 15.0,
        w_stft: float = 1.0,
    ):
        super().__init__()
        self.w_l1, self.w_mel, self.w_stft = float(w_l1), float(w_mel), float(w_stft)
        self.mel = MelSpectrogramLoss(sample_rate=sample_rate)
        self.stft = MultiScaleSTFTLoss()

    def forward(self, fake: torch.Tensor, real: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        n = min(fake.shape[-1], real.shape[-1])
        fake, real = fake[..., :n], real[..., :n]
        if mask is not None:
            denom = mask.sum().clamp(min=1.0)
            l1 = ((fake - real).abs() * mask).sum() / denom
        else:
            l1 = F.l1_loss(fake, real)
        out: dict[str, torch.Tensor] = {"l1": l1}
        total = self.w_l1 * l1
        if self.w_mel > 0:
            m = self.mel(fake, real)
            out["mel"] = m
            total = total + self.w_mel * m
        if self.w_stft > 0:
            s = self.stft(fake, real)
            out["stft"] = s
            total = total + self.w_stft * s
        out["total"] = total
        return out
