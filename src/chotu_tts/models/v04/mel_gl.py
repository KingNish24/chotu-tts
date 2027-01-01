"""Mel-spectrogram target and Griffin-Lim inversion for the v04 mel output mode (12 kHz).

Model predicts log-mel [B,T,80] at 80 fps (hop 150). Audio is reconstructed
with Griffin-Lim: mel -> linear magnitude (pseudo-inverse) -> phase iteration
-> istft. No training needed for the inversion.
"""
from __future__ import annotations

import torch

N_FFT = 1024
HOP = 150
N_MELS = 80
SR = 12000


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(sample_rate: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS,
                   fmin: float = 0.0, fmax: float | None = None) -> torch.Tensor:
    if fmax is None:
        fmax = sample_rate / 2.0
    fmax = min(fmax, sample_rate / 2.0)
    mel_min = float(_hz_to_mel(torch.tensor(float(fmin))))
    mel_max = float(_hz_to_mel(torch.tensor(float(fmax))))
    hz_pts = _mel_to_hz(torch.linspace(mel_min, mel_max, n_mels + 2))
    bins = torch.floor((n_fft + 1) * hz_pts / sample_rate).long().clamp(0, n_fft // 2)
    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for m in range(n_mels):
        l, c, r = int(bins[m]), int(bins[m + 1]), int(bins[m + 2])
        if c > l:
            fb[m, l:c] = (torch.arange(l, c).float() - l) / max(c - l, 1)
        if r > c:
            fb[m, c:r] = (r - torch.arange(c, r).float()) / max(r - c, 1)
    enorm = 2.0 / (hz_pts[2:n_mels + 2] - hz_pts[:n_mels])
    return fb * enorm.unsqueeze(1)


def logmel(wav: torch.Tensor, n_fft: int = N_FFT, hop: int = HOP, n_mels: int = N_MELS,
           sr: int = SR) -> torch.Tensor:
    """[B,S] 12 kHz wav -> [B,T,n_mels] log-mel (center=True, T = S//hop + 1)."""
    win = torch.hann_window(n_fft, device=wav.device, dtype=wav.dtype)
    spec = torch.stft(wav, n_fft, hop_length=hop, window=win, return_complex=True)
    power = spec.real.pow(2) + spec.imag.pow(2)
    fb = mel_filterbank(sr, n_fft, n_mels).to(device=wav.device, dtype=wav.dtype)
    mel = torch.matmul(fb, power)
    return torch.log(mel.clamp(min=1e-5)).transpose(1, 2)


def griffin_lim_from_logmel(logmel: torch.Tensor, n_fft: int = N_FFT, hop: int = HOP,
                            n_mels: int = N_MELS, sr: int = SR, n_iters: int = 60) -> torch.Tensor:
    """[B,T,n_mels] log-mel -> [B,S] waveform via mel-domain Griffin-Lim.

    Alternates: istft with current phase -> stft -> correct magnitude by the
    mel-domain ratio (target_mel / current_mel) -> keep new phase. This avoids
    the ill-conditioned mel pseudo-inverse (which blows up).
    """
    bsz, t_frames, _ = logmel.shape
    target_mel = logmel.clamp(min=-12.0, max=8.0)
    fb = mel_filterbank(sr, n_fft, n_mels).to(device=logmel.device, dtype=logmel.dtype)
    win = torch.hann_window(n_fft, device=logmel.device, dtype=logmel.dtype)
    length = (t_frames - 1) * hop + n_fft
    # Start with a flat magnitude derived from the mel energy (safe scale).
    mel_energy = torch.exp(target_mel).mean(dim=-1, keepdim=True)  # [B,T,1]
    mag = mel_energy.sqrt().transpose(1, 2).expand(-1, n_fft // 2 + 1, -1).clone()
    angles = torch.zeros_like(mag)
    for _ in range(n_iters):
        spec = torch.complex(mag * torch.cos(angles), mag * torch.sin(angles))
        wav = torch.istft(spec, n_fft, hop_length=hop, window=win, length=length)
        spec2 = torch.stft(wav, n_fft, hop_length=hop, window=win, return_complex=True)
        power2 = spec2.real.pow(2) + spec2.imag.pow(2)  # [B,F,T]
        mel2 = torch.matmul(fb, power2).clamp(min=1e-8)
        # Ratio correction in mel domain: push magnitude toward target mel.
        ratio = (torch.exp(target_mel).transpose(1, 2) / mel2).clamp(max=10.0)
        # Apply ratio to magnitude via mel expansion: scale each freq by mel-ratio
        # projected back with normalized mel weights.
        weight = fb / fb.sum(dim=-1, keepdim=True).clamp(min=1e-8)  # [M,F] rows sum 1
        scale = torch.matmul(ratio.transpose(1, 2), weight)  # [B,T,F] -> use transpose below
        scale = torch.matmul(ratio, fb)  # [B,F,T]  (ratio [B,T,M] @ fb [M,F])
        mag = mag * scale.clamp(0.1, 10.0).sqrt()
        angles = torch.angle(spec2)
    spec = torch.complex(mag * torch.cos(angles), mag * torch.sin(angles))
    wav = torch.istft(spec, n_fft, hop_length=hop, window=win, length=length)
    return wav
