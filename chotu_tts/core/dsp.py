"""Shared DSP & Hybrid Neural-DSP Vocoder primitives for Chotu TTS v0.2-v0.5.

Includes:
  - 40 Hz (hop=600) & 80 Hz (hop=300) DSP constants, COLA windows, Mel/BAP/Hilbert tables
  - Transpose-free radix-16x32 512-pt FFT/iFFT and radix-32 1024-pt FFT/iFFT
  - Feature extraction (`extract_features`) and spectral metrics (`compute_mcd_and_sc`, `compute_dyn_db`)
  - `CausalConvNeXt1dBlock` (with optional FiLM + streaming buffer)
  - `DSPVocoder` (pure DSP 1024-pt vocoder)
  - `DSPNeuralVocoder` (80 Hz n_fft=512 transpose-free radix-16x32 harmonic-plus-noise vocoder)
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chotu_tts.core.xsa import ChannelNorm1d

FS = 24000
HOP = 600
HOP_80HZ = HOP // 2  # 300 samples = 12.5 ms (80 Hz)

# 1024-pt (v0.2) constants
N_FFT_1024 = 1024
N_BINS_1024 = N_FFT_1024 // 2 + 1  # 513
OVERLAP_1024 = N_FFT_1024 - HOP  # 424
RADIX_32 = 32

# 512-pt (v0.3-v0.5) constants
N_FFT_512 = 512
N_BINS_512 = N_FFT_512 // 2 + 1  # 257
WIN_OUT_512 = 512
OLA_TAIL_512 = WIN_OUT_512 - HOP_80HZ  # 212 samples exact COLA overlap

N_MCEP = 36
N_BAP = 5
LATENT_DIM = 32
N_POS_FEAT = 6

BLK_DILATIONS: tuple[int, ...] = (1, 2, 4, 1)
BLK_PADS: tuple[int, ...] = tuple(6 * d for d in BLK_DILATIONS)  # (6, 12, 24, 6)
CONV_BUF_LEN = sum(BLK_PADS)  # 48

BAP_EDGES_HZ: tuple[float, ...] = (0.0, 1000.0, 2500.0, 4500.0, 7500.0, FS / 2.0)


def _hz_to_mel(f_hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + f_hz / 700.0)


def make_cola_sqrt_window(win_len: int = N_FFT_1024, hop: int = HOP) -> np.ndarray:
    """Square-root raised-cosine Tukey window whose square sums to 1.0 at hop."""
    ov = win_len - hop
    w = np.ones(win_len, dtype=np.float64)
    n = np.arange(ov, dtype=np.float64)
    taper = 0.5 * (1.0 - np.cos(np.pi * (n + 0.5) / ov))
    w[:ov] = taper
    w[win_len - ov :] = 1.0 - taper
    return np.sqrt(np.clip(w, 0.0, 1.0)).astype(np.float32)


def make_cola_sqrt_window_512(win_len: int = WIN_OUT_512, hop: int = HOP_80HZ) -> np.ndarray:
    """Square-root raised-cosine Tukey window of length 512 with exact COLA at hop=300."""
    return make_cola_sqrt_window(win_len=win_len, hop=hop)


def make_mel_basis(
    n_bins: int = N_BINS_512, n_mcep: int = N_MCEP, fs: int = FS
) -> tuple[np.ndarray, np.ndarray]:
    """Return (Phi [n_mcep, n_bins], W_ana [n_bins, n_mcep]) for invertible log-mel-cepstrum."""
    freqs = np.linspace(0.0, fs / 2.0, n_bins, dtype=np.float64)
    u = _hz_to_mel(freqs) / _hz_to_mel(np.array(fs / 2.0, dtype=np.float64))
    m = np.arange(n_mcep, dtype=np.float64)[:, None]
    phi = np.cos(np.pi * m * u[None, :])

    du = np.gradient(u)
    w = np.maximum(du, 1e-6)
    w = w / np.sum(w)

    phi_w = phi * w[None, :]
    gram = phi_w @ phi.T + 1e-6 * np.eye(n_mcep, dtype=np.float64)
    w_ana = np.linalg.solve(gram, phi_w).T
    return phi.astype(np.float32), w_ana.astype(np.float32)


def make_bap_matrix(n_bins: int = N_BINS_512, fs: int = FS) -> np.ndarray:
    """Smooth [N_BAP, n_bins] interpolation matrix mapping 5 band aperiodicities to bins."""
    freqs = np.linspace(0.0, fs / 2.0, n_bins, dtype=np.float64)
    centers = np.array(
        [0.5 * (BAP_EDGES_HZ[i] + BAP_EDGES_HZ[i + 1]) for i in range(N_BAP)],
        dtype=np.float64,
    )
    mat = np.zeros((N_BAP, n_bins), dtype=np.float64)
    for k, f in enumerate(freqs):
        if f <= centers[0]:
            mat[0, k] = 1.0
        elif f >= centers[-1]:
            mat[-1, k] = 1.0
        else:
            idx = int(np.searchsorted(centers, f)) - 1
            t = (f - centers[idx]) / (centers[idx + 1] - centers[idx])
            mat[idx, k] = 1.0 - t
            mat[idx + 1, k] = t
    return mat.astype(np.float32)


def make_radix32_tables(radix: int = RADIX_32) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return 32x32 DFT and twiddle matrices for exact 1024-pt Cooley-Tukey FFT/iFFT."""
    n = np.arange(radix, dtype=np.float64)[:, None]
    k = np.arange(radix, dtype=np.float64)[None, :]
    ang32 = 2.0 * np.pi * n * k / radix
    f32_re = np.cos(ang32).astype(np.float32)
    f32_im = (-np.sin(ang32)).astype(np.float32)

    ang_tw = 2.0 * np.pi * n * k / (radix * radix)
    tw_re = np.cos(ang_tw).astype(np.float32)
    tw_im = (-np.sin(ang_tw)).astype(np.float32)
    return f32_re, f32_im, tw_re, tw_im


def make_radix16x32_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cooley-Tukey 512 = 16 * 32 DFT matrices + twiddle factors (~14 KB total)."""
    n1 = np.arange(16, dtype=np.float64)[:, None]
    k1 = np.arange(16, dtype=np.float64)[None, :]
    ang16 = 2.0 * np.pi * n1 * k1 / 16.0
    f16_re = np.cos(ang16).astype(np.float32)
    f16_im = (-np.sin(ang16)).astype(np.float32)

    n2 = np.arange(32, dtype=np.float64)[:, None]
    k2 = np.arange(32, dtype=np.float64)[None, :]
    ang32 = 2.0 * np.pi * n2 * k2 / 32.0
    f32_re = np.cos(ang32).astype(np.float32)
    f32_im = (-np.sin(ang32)).astype(np.float32)

    ang_tw = 2.0 * np.pi * n2 * k1 / 512.0
    tw_re = np.cos(ang_tw).astype(np.float32)
    tw_im = (-np.sin(ang_tw)).astype(np.float32)
    return f16_re, f16_im, f32_re, f32_im, tw_re, tw_im


def make_phi_hilbert(phi_syn: np.ndarray, n_fft: int = N_FFT_1024) -> np.ndarray:
    """Return fused [N_MCEP, n_bins] matrix mapping mcep directly to minimum-phase phi_min."""
    n_bins = n_fft // 2 + 1
    n = np.arange(n_fft, dtype=np.float64)[:, None]
    k = np.arange(n_bins, dtype=np.float64)[None, :]
    ang = 2.0 * np.pi * n * k / n_fft
    idft_scale = np.full(n_bins, 2.0 / n_fft, dtype=np.float64)
    idft_scale[0] = 1.0 / n_fft
    idft_scale[-1] = 1.0 / n_fft

    h = np.zeros(n_fft, dtype=np.float64)
    h[1 : n_fft // 2] = 2.0
    c_mat = np.cos(ang) * idft_scale[None, :]
    s_mat = -np.sin(ang)
    hilbert = (c_mat * h[:, None]).T @ s_mat
    return (phi_syn.astype(np.float64) @ hilbert).astype(np.float32)


def make_phi_min_36(phi_syn: np.ndarray, n_fft: int = N_FFT_512) -> np.ndarray:
    """Pre-folded [36, n_bins] minimum-phase cepstral Hilbert matrix."""
    n_bins = n_fft // 2 + 1
    eye = np.eye(n_bins, dtype=np.float64)
    ceps = np.fft.irfft(eye, n=n_fft, axis=1)
    win = np.zeros(n_fft, dtype=np.float64)
    win[0] = 1.0
    win[1 : n_fft // 2] = 2.0
    win[n_fft // 2] = 1.0
    spec_min = np.fft.rfft(ceps * win[None, :], n=n_fft, axis=1)
    phi_min_mat = (-spec_min.imag).astype(np.float64)
    return (phi_syn.astype(np.float64) @ phi_min_mat).astype(np.float32)


_W_COLA_SQRT_1024 = make_cola_sqrt_window(N_FFT_1024, HOP)
_PHI_SYN_1024, _W_ANA_1024 = make_mel_basis(N_BINS_1024, N_MCEP, FS)


def _estimate_f0_autocorr(
    frames: np.ndarray, fs: int = FS, fmin: float = 60.0, fmax: float = 450.0
) -> tuple[np.ndarray, np.ndarray]:
    t_len, n_fft = frames.shape
    lag_min = max(1, int(fs / fmax))
    lag_max = min(n_fft // 2, int(fs / fmin))
    f0 = np.zeros(t_len, dtype=np.float32)
    voicing = np.zeros(t_len, dtype=np.float32)

    for t in range(t_len):
        x = frames[t] - np.mean(frames[t])
        if float(np.dot(x, x)) < 1e-7:
            continue
        spec = np.fft.rfft(x, n=2 * n_fft)
        ac = np.fft.irfft(spec * np.conj(spec), n=2 * n_fft)[: lag_max + 1]
        ac_norm = ac / (ac[0] + 1e-12)
        seg = ac_norm[lag_min : lag_max + 1]
        best_idx = int(np.argmax(seg))
        if float(seg[best_idx]) > 0.35:
            lag = float(lag_min + best_idx)
            if 0 < best_idx < len(seg) - 1:
                y0, y1, y2 = seg[best_idx - 1], seg[best_idx], seg[best_idx + 1]
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-9:
                    lag = lag + 0.5 * (y0 - y2) / denom
            f0[t] = float(np.clip(fs / max(lag, 1.0), fmin, fmax))
            voicing[t] = 1.0
    return f0, voicing


def _interpolate_log_f0(f0: np.ndarray, voicing: np.ndarray) -> np.ndarray:
    t_len = len(f0)
    voiced_idx = np.where((voicing > 0.5) & (f0 > 40.0))[0]
    if len(voiced_idx) == 0:
        return np.full(t_len, math.log(180.0), dtype=np.float32)
    log_v = np.log(np.clip(f0[voiced_idx], 50.0, 500.0))
    all_idx = np.arange(t_len, dtype=np.float64)
    return np.interp(all_idx, voiced_idx.astype(np.float64), log_v.astype(np.float64)).astype(np.float32)


def extract_features(
    pcm_f32: np.ndarray, prosody_2ch: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Extract 40 Hz frame-aligned DSP features (log_f0, voicing, mcep[36], bap[5]) from 24 kHz PCM."""
    x = np.asarray(pcm_f32, dtype=np.float32).ravel()
    if prosody_2ch is not None:
        p2 = np.asarray(prosody_2ch, dtype=np.float32).reshape(-1, 2)
        t_len = p2.shape[0]
    else:
        t_len = max(1, (len(x) + HOP - 1) // HOP)
        p2 = None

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
    win_rms = float(np.sqrt(np.mean(_W_COLA_SQRT_1024**2)))

    if p2 is not None:
        voiced_mask = p2 > 45.0
        has_v = voiced_mask.any(axis=1)
        f0 = np.zeros(t_len, dtype=np.float32)
        for t in range(t_len):
            if has_v[t]:
                vals = p2[t, voiced_mask[t]]
                f0[t] = float(np.clip(np.mean(vals), 50.0, 500.0))
        voicing = has_v.astype(np.float32)
    else:
        f0, voicing = _estimate_f0_autocorr(win_frames, fs=FS)

    log_f0 = _interpolate_log_f0(f0, voicing)
    spec = np.fft.rfft(win_frames, n=N_FFT_1024, axis=1)
    power = (spec.real**2 + spec.imag**2) / (N_FFT_1024 * (win_rms**2) + 1e-12)

    df = FS / N_FFT_1024
    log_env = np.empty((t_len, N_BINS_1024), dtype=np.float32)
    bap = np.ones((t_len, N_BAP), dtype=np.float32)
    freqs = np.linspace(0.0, FS / 2.0, N_BINS_1024, dtype=np.float32)
    band_masks = [
        (freqs >= BAP_EDGES_HZ[b]) & (freqs < BAP_EDGES_HZ[b + 1] + (1.0 if b == N_BAP - 1 else 0.0))
        for b in range(N_BAP)
    ]

    for t in range(t_len):
        pt = power[t]
        if voicing[t] > 0.5 and f0[t] > 45.0:
            w_bins = max(3, int(round(f0[t] / df)))
            if w_bins % 2 == 0:
                w_bins += 1
            kernel = np.ones(w_bins, dtype=np.float32) / w_bins
            p_smooth = np.convolve(np.pad(pt, w_bins // 2, mode="edge"), kernel, mode="valid")
            log_env[t] = 0.5 * np.log(np.maximum(p_smooth, 1e-10))
            for b in range(N_BAP):
                seg = pt[band_masks[b]]
                if seg.size < 3:
                    bap[t, b] = 0.1
                    continue
                med_ratio = float(np.median(seg)) / (float(np.mean(seg)) + 1e-12)
                bap[t, b] = float(np.clip((med_ratio - 0.05) / 0.65, 0.03, 0.95))
        else:
            kernel = np.ones(5, dtype=np.float32) / 5.0
            p_smooth = np.convolve(np.pad(pt, 2, mode="edge"), kernel, mode="valid")
            log_env[t] = 0.5 * np.log(np.maximum(p_smooth, 1e-10))
            bap[t, :] = 1.0

    mcep = (log_env @ _W_ANA_1024).astype(np.float32)
    return {"log_f0": log_f0, "voicing": voicing, "mcep": mcep, "bap": bap}


def compute_mcd_and_sc(orig: np.ndarray, recon: np.ndarray) -> tuple[float, float]:
    """Compute Mel-Cepstral Distortion (dB) and Spectral Convergence between two 24 kHz waveforms."""
    f_orig = extract_features(orig)
    f_recon = extract_features(recon)
    t = min(f_orig["mcep"].shape[0], f_recon["mcep"].shape[0])
    diff = f_orig["mcep"][:t, 1:] - f_recon["mcep"][:t, 1:]
    mcd_db = float((10.0 * math.sqrt(2.0) / math.log(10.0)) * np.mean(np.sqrt(np.sum(diff**2, axis=1))))

    n = min(len(orig), len(recon))
    n_fr = max(1, (n - N_FFT_1024) // HOP + 1)
    s_o, s_r = [], []
    for i in range(n_fr):
        s0 = i * HOP
        s_o.append(np.abs(np.fft.rfft(orig[s0 : s0 + N_FFT_1024] * _W_COLA_SQRT_1024)))
        s_r.append(np.abs(np.fft.rfft(recon[s0 : s0 + N_FFT_1024] * _W_COLA_SQRT_1024)))
    mo, mr = np.stack(s_o), np.stack(s_r)
    sc = float(np.linalg.norm(mo - mr) / (np.linalg.norm(mo) + 1e-9))
    return mcd_db, sc


def compute_dyn_db(wav: np.ndarray, hop: int = HOP) -> float:
    """Frame-RMS dynamic range (p95 - p10 in dB)."""
    n_fr = len(wav) // hop
    if n_fr < 4:
        return 0.0
    frames = wav[: n_fr * hop].reshape(n_fr, hop)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)
    return float(np.percentile(db, 95) - np.percentile(db, 10))


class CausalConvNeXt1dBlock(nn.Module):
    """Causal left-padded dilated ConvNeXt-1D block with optional per-block FiLM conditioning.

    Pointwise convolutions are executed via `F.linear` so INT8 export produces
    0 `ConvInteger` ops.
    """

    def __init__(self, dim: int, mid_dim: int, kernel_size: int = 7, dilation: int = 1) -> None:
        super().__init__()
        self.dim = int(dim)
        self.mid_dim = int(mid_dim)
        self.pad_left = (kernel_size - 1) * dilation
        self.dwconv = nn.Conv1d(
            self.dim, self.dim, kernel_size=kernel_size, padding=0, dilation=dilation, groups=self.dim
        )
        self.norm = ChannelNorm1d(self.dim)
        self.pw1 = nn.Conv1d(self.dim, self.mid_dim, kernel_size=1)
        self.pw2 = nn.Conv1d(self.mid_dim, self.dim, kernel_size=1)

    def _pointwise(self, h: torch.Tensor) -> torch.Tensor:
        h_t = h.transpose(1, 2)
        h_t = F.silu(F.linear(h_t, self.pw1.weight.squeeze(-1), self.pw1.bias))
        h_t = F.linear(h_t, self.pw2.weight.squeeze(-1), self.pw2.bias)
        return h_t.transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        scale: torch.Tensor | None = None,
        shift: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm(self.dwconv(F.pad(x, (self.pad_left, 0))))
        if scale is not None and shift is not None:
            h = h * (1.0 + scale) + shift
        return x + self._pointwise(h)

    def forward_stream(
        self,
        x: torch.Tensor,
        buf: torch.Tensor,
        scale: torch.Tensor | None = None,
        shift: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_cat = torch.cat([buf, x], dim=2)
        new_buf = x_cat[:, :, -self.pad_left :]
        h = self.norm(self.dwconv(x_cat))
        if scale is not None and shift is not None:
            h = h * (1.0 + scale) + shift
        return x + self._pointwise(h), new_buf


class DSPVocoder(nn.Module):
    """Pure-DSP 1024-pt Cooley-Tukey mel-cepstral + 5-band aperiodicity vocoder."""

    def __init__(
        self,
        noise_bank_len: int = 8192,
        seed: int = 12345,
        mcep_boost: float = 1.0,
        silence_gate_thresh: float = -9.0,
        silence_gate_slope: float = 1.5,
    ) -> None:
        super().__init__()
        f32_re, f32_im, tw_re, tw_im = make_radix32_tables(RADIX_32)
        phi_syn, _ = make_mel_basis(N_BINS_1024, N_MCEP, FS)
        phi_hilbert = make_phi_hilbert(phi_syn, N_FFT_1024)
        bap_mat = make_bap_matrix(N_BINS_1024, FS)
        w_sqrt = make_cola_sqrt_window(N_FFT_1024, HOP)

        self.register_buffer("f32_re", torch.from_numpy(f32_re))
        self.register_buffer("f32_im", torch.from_numpy(f32_im))
        self.register_buffer("tw_re", torch.from_numpy(tw_re))
        self.register_buffer("tw_im", torch.from_numpy(tw_im))
        self.register_buffer("phi_syn", torch.from_numpy(phi_syn))
        self.register_buffer("phi_hilbert", torch.from_numpy(phi_hilbert))
        self.register_buffer("bap_mat", torch.from_numpy(bap_mat))
        self.register_buffer("w_sqrt", torch.from_numpy(w_sqrt))

        mcep_scale = np.full(N_MCEP, float(mcep_boost), dtype=np.float32)
        mcep_scale[0] = 1.0
        self.register_buffer("mcep_scale", torch.from_numpy(mcep_scale).view(1, 1, N_MCEP))
        self.silence_gate_thresh = float(silence_gate_thresh)
        self.silence_gate_slope = float(silence_gate_slope)
        self.register_buffer("conj_idx", torch.arange(N_BINS_1024 - 2, 0, -1, dtype=torch.long))

        rng = np.random.default_rng(seed)
        noise_bank = rng.standard_normal(noise_bank_len).astype(np.float32)
        noise_bank = noise_bank / (np.std(noise_bank) + 1e-8)
        self.register_buffer("noise_bank", torch.from_numpy(noise_bank))
        self.noise_bank_len = int(noise_bank_len)

        self.register_buffer("frame_offsets", torch.arange(N_FFT_1024, dtype=torch.long))
        n_hop = torch.arange(HOP, dtype=torch.float32)
        self.register_buffer("hop_n", n_hop.view(1, 1, HOP))
        self.register_buffer("hop_n2", (0.5 * (n_hop**2) / float(HOP)).view(1, 1, HOP))
        self.register_buffer("hop_alpha", (n_hop / float(HOP)).view(1, 1, HOP))

    def _rfft_1024(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t_len = x.shape[0]
        x2 = x.reshape(t_len, RADIX_32, RADIX_32).transpose(1, 2)
        s1_re = torch.matmul(x2, self.f32_re)
        s1_im = torch.matmul(x2, self.f32_im)
        t_re = (s1_re * self.tw_re - s1_im * self.tw_im).transpose(1, 2)
        t_im = (s1_re * self.tw_im + s1_im * self.tw_re).transpose(1, 2)
        o_re = torch.matmul(t_re, self.f32_re) - torch.matmul(t_im, self.f32_im)
        o_im = torch.matmul(t_re, self.f32_im) + torch.matmul(t_im, self.f32_re)
        return (
            o_re.transpose(1, 2).reshape(t_len, N_FFT_1024)[:, :N_BINS_1024],
            o_im.transpose(1, 2).reshape(t_len, N_FFT_1024)[:, :N_BINS_1024],
        )

    def _irfft_1024(self, y_re: torch.Tensor, y_im: torch.Tensor) -> torch.Tensor:
        t_len = y_re.shape[0]
        full_re = torch.cat([y_re, y_re[:, self.conj_idx]], dim=1)
        full_im = torch.cat([y_im, -y_im[:, self.conj_idx]], dim=1)
        x_re = full_re.reshape(t_len, RADIX_32, RADIX_32).transpose(1, 2)
        x_im = full_im.reshape(t_len, RADIX_32, RADIX_32).transpose(1, 2)
        s1_re = torch.matmul(x_re, self.f32_re) + torch.matmul(x_im, self.f32_im)
        s1_im = torch.matmul(x_im, self.f32_re) - torch.matmul(x_re, self.f32_im)
        t_re = (s1_re * self.tw_re + s1_im * self.tw_im).transpose(1, 2)
        t_im = (s1_im * self.tw_re - s1_re * self.tw_im).transpose(1, 2)
        o_re = torch.matmul(t_re, self.f32_re) + torch.matmul(t_im, self.f32_im)
        return o_re.transpose(1, 2).reshape(t_len, N_FFT_1024) * (1.0 / float(N_FFT_1024))

    def _frame_signal(self, x: torch.Tensor, t_len: int) -> torch.Tensor:
        pad_left = OVERLAP_1024 // 2
        pad_right = OVERLAP_1024 - pad_left
        x_pad = F.pad(x, (pad_left, pad_right))
        frame_starts = torch.arange(t_len, device=x.device, dtype=torch.long) * HOP
        idx = frame_starts[:, None] + self.frame_offsets[None, :]
        return x_pad[:, idx]

    def forward(
        self,
        log_f0: torch.Tensor,
        voicing: torch.Tensor,
        mcep: torch.Tensor,
        bap: torch.Tensor,
    ) -> torch.Tensor:
        t_len = log_f0.shape[1]
        n_samples = t_len * HOP
        f0_frame = torch.exp(torch.clamp(log_f0, math.log(50.0), math.log(500.0)))
        f0_next = torch.cat([f0_frame[:, 1:], f0_frame[:, -1:]], dim=1)
        df0 = f0_next - f0_frame
        two_pi = 2.0 * math.pi

        frame_dphi = (two_pi * HOP / FS) * (f0_frame + 0.5 * df0)
        phase_end = torch.cumsum(frame_dphi, dim=1)
        phase_start = F.pad(phase_end[:, :-1], (1, 0))
        phase_start = phase_start - two_pi * torch.floor(phase_start / two_pi)

        local_phase = (two_pi / FS) * (
            f0_frame.unsqueeze(-1) * self.hop_n + df0.unsqueeze(-1) * self.hop_n2
        )
        phase_full = (phase_start.unsqueeze(-1) + local_phase).reshape(1, n_samples)
        phase = phase_full - two_pi * torch.floor(phase_full / two_pi)
        f0_samp = (
            f0_frame.unsqueeze(-1) * (1.0 - self.hop_alpha) + f0_next.unsqueeze(-1) * self.hop_alpha
        ).reshape(1, n_samples)

        m_harm = torch.clamp(torch.floor(0.48 * FS / f0_samp), min=1.0, max=200.0)
        denom = torch.sin(0.5 * phase)
        near_zero = torch.abs(denom) < 1e-4
        safe_denom = torch.where(near_zero, torch.ones_like(denom), denom)
        blit_raw = torch.where(
            near_zero, 2.0 * m_harm + 1.0, torch.sin((m_harm + 0.5) * phase) / safe_denom
        ) - 1.0
        exc_h = blit_raw / torch.sqrt(2.0 * m_harm)

        n_idx = torch.arange(n_samples, device=log_f0.device, dtype=torch.long) % self.noise_bank_len
        exc_n = self.noise_bank[n_idx].unsqueeze(0)

        h_frames = (self._frame_signal(exc_h, t_len) * self.w_sqrt[None, None, :]).reshape(t_len, N_FFT_1024)
        n_frames = (self._frame_signal(exc_n, t_len) * self.w_sqrt[None, None, :]).reshape(t_len, N_FFT_1024)
        xh_re, xh_im = self._rfft_1024(h_frames)
        xn_re, xn_im = self._rfft_1024(n_frames)
        xh_re, xh_im = xh_re.unsqueeze(0), xh_im.unsqueeze(0)
        xn_re, xn_im = xn_re.unsqueeze(0), xn_im.unsqueeze(0)

        v = torch.clamp(voicing, 0.0, 1.0).unsqueeze(-1)
        aper = torch.clamp(torch.matmul(bap, self.bap_mat), 0.0, 1.0)
        per_energy = (v * v) * (1.0 - aper * aper)
        per_gain = torch.sqrt(torch.clamp(per_energy, min=0.0))
        ap_gain = torch.sqrt(torch.clamp(1.0 - per_energy, min=0.0))

        x_re = per_gain * xh_re + ap_gain * xn_re
        x_im = per_gain * xh_im + ap_gain * xn_im

        mcep_s = mcep * self.mcep_scale
        mag = torch.exp(torch.clamp(torch.matmul(mcep_s, self.phi_syn), -12.0, 6.0))
        gate = torch.sigmoid((mcep[:, :, 0:1] - self.silence_gate_thresh) * self.silence_gate_slope)
        mag = mag * gate

        phi_min = torch.matmul(mcep_s, self.phi_hilbert)
        h_re, h_im = mag * torch.cos(phi_min), mag * torch.sin(phi_min)
        y_re = (x_re * h_re - x_im * h_im).reshape(t_len, N_BINS_1024)
        y_im = (x_re * h_im + x_im * h_re).reshape(t_len, N_BINS_1024)

        y_frames = self._irfft_1024(y_re, y_im).unsqueeze(0) * self.w_sqrt[None, None, :]
        head = y_frames[:, :, :HOP]
        tail_prev = F.pad(y_frames[:, :-1, HOP:], (0, 0, 1, 0))
        out = torch.cat([head[:, :, :OVERLAP_1024] + tail_prev, head[:, :, OVERLAP_1024:]], dim=2)
        return torch.clamp(out.reshape(1, n_samples), -0.99, 0.99)


class DSPNeuralVocoder(nn.Module):
    """80 Hz n_fft=512 transpose-free radix-16x32 Harmonic+Noise Neural-DSP Vocoder.

    Shared core vocoder for Chotu v0.3, v0.4, and v0.5:
      - 40 Hz input (hop=600) -> 80 Hz internal (hop=300, win=512, ola_tail=212)
      - Causal ConvNeXt-1D stack with per-block FiLM conditioning
      - Factorized spectral head (dim -> head_mid -> GELU -> 771)
      - O(1) closed-form bandlimited geometric BLIT harmonics + prime-strided noise bank
      - Transpose-free radix-16x32 512-pt RFFT/IRFFT + exact COLA sqrt-Tukey OLA
    """

    def __init__(
        self,
        dim: int = 120,
        mid_dim: int = 240,
        head_mid: int = 48,
        latent_dim: int = LATENT_DIM,
        lookahead: int = 1,
        noise_bank_len: int = 8192,
        seed: int = 12345,
        silence_gate_thresh: float = -9.0,
        silence_gate_slope: float = 1.5,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.mid_dim = int(mid_dim)
        self.head_mid = int(head_mid)
        self.latent_dim = int(latent_dim)
        self.la = int(lookahead)
        if self.la not in (0, 1):
            raise ValueError(f"lookahead must be 0 or 1, got {self.la}")
        self.stem_pad_left = 4 - self.la
        self.in_ch = 1 + 1 + N_MCEP + N_BAP + self.latent_dim  # 75
        self.silence_gate_thresh = float(silence_gate_thresh)
        self.silence_gate_slope = float(silence_gate_slope)

        self.stem = nn.Sequential(
            nn.Conv1d(self.in_ch, self.dim, kernel_size=5, padding=0),
            ChannelNorm1d(self.dim),
        )
        self.blocks = nn.ModuleList(
            [
                CausalConvNeXt1dBlock(self.dim, self.mid_dim, kernel_size=7, dilation=d)
                for d in BLK_DILATIONS
            ]
        )
        self.out_norm = ChannelNorm1d(self.dim)
        self.head = nn.Sequential(
            nn.Conv1d(self.dim, self.head_mid, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(self.head_mid, N_BINS_512 * 3, kernel_size=1),
        )
        nn.init.zeros_(self.head[2].weight)
        nn.init.zeros_(self.head[2].bias)

        self.tilt_head = nn.Conv1d(self.dim, 1, kernel_size=1)
        nn.init.zeros_(self.tilt_head.weight)
        nn.init.zeros_(self.tilt_head.bias)

        f16_re, f16_im, f32_re, f32_im, tw_re, tw_im = make_radix16x32_tables()
        phi_syn, _ = make_mel_basis(N_BINS_512, N_MCEP, FS)
        phi_min_36 = make_phi_min_36(phi_syn, N_FFT_512)
        bap_mat = make_bap_matrix(N_BINS_512, FS)
        w_sqrt = make_cola_sqrt_window_512(WIN_OUT_512, HOP_80HZ)

        self.register_buffer("f16_re", torch.from_numpy(f16_re))
        self.register_buffer("f16_im", torch.from_numpy(f16_im))
        self.register_buffer("f32_re", torch.from_numpy(f32_re))
        self.register_buffer("f32_im", torch.from_numpy(f32_im))
        self.register_buffer("tw_re", torch.from_numpy(tw_re))
        self.register_buffer("tw_im", torch.from_numpy(tw_im))
        self.register_buffer("phi_syn", torch.from_numpy(phi_syn))
        self.register_buffer("phi_min_36", torch.from_numpy(phi_min_36))
        self.register_buffer("bap_mat", torch.from_numpy(bap_mat))
        self.register_buffer("w_sqrt", torch.from_numpy(w_sqrt))
        self.register_buffer("conj_idx", torch.arange(N_BINS_512 - 2, 0, -1, dtype=torch.long))
        self.min_phase_scale = nn.Parameter(torch.full((1, 1, N_BINS_512), 0.5))

        rng = np.random.default_rng(seed)
        noise_bank = rng.standard_normal(noise_bank_len).astype(np.float32)
        noise_bank = noise_bank / (np.std(noise_bank) + 1e-8)
        self.register_buffer("noise_bank", torch.from_numpy(noise_bank))
        self.noise_bank_len = int(noise_bank_len)
        self.noise_max_start = self.noise_bank_len - WIN_OUT_512
        self.noise_prime_stride = 4093

        self.register_buffer("win_offsets", torch.arange(WIN_OUT_512, dtype=torch.long))
        self.register_buffer("win_n", torch.arange(WIN_OUT_512, dtype=torch.float32).view(1, 1, WIN_OUT_512))

    def get_config(self) -> dict:
        return {
            "dim": self.dim,
            "mid_dim": self.mid_dim,
            "head_mid": self.head_mid,
            "latent_dim": self.latent_dim,
            "lookahead": self.la,
            "noise_bank_len": self.noise_bank_len,
            "silence_gate_thresh": self.silence_gate_thresh,
            "silence_gate_slope": self.silence_gate_slope,
        }

    def init_states(
        self,
        batch_size: int = 1,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = device if device is not None else self.w_sqrt.device
        stem_buf = torch.zeros((batch_size, self.in_ch, self.stem_pad_left), device=dev, dtype=dtype)
        conv_buf = torch.zeros((batch_size, self.dim, CONV_BUF_LEN), device=dev, dtype=dtype)
        phase_state = torch.zeros((batch_size,), device=dev, dtype=dtype)
        ola_tail = torch.zeros((batch_size, OLA_TAIL_512), device=dev, dtype=dtype)
        noise_pos = torch.zeros((1,), device=dev, dtype=torch.long)
        return stem_buf, conv_buf, phase_state, ola_tail, noise_pos

    def rfft_512(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Transpose-free 512-pt RFFT via radix-16 x radix-32 Cooley-Tukey MatMuls. x: [N, 512]."""
        n_batch = x.shape[0]
        x_mat = x.reshape(n_batch, 16, 32).transpose(1, 2)
        u_re = torch.matmul(x_mat, self.f16_re)
        u_im = torch.matmul(x_mat, self.f16_im)
        v_re = u_re * self.tw_re - u_im * self.tw_im
        v_im = u_re * self.tw_im + u_im * self.tw_re
        y_re = (torch.matmul(self.f32_re, v_re) - torch.matmul(self.f32_im, v_im)).reshape(n_batch, N_FFT_512)
        y_im = (torch.matmul(self.f32_im, v_re) + torch.matmul(self.f32_re, v_im)).reshape(n_batch, N_FFT_512)
        return y_re[:, :N_BINS_512], y_im[:, :N_BINS_512]

    def irfft_512(self, y_re: torch.Tensor, y_im: torch.Tensor) -> torch.Tensor:
        """Transpose-free 512-pt IRFFT via radix-16 x radix-32 Cooley-Tukey MatMuls. y_re/im: [N, 257]."""
        n_batch = y_re.shape[0]
        full_re = torch.cat([y_re, y_re[:, self.conj_idx]], dim=1)
        full_im = torch.cat([-y_im, y_im[:, self.conj_idx]], dim=1)
        r_mat = full_re.reshape(n_batch, 16, 32).transpose(1, 2)
        i_mat = full_im.reshape(n_batch, 16, 32).transpose(1, 2)
        u_re = torch.matmul(r_mat, self.f16_re) - torch.matmul(i_mat, self.f16_im)
        u_im = torch.matmul(r_mat, self.f16_im) + torch.matmul(i_mat, self.f16_re)
        v_re = u_re * self.tw_re - u_im * self.tw_im
        v_im = u_re * self.tw_im + u_im * self.tw_re
        out_re = torch.matmul(self.f32_re, v_re) - torch.matmul(self.f32_im, v_im)
        return out_re.reshape(n_batch, N_FFT_512) * (1.0 / float(N_FFT_512))

    def _upsample_2x(self, x: torch.Tensor) -> torch.Tensor:
        return x.repeat_interleave(2, dim=1)

    def _build_in_feat(
        self,
        log_f0: torch.Tensor,
        voicing: torch.Tensor,
        mcep: torch.Tensor,
        bap: torch.Tensor,
        latent: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, t_len = log_f0.shape
        if latent is None:
            latent = torch.zeros((bsz, t_len, self.latent_dim), device=log_f0.device, dtype=log_f0.dtype)
        v_c = torch.clamp(voicing, 0.0, 1.0)
        log_f0_80 = self._upsample_2x(log_f0)
        v_80 = self._upsample_2x(v_c)
        mcep_80 = self._upsample_2x(mcep)
        bap_80 = self._upsample_2x(bap)
        lat_80 = self._upsample_2x(latent)
        feat = torch.cat(
            [
                ((log_f0_80 - 5.2) * 2.5).unsqueeze(-1),
                v_80.unsqueeze(-1),
                mcep_80 * 0.25,
                bap_80,
                lat_80,
            ],
            dim=-1,
        ).transpose(1, 2)
        return feat, log_f0_80, v_80, mcep_80, bap_80

    def build_la_halo(
        self,
        log_f0_next: torch.Tensor,
        voicing_next: torch.Tensor,
        mcep_next: torch.Tensor,
        bap_next: torch.Tensor,
        latent_next: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = log_f0_next.shape[0]
        if latent_next is None:
            latent_next = torch.zeros(
                (bsz, 1, self.latent_dim), device=log_f0_next.device, dtype=log_f0_next.dtype
            )
        v_n = torch.clamp(voicing_next[:, :1], 0.0, 1.0)
        return torch.cat(
            [
                ((log_f0_next[:, :1] - 5.2) * 2.5).unsqueeze(-1),
                v_n.unsqueeze(-1),
                mcep_next[:, :1] * 0.25,
                bap_next[:, :1],
                latent_next[:, :1],
            ],
            dim=-1,
        ).transpose(1, 2)

    def _synthesize(
        self,
        log_f0_80: torch.Tensor,
        v_80: torch.Tensor,
        mcep_80: torch.Tensor,
        bap_80: torch.Tensor,
        h_feat: torch.Tensor,
        phase_state: torch.Tensor,
        ola_tail: torch.Tensor,
        noise_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, t2_len = log_f0_80.shape
        n_samples = t2_len * HOP_80HZ

        f0_80 = torch.exp(torch.clamp(log_f0_80, math.log(50.0), math.log(500.0)))
        two_pi = 2.0 * math.pi
        frame_dphi = (two_pi * HOP_80HZ / FS) * f0_80
        frame_dphi = frame_dphi - two_pi * torch.floor(frame_dphi / two_pi)
        p_init = phase_state.reshape(bsz, 1)
        phase_end = p_init + torch.cumsum(frame_dphi, dim=1)
        phase_start = torch.cat([p_init, phase_end[:, :-1]], dim=1)
        phase_start = phase_start - two_pi * torch.floor(phase_start / two_pi)
        new_phase = phase_end[:, -1]
        new_phase = (new_phase - two_pi * torch.floor(new_phase / two_pi)).reshape(phase_state.shape)

        h_norm_t = self.out_norm(h_feat).transpose(1, 2)
        omega = (two_pi / FS) * f0_80.unsqueeze(-1)
        theta = phase_start.unsqueeze(-1) + omega * self.win_n
        k_nyq = torch.clamp(torch.floor((0.45 * FS) / f0_80), min=1.0).unsqueeze(-1)

        raw_r = F.linear(h_norm_t, self.tilt_head.weight.squeeze(-1), self.tilt_head.bias)
        r = 0.55 + 0.435 * torch.sigmoid(raw_r + 1.5)
        r2 = r * r
        rk = torch.pow(r, k_nyq)
        rk1 = rk * r
        rk2 = rk1 * r

        cos_t = torch.cos(theta)
        denom = 1.0 - 2.0 * r * cos_t + r2
        num = r * cos_t - r2 - rk1 * torch.cos((k_nyq + 1.0) * theta) + rk2 * torch.cos(k_nyq * theta)
        rms = torch.sqrt(0.5 * r2 * (1.0 - rk * rk) / (1.0 - r2) + 1e-8)
        h_frames = ((num / denom) / rms) * (v_80.unsqueeze(-1) * self.w_sqrt.view(1, 1, WIN_OUT_512))

        xh_re, xh_im = self.rfft_512(h_frames.reshape(bsz * t2_len, WIN_OUT_512))
        xh_re = xh_re.reshape(bsz, t2_len, N_BINS_512)
        xh_im = xh_im.reshape(bsz, t2_len, N_BINS_512)

        t_idx = noise_pos + torch.arange(t2_len, device=log_f0_80.device, dtype=torch.long)
        if self.training:
            rand_off = torch.randint(0, self.noise_max_start, (1,), device=log_f0_80.device)
            n_starts = (t_idx * self.noise_prime_stride + rand_off) % self.noise_max_start
        else:
            n_starts = (t_idx * self.noise_prime_stride) % self.noise_max_start
        n_idx = n_starts[:, None] + self.win_offsets[None, :]
        n_win = self.noise_bank[n_idx] * self.w_sqrt[None, :]
        xn_re, xn_im = self.rfft_512(n_win)
        xn_re, xn_im = xn_re.unsqueeze(0), xn_im.unsqueeze(0)
        new_noise_pos = (noise_pos + t2_len).reshape(noise_pos.shape)

        raw = F.linear(
            F.gelu(F.linear(h_norm_t, self.head[0].weight.squeeze(-1), self.head[0].bias)),
            self.head[2].weight.squeeze(-1),
            self.head[2].bias,
        )
        g_re_d = raw[:, :, :N_BINS_512]
        g_im_d = raw[:, :, N_BINS_512 : 2 * N_BINS_512]
        log_n_d = raw[:, :, 2 * N_BINS_512 :]

        env_mag = torch.exp(torch.clamp(torch.matmul(mcep_80, self.phi_syn), -12.0, 6.0))
        gate = torch.sigmoid((mcep_80[:, :, 0:1] - self.silence_gate_thresh) * self.silence_gate_slope)
        env_mag = env_mag * gate

        g_re = env_mag * (1.0 + g_re_d)
        g_im = env_mag * g_im_d

        phi_min = torch.matmul(mcep_80, self.phi_min_36) * self.min_phase_scale
        cp, sp = torch.cos(phi_min), torch.sin(phi_min)
        g_re, g_im = g_re * cp - g_im * sp, g_re * sp + g_im * cp

        aper = torch.clamp(torch.matmul(bap_80, self.bap_mat), 0.03, 1.0)
        ap_prior = 1.0 - v_80.unsqueeze(-1) * (1.0 - aper)
        n_mag = env_mag * ap_prior * torch.exp(torch.clamp(log_n_d, -4.0, 3.0))

        y_re = (xh_re * g_re - xh_im * g_im + xn_re * n_mag).reshape(bsz * t2_len, N_BINS_512)
        y_im = (xh_re * g_im + xh_im * g_re + xn_im * n_mag).reshape(bsz * t2_len, N_BINS_512)

        y_frames = self.irfft_512(y_re, y_im).reshape(bsz, t2_len, WIN_OUT_512)
        y_frames = y_frames * self.w_sqrt.view(1, 1, WIN_OUT_512)

        prev_tails = torch.cat([ola_tail.unsqueeze(1), y_frames[:, :-1, HOP_80HZ:]], dim=1)
        out_head = y_frames[:, :, :OLA_TAIL_512] + prev_tails
        out_flat = y_frames[:, :, OLA_TAIL_512:HOP_80HZ]
        out = torch.cat([out_head, out_flat], dim=2).reshape(bsz, n_samples)
        new_ola_tail = y_frames[:, -1, HOP_80HZ:]
        return torch.clamp(out, -0.99, 0.99), new_phase, new_ola_tail, new_noise_pos

    def forward(
        self,
        log_f0: torch.Tensor,
        voicing: torch.Tensor,
        mcep: torch.Tensor,
        bap: torch.Tensor,
        latent: torch.Tensor | None = None,
        voc_film: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = log_f0.shape[0]
        feat, log_f0_80, v_80, mcep_80, bap_80 = self._build_in_feat(log_f0, voicing, mcep, bap, latent)
        h = self.stem[1](self.stem[0](F.pad(feat, (self.stem_pad_left, self.la))))
        for bi, blk in enumerate(self.blocks):
            sc = voc_film[:, bi, 0].unsqueeze(-1) if voc_film is not None else None
            sh = voc_film[:, bi, 1].unsqueeze(-1) if voc_film is not None else None
            h = blk(h, sc, sh)
        phase_state = torch.zeros((bsz,), device=log_f0.device, dtype=log_f0.dtype)
        ola_tail = torch.zeros((bsz, OLA_TAIL_512), device=log_f0.device, dtype=log_f0.dtype)
        noise_pos = torch.zeros((1,), device=log_f0.device, dtype=torch.long)
        audio, _, _, _ = self._synthesize(
            log_f0_80, v_80, mcep_80, bap_80, h, phase_state, ola_tail, noise_pos
        )
        return audio

    def forward_stream(
        self,
        log_f0: torch.Tensor,
        voicing: torch.Tensor,
        mcep: torch.Tensor,
        bap: torch.Tensor,
        latent: torch.Tensor | None,
        voc_film: torch.Tensor | None,
        stem_buf: torch.Tensor,
        conv_buf: torch.Tensor,
        phase_state: torch.Tensor,
        ola_tail: torch.Tensor,
        noise_pos: torch.Tensor,
        next_x80: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = log_f0.shape[0]
        feat, log_f0_80, v_80, mcep_80, bap_80 = self._build_in_feat(log_f0, voicing, mcep, bap, latent)

        if self.la > 0:
            if next_x80 is None:
                next_x80 = torch.zeros((bsz, self.in_ch, self.la), device=feat.device, dtype=feat.dtype)
            s_cat = torch.cat([stem_buf, feat, next_x80], dim=2)
            new_stem_buf = s_cat[:, :, -(self.stem_pad_left + self.la) : -self.la]
        else:
            s_cat = torch.cat([stem_buf, feat], dim=2)
            new_stem_buf = s_cat[:, :, -self.stem_pad_left :]

        s_t = s_cat.transpose(1, 2)
        s_unfold = torch.cat(
            [s_t[:, 0:-4, :], s_t[:, 1:-3, :], s_t[:, 2:-2, :], s_t[:, 3:-1, :], s_t[:, 4:, :]],
            dim=2,
        )
        w_stem = self.stem[0].weight.permute(0, 2, 1).reshape(self.dim, self.in_ch * 5)
        h = self.stem[1](F.linear(s_unfold, w_stem, self.stem[0].bias).transpose(1, 2))

        new_bufs = []
        off = 0
        for bi, (blk, pad_l) in enumerate(zip(self.blocks, BLK_PADS)):
            sc = voc_film[:, bi, 0].unsqueeze(-1) if voc_film is not None else None
            sh = voc_film[:, bi, 1].unsqueeze(-1) if voc_film is not None else None
            h, nb = blk.forward_stream(h, conv_buf[:, :, off : off + pad_l], sc, sh)
            new_bufs.append(nb)
            off += pad_l
        new_conv_buf = torch.cat(new_bufs, dim=2)

        audio, new_phase, new_ola_tail, new_noise_pos = self._synthesize(
            log_f0_80, v_80, mcep_80, bap_80, h, phase_state, ola_tail, noise_pos
        )
        return audio, new_stem_buf, new_conv_buf, new_phase, new_ola_tail, new_noise_pos


__all__ = [
    "FS",
    "HOP",
    "HOP_80HZ",
    "N_FFT_1024",
    "N_BINS_1024",
    "OVERLAP_1024",
    "RADIX_32",
    "N_FFT_512",
    "N_BINS_512",
    "WIN_OUT_512",
    "OLA_TAIL_512",
    "N_MCEP",
    "N_BAP",
    "LATENT_DIM",
    "N_POS_FEAT",
    "BLK_DILATIONS",
    "BLK_PADS",
    "CONV_BUF_LEN",
    "BAP_EDGES_HZ",
    "make_cola_sqrt_window",
    "make_cola_sqrt_window_512",
    "make_mel_basis",
    "make_bap_matrix",
    "make_radix32_tables",
    "make_radix16x32_tables",
    "make_phi_hilbert",
    "make_phi_min_36",
    "extract_features",
    "compute_mcd_and_sc",
    "compute_dyn_db",
    "CausalConvNeXt1dBlock",
    "DSPVocoder",
    "DSPNeuralVocoder",
]
