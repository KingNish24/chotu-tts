"""Chotu TTS v0.6 Custom Voice Cloner Architectures & Frozen v0.5 FiLM Bridge.

Implements:
  - `MelF0FeatureExtractor`: Pure-PyTorch 16kHz wav -> (mel_f0 [B, 82, T], prosody_stats [B, 16]).
  - `ClonerOutput`: NamedTuple (film_pack [B, 2786], style_tokens [B, 8, 192], prosody_stats [B, 16], spk_id [B, 192]).
  - Arm A (`AlkoveHybridCloner`): Frozen alkove-timbre-1 [B, 192] + mel_f0 [B, 82, T] -> ClonerOutput (~1.24M params).
  - Arm B (`CustomConvNeXtCloner`): Standalone mel_f0 [B, 82, T] -> ClonerOutput (~1.92M params, 0 ConvInteger).
  - `FrozenV05FiLMBridge`: Injects `film_pack [B, 2786]` directly into a frozen `ChotuV05Model` + teacher FiLM extraction.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chotu_tts.models.v05 import ChotuV05Model
from chotu_tts.v06.voicepack import (
    FILM_PACK_DIM,
    PROSODY_DIM,
    SPK_ID_DIM,
    STYLE_TOKENS_SHAPE,
    concat_film_pack,
    split_film_pack,
)


class ClonerOutput(NamedTuple):
    """Unified output tuple from v0.6 voice cloners (ONNX-export friendly)."""

    film_pack: torch.Tensor
    style_tokens: torch.Tensor
    prosody_stats: torch.Tensor
    spk_id: torch.Tensor


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float,
    f_max: float,
) -> torch.Tensor:
    n_freqs = n_fft // 2 + 1
    all_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)
    m_min = _hz_to_mel(torch.tensor(f_min, dtype=torch.float32))
    m_max = _hz_to_mel(torch.tensor(f_max, dtype=torch.float32))
    m_pts = torch.linspace(float(m_min), float(m_max), n_mels + 2)
    f_pts = _mel_to_hz(m_pts)

    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down_slopes = (-slopes[:, :-2]) / torch.clamp(f_diff[:-1].unsqueeze(0), min=1e-6)
    up_slopes = slopes[:, 2:] / torch.clamp(f_diff[1:].unsqueeze(0), min=1e-6)
    fb = torch.clamp(torch.minimum(down_slopes, up_slopes), min=0.0)

    # Slaney-style area normalization
    enorm = 2.0 / torch.clamp(f_pts[2 : n_mels + 2] - f_pts[:n_mels], min=1e-6)
    fb = fb * enorm.unsqueeze(0)
    return fb  # [n_freqs, n_mels]


class MelF0FeatureExtractor(nn.Module):
    """Pure-PyTorch 16kHz audio -> `(mel_f0 [B, 82, T], prosody_stats [B, 16])`."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 160,
        win_length: int = 400,
        n_mels: int = 80,
        f_min: float = 40.0,
        f_max: float = 7600.0,
        f0_min: float = 60.0,
        f0_max: float = 500.0,
    ) -> None:
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.win_length = int(win_length)
        self.n_mels = int(n_mels)
        self.f0_min = float(f0_min)
        self.f0_max = float(f0_max)
        self.min_lag = max(1, int(math.floor(self.sample_rate / self.f0_max)))
        self.max_lag = min(self.win_length - 2, int(math.ceil(self.sample_rate / self.f0_min)))

        self.register_buffer("window", torch.hann_window(self.win_length, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "mel_fb",
            _build_mel_filterbank(self.sample_rate, self.n_fft, self.n_mels, f_min, f_max),
            persistent=False,
        )
        self.register_buffer(
            "mel_bin_idx",
            torch.linspace(0.0, 1.0, self.n_mels, dtype=torch.float32).view(1, self.n_mels, 1),
            persistent=False,
        )

    def _to_batch_tensor(self, wav: torch.Tensor | np.ndarray) -> torch.Tensor:
        if isinstance(wav, np.ndarray):
            x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).to(self.window.device)
        elif isinstance(wav, torch.Tensor):
            x = wav.to(device=self.window.device, dtype=torch.float32)
        else:
            x = torch.as_tensor(wav, dtype=torch.float32, device=self.window.device)

        if x.ndim == 1:
            x = x.unsqueeze(0)
        elif x.ndim == 3 and x.shape[1] == 1:
            x = x.squeeze(1)
        if x.ndim != 2:
            raise ValueError(f"Expected 1D [N] or 2D [B, N] waveform, got shape {tuple(x.shape)}")
        if x.shape[-1] < self.win_length:
            x = F.pad(x, (0, self.win_length - x.shape[-1]))
        return x

    def _extract_f0_and_energy(
        self, wav: torch.Tensor, target_frames: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast pure-PyTorch FFT-autocorrelation pitch & frame energy estimator."""
        bsz = wav.shape[0]
        pad_left = self.win_length // 2
        pad_right = self.win_length // 2
        padded = F.pad(wav, (pad_left, pad_right), mode="reflect")
        frames = padded.unfold(dimension=-1, size=self.win_length, step=self.hop_length)  # [B, T', W]
        if frames.shape[1] > target_frames:
            frames = frames[:, :target_frames, :]
        elif frames.shape[1] < target_frames:
            frames = F.pad(frames, (0, 0, 0, target_frames - frames.shape[1]))

        rms = torch.sqrt(torch.mean(frames * frames, dim=-1) + 1e-8)  # [B, T]
        log_energy = torch.log(rms + 1e-5)

        centered = frames - frames.mean(dim=-1, keepdim=True)
        win_frames = centered * self.window.view(1, 1, -1)
        ac_fft_size = 1 << (self.win_length * 2 - 1).bit_length()
        spec = torch.fft.rfft(win_frames, n=ac_fft_size, dim=-1)
        ac = torch.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=ac_fft_size, dim=-1)
        ac0 = torch.clamp(ac[:, :, 0], min=1e-6)

        search = ac[:, :, self.min_lag : self.max_lag + 1]  # [B, T, L]
        peak_val, peak_idx = torch.max(search, dim=-1)
        norm_peak = peak_val / ac0
        lags = (peak_idx + self.min_lag).to(torch.float32)
        f0_hz = torch.clamp(float(self.sample_rate) / lags, min=self.f0_min, max=self.f0_max)
        log_f0 = torch.log(f0_hz)

        energy_thresh = torch.quantile(log_energy, 0.25, dim=-1, keepdim=True) + 0.35
        voiced = (norm_peak > 0.35) & (log_energy > energy_thresh)
        voiced_f = voiced.to(torch.float32)

        # Ensure batch shape matches [B, T]
        return log_f0.reshape(bsz, target_frames), voiced_f.reshape(bsz, target_frames), log_energy

    def forward(self, wav: torch.Tensor | np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._to_batch_tensor(wav)
        bsz = x.shape[0]

        stft = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )  # [B, F, T]
        power = stft.real * stft.real + stft.imag * stft.imag
        mel = torch.matmul(power.transpose(1, 2), self.mel_fb).transpose(1, 2)  # [B, 80, T]
        log_mel = torch.log(torch.clamp(mel, min=1e-5))
        t_frames = log_mel.shape[-1]

        # Per-utterance normalized log-mel for channel features
        mel_mean = log_mel.mean(dim=(1, 2), keepdim=True)
        mel_std = torch.clamp(log_mel.std(dim=(1, 2), keepdim=True), min=1e-3)
        norm_mel = (log_mel - mel_mean) / mel_std

        log_f0, voiced_f, log_energy = self._extract_f0_and_energy(x, target_frames=t_frames)

        # Normalized log-F0 (matching v0.4/v0.5 lf0 scale) and per-clip normalized energy
        lf0_feat = ((log_f0 - 4.95303) / 0.32925) * voiced_f
        e_mean = log_energy.mean(dim=-1, keepdim=True)
        e_std = torch.clamp(log_energy.std(dim=-1, keepdim=True), min=1e-3)
        energy_feat = (log_energy - e_mean) / e_std

        mel_f0 = torch.cat([norm_mel, lf0_feat.unsqueeze(1), energy_feat.unsqueeze(1)], dim=1)  # [B, 82, T]

        # 16 explicit prosody statistics [B, 16]
        stats_list: list[torch.Tensor] = []
        mel_prob = F.softmax(log_mel, dim=1)
        centroid = (mel_prob * self.mel_bin_idx).sum(dim=1)  # [B, T]
        low_mel = log_mel[:, :20, :].mean(dim=1)
        high_mel = log_mel[:, 50:, :].mean(dim=1)
        tilt = high_mel - low_mel
        if t_frames > 1:
            mel_delta = norm_mel[:, :, 1:] - norm_mel[:, :, :-1]
            flux = torch.sqrt(torch.mean(mel_delta * mel_delta, dim=1) + 1e-8)
        else:
            flux = torch.zeros((bsz, 1), dtype=torch.float32, device=x.device)

        log_dur_proxy = math.log(max(float(t_frames) / 100.0, 1e-3))

        for b in range(bsz):
            v_mask = voiced_f[b] > 0.5
            v_ratio = voiced_f[b].mean()
            if bool(v_mask.any()):
                v_lf0 = log_f0[b, v_mask]
                f0_m = (v_lf0.mean() - 4.95303) / 0.32925
                f0_s = v_lf0.std(unbiased=False) / 0.32925 if v_lf0.numel() > 1 else v_lf0.new_tensor(0.0)
                q10, q50, q90 = torch.quantile(v_lf0, torch.tensor([0.1, 0.5, 0.9], device=x.device))
                f0_p10 = (q10 - 4.95303) / 0.32925
                f0_p50 = (q50 - 4.95303) / 0.32925
                f0_p90 = (q90 - 4.95303) / 0.32925
                f0_rng = (q90 - q10) / 0.32925
                f0_delta = (
                    (v_lf0[1:] - v_lf0[:-1]).std(unbiased=False) / 0.32925
                    if v_lf0.numel() > 2
                    else v_lf0.new_tensor(0.0)
                )
            else:
                z = x.new_tensor(0.0)
                f0_m = f0_s = f0_p10 = f0_p50 = f0_p90 = f0_rng = f0_delta = z

            eb = log_energy[b]
            eq10, eq90 = torch.quantile(eb, torch.tensor([0.1, 0.9], device=x.device))
            act_ratio = (eb > (eb.mean() - 0.5 * torch.clamp(eb.std(unbiased=False), min=1e-3))).to(torch.float32).mean()

            row = torch.stack(
                [
                    f0_m,
                    f0_s,
                    f0_p10,
                    f0_p50,
                    f0_p90,
                    f0_rng,
                    f0_delta,
                    v_ratio,
                    eb.mean(),
                    eb.std(unbiased=False),
                    eq90 - eq10,
                    act_ratio,
                    centroid[b].mean(),
                    tilt[b].mean(),
                    flux[b].mean(),
                    x.new_tensor(log_dur_proxy),
                ],
                dim=0,
            )
            stats_list.append(row)

        prosody_stats = torch.nan_to_num(torch.stack(stats_list, dim=0), nan=0.0, posinf=0.0, neginf=0.0)
        mel_f0 = torch.nan_to_num(mel_f0, nan=0.0, posinf=0.0, neginf=0.0)
        return mel_f0, prosody_stats


class _ConvNeXt1DBlock(nn.Module):
    """1D ConvNeXt block: depthwise Conv1d + LayerNorm + Linear-based inverted bottleneck (0 ConvInteger)."""

    def __init__(self, dim: int, mlp_dim: int, kernel_size: int = 7, dilation: int = 1) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.dwconv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=dim,
        )
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, mlp_dim)
        self.pw2 = nn.Linear(mlp_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.pw2(F.gelu(self.pw1(self.norm(h))))
        return x + h


class _MultiHeadAttention(nn.Module):
    """Pure Linear/MatMul multi-head attention (self or cross) with ONNX opset 17 compatibility."""

    def __init__(self, dim: int, kv_dim: int | None = None, num_heads: int = 4) -> None:
        super().__init__()
        kv_dim = dim if kv_dim is None else kv_dim
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(kv_dim, dim)
        self.v_proj = nn.Linear(kv_dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        bsz, q_len, _ = q_in.shape
        kv_len = kv_in.shape[1]

        q = self.q_proj(q_in).reshape(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).reshape(bsz, kv_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).reshape(bsz, kv_len, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, q_len, self.dim)
        return self.out_proj(out)


class _MultiHeadAttentiveStatsPool(nn.Module):
    """Multi-Head Attentive Statistics Pooling (weighted mean + std across time)."""

    def __init__(self, dim: int, num_heads: int = 4, attn_hidden: int = 112) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.attn = nn.Sequential(
            nn.Linear(dim, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, num_heads),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        bsz, t_len, _ = x.shape
        weights = F.softmax(self.attn(x), dim=1)  # [B, T, H]
        xh = x.reshape(bsz, t_len, self.num_heads, self.head_dim)
        w = weights.unsqueeze(-1)  # [B, T, H, 1]
        mean = (xh * w).sum(dim=1)  # [B, H, D]
        var = ((xh - mean.unsqueeze(1)).pow(2) * w).sum(dim=1)
        std = torch.sqrt(torch.clamp(var, min=1e-5))
        return torch.cat([mean.reshape(bsz, self.dim), std.reshape(bsz, self.dim)], dim=-1)  # [B, 2*C]


class AlkoveHybridCloner(nn.Module):
    """Arm A: Frozen alkove-timbre-1 [B, 192] + Mel+F0 Perceiver [B, 82, T] -> ClonerOutput (~1.24M params)."""

    def __init__(
        self,
        mel_f0_dim: int = 82,
        spk_dim: int = SPK_ID_DIM,
        hidden_dim: int = 192,
        mlp_dim: int = 320,
        num_style_tokens: int = STYLE_TOKENS_SHAPE[0],
        num_heads: int = 4,
        film_bottleneck: int = 96,
    ) -> None:
        super().__init__()
        self.mel_f0_dim = int(mel_f0_dim)
        self.spk_dim = int(spk_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_style_tokens = int(num_style_tokens)

        self.in_proj = nn.Linear(self.mel_f0_dim, self.hidden_dim)
        self.in_norm = nn.LayerNorm(self.hidden_dim)
        self.blocks = nn.ModuleList(
            [
                _ConvNeXt1DBlock(self.hidden_dim, mlp_dim=mlp_dim, kernel_size=7, dilation=1),
                _ConvNeXt1DBlock(self.hidden_dim, mlp_dim=mlp_dim, kernel_size=7, dilation=2),
            ]
        )

        # Perceiver style queries conditioned on alkove_emb
        self.style_queries = nn.Parameter(torch.randn(1, self.num_style_tokens, self.hidden_dim) * 0.02)
        self.spk_to_query = nn.Linear(self.spk_dim, self.hidden_dim)

        self.q_norm1 = nn.LayerNorm(self.hidden_dim)
        self.kv_norm1 = nn.LayerNorm(self.hidden_dim)
        self.cross_attn = _MultiHeadAttention(self.hidden_dim, self.hidden_dim, num_heads=num_heads)
        self.cross_ffn_norm = nn.LayerNorm(self.hidden_dim)
        self.cross_ffn = nn.Sequential(
            nn.Linear(self.hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, self.hidden_dim),
        )

        self.self_norm = nn.LayerNorm(self.hidden_dim)
        self.self_attn = _MultiHeadAttention(self.hidden_dim, self.hidden_dim, num_heads=num_heads)
        self.self_ffn_norm = nn.LayerNorm(self.hidden_dim)
        self.self_ffn = nn.Sequential(
            nn.Linear(self.hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, self.hidden_dim),
        )
        self.style_out_norm = nn.LayerNorm(self.hidden_dim)

        # Fuse alkove_emb + style mean + style std -> bottleneck -> FiLM / prosody / spk_id
        self.fusion = nn.Sequential(
            nn.Linear(self.spk_dim + 2 * self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, film_bottleneck),
            nn.SiLU(),
        )
        self.film_head = nn.Linear(film_bottleneck, FILM_PACK_DIM)
        self.prosody_head = nn.Linear(film_bottleneck, PROSODY_DIM)
        self.spk_delta = nn.Linear(film_bottleneck, self.spk_dim)
        nn.init.zeros_(self.spk_delta.weight)
        nn.init.zeros_(self.spk_delta.bias)

    def forward(self, alkove_emb: torch.Tensor, mel_f0: torch.Tensor) -> ClonerOutput:
        # alkove_emb: [B, 192], mel_f0: [B, 82, T]
        bsz = mel_f0.shape[0]
        x = F.silu(self.in_norm(self.in_proj(mel_f0.transpose(1, 2))))  # [B, T, 192]
        for blk in self.blocks:
            x = blk(x)

        q = self.style_queries.expand(bsz, -1, -1) + self.spk_to_query(alkove_emb).unsqueeze(1)
        q = q + self.cross_attn(self.q_norm1(q), self.kv_norm1(x))
        q = q + self.cross_ffn(self.cross_ffn_norm(q))
        q = q + self.self_attn(self.self_norm(q), self.self_norm(q))
        q = q + self.self_ffn(self.self_ffn_norm(q))
        style_tokens = self.style_out_norm(q)  # [B, 8, 192]

        style_mean = style_tokens.mean(dim=1)
        style_std = torch.sqrt(torch.clamp(style_tokens.var(dim=1, unbiased=False), min=1e-5))
        fused = self.fusion(torch.cat([alkove_emb, style_mean, style_std], dim=-1))

        film_pack = self.film_head(fused)
        prosody_stats = self.prosody_head(fused)
        spk_id = F.normalize(alkove_emb + 0.1 * self.spk_delta(fused), dim=-1, eps=1e-6)
        return ClonerOutput(
            film_pack=film_pack,
            style_tokens=style_tokens,
            prosody_stats=prosody_stats,
            spk_id=spk_id,
        )


class CustomConvNeXtCloner(nn.Module):
    """Arm B: 100% standalone pure-ONNX ConvNeXt/TDNN + MH-ASP + Style Cross-Attn (~1.92M params)."""

    def __init__(
        self,
        mel_f0_dim: int = 82,
        backbone_dim: int = 224,
        backbone_mlp_dim: int = 448,
        style_dim: int = STYLE_TOKENS_SHAPE[1],
        num_style_tokens: int = STYLE_TOKENS_SHAPE[0],
        num_heads: int = 4,
        asp_out_dim: int = 256,
        film_bottleneck: int = 112,
    ) -> None:
        super().__init__()
        self.mel_f0_dim = int(mel_f0_dim)
        self.backbone_dim = int(backbone_dim)
        self.style_dim = int(style_dim)
        self.num_style_tokens = int(num_style_tokens)

        self.stem = nn.Linear(self.mel_f0_dim, self.backbone_dim)
        self.stem_norm = nn.LayerNorm(self.backbone_dim)

        dilations = (1, 2, 3, 1, 2)
        self.blocks = nn.ModuleList(
            [
                _ConvNeXt1DBlock(
                    self.backbone_dim,
                    mlp_dim=backbone_mlp_dim,
                    kernel_size=5,
                    dilation=d,
                )
                for d in dilations
            ]
        )
        self.backbone_norm = nn.LayerNorm(self.backbone_dim)

        # Multi-Head Attentive Statistics Pooling -> speaker embedding
        self.asp = _MultiHeadAttentiveStatsPool(self.backbone_dim, num_heads=num_heads, attn_hidden=112)
        self.asp_proj = nn.Sequential(
            nn.Linear(2 * self.backbone_dim, asp_out_dim),
            nn.LayerNorm(asp_out_dim),
            nn.SiLU(),
        )
        self.spk_head = nn.Linear(asp_out_dim, SPK_ID_DIM)

        # Style Query Cross-Attention
        self.style_queries = nn.Parameter(torch.randn(1, self.num_style_tokens, self.style_dim) * 0.02)
        self.kv_proj = nn.Linear(self.backbone_dim, self.style_dim)
        self.q_norm = nn.LayerNorm(self.style_dim)
        self.kv_norm = nn.LayerNorm(self.style_dim)
        self.style_cross_attn = _MultiHeadAttention(self.style_dim, self.style_dim, num_heads=num_heads)
        self.style_ffn_norm = nn.LayerNorm(self.style_dim)
        self.style_ffn = nn.Sequential(
            nn.Linear(self.style_dim, 2 * self.style_dim),
            nn.GELU(),
            nn.Linear(2 * self.style_dim, self.style_dim),
        )
        self.style_out_norm = nn.LayerNorm(self.style_dim)

        # Joint bottleneck -> FiLM pack + prosody prediction
        self.joint_proj = nn.Sequential(
            nn.Linear(asp_out_dim + self.style_dim, film_bottleneck),
            nn.SiLU(),
        )
        self.film_head = nn.Linear(film_bottleneck, FILM_PACK_DIM)
        self.prosody_head = nn.Linear(film_bottleneck, PROSODY_DIM)

    def forward(self, mel_f0: torch.Tensor) -> ClonerOutput:
        # mel_f0: [B, 82, T]
        bsz = mel_f0.shape[0]
        x = F.silu(self.stem_norm(self.stem(mel_f0.transpose(1, 2))))  # [B, T, 224]
        for blk in self.blocks:
            x = blk(x)
        x = self.backbone_norm(x)

        asp_emb = self.asp_proj(self.asp(x))  # [B, 256]
        spk_id = F.normalize(self.spk_head(asp_emb), dim=-1, eps=1e-6)  # [B, 192]

        kv = self.kv_norm(self.kv_proj(x))
        q = self.style_queries.expand(bsz, -1, -1)
        q = q + self.style_cross_attn(self.q_norm(q), kv)
        q = q + self.style_ffn(self.style_ffn_norm(q))
        style_tokens = self.style_out_norm(q)  # [B, 8, 192]

        joint = self.joint_proj(torch.cat([asp_emb, style_tokens.mean(dim=1)], dim=-1))
        film_pack = self.film_head(joint)
        prosody_stats = self.prosody_head(joint)
        return ClonerOutput(
            film_pack=film_pack,
            style_tokens=style_tokens,
            prosody_stats=prosody_stats,
            spk_id=spk_id,
        )


class FrozenV05FiLMBridge(nn.Module):
    """Wraps a frozen `ChotuV05Model` to inject `film_pack [B, 2786]` directly into predictor+vocoder."""

    def __init__(self, model: ChotuV05Model) -> None:
        super().__init__()
        self.model = model
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.model.eval()

    def train(self, mode: bool = True) -> FrozenV05FiLMBridge:
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def extract_teacher_film(self, voice_vec: torch.Tensor) -> torch.Tensor:
        """Compute teacher `[B, 2786]` film_pack via frozen v0.5 `SharedSpeakerFiLM`."""
        enc_spk, dec_spk, dec_film, voc_film, f0_bias, dur_bias = self.model.predictor.shared_film(voice_vec)
        return concat_film_pack(enc_spk, dec_spk, dec_film, voc_film, f0_bias, dur_bias)

    def forward_from_film_pack(
        self,
        pids: torch.Tensor,
        film_pack: torch.Tensor,
        gt_durs: torch.Tensor | None = None,
        p_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run frozen v0.5 predictor+vocoder using `film_pack` (gradients flow through `film_pack`)."""
        enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = split_film_pack(film_pack)
        pred = self.model.predictor

        enc, log_dur_pred = pred.encode_phonemes(
            pids[:1],
            enc_spk[:1],
            p_mask=p_mask,
            dur_bias=dur_bias[:1],
        )
        if gt_durs is None:
            durs = torch.clamp(torch.round(torch.exp(torch.clamp(log_dur_pred[0], 0.0, 4.0))), min=1.0).long()
        else:
            durs = gt_durs.long()

        exp_enc, pos_feats = pred.build_expansion_single(enc, durs, frame_offset=0)
        log_f0_raw, v_logit, mcep, bap, latent, _ = pred.decode_frames(
            exp_enc,
            pos_feats,
            dec_spk[:1],
            dec_film[:1],
            lf0_bias=lf0_bias[:1],
            f_mask=None,
        )
        log_f0 = torch.clamp(log_f0_raw, 3.85, 6.2)
        voicing = torch.sigmoid(v_logit)
        waveform = self.model.vocoder(log_f0, voicing, mcep, bap, latent, voc_film=voc_film[:1])

        return {
            "waveform": waveform,
            "durs": durs,
            "log_dur_pred": log_dur_pred,
            "log_f0": log_f0,
            "voicing": voicing,
            "mcep": mcep,
            "bap": bap,
            "latent": latent,
        }

    def forward(
        self,
        pids: torch.Tensor,
        film_pack: torch.Tensor,
        gt_durs: torch.Tensor | None = None,
        p_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.forward_from_film_pack(pids, film_pack, gt_durs=gt_durs, p_mask=p_mask)


class PhysicsFrontEnd86(nn.Module):
    """100% ONNX opset-17 exportable 16 kHz raw audio -> (feats [B, 86, T], raw_prosody [B, 16]).

    Uses a single fixed Hann-windowed DFT Conv1d filterbank (NO torch.fft / torch.stft / torch.quantile)
    so browser WASM ONNX Runtime has zero JS DSP bugs and 100% numerical parity with PyTorch.

    Output 86 channels at 100 Hz (hop=160, n_fft=400):
      - [0:80]  Normalized 80-bin Log-Mel spectrogram
      - [80]    Log-F0 proxy (Wiener-Khinchin lag correlation soft-argmax, v0.5 lf0 scale)
      - [81]    Delta Log-F0
      - [82]    Voicing probability proxy in [0, 1]
      - [83]    Normalized Log-RMS energy
      - [84]    Normalized Spectral Tilt (high mel - low mel)
      - [85]    Normalized High-Frequency Breathiness (> 3.5 kHz log energy ratio)
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        f_min: float = 40.0,
        f_max: float = 7600.0,
        f0_min: float = 75.0,
        f0_max: float = 500.0,
        n_f0_bins: int = 64,
    ) -> None:
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.n_bins = self.n_fft // 2 + 1  # 201
        self.n_f0_bins = int(n_f0_bins)

        # Fixed Hann-windowed DFT basis [2 * n_bins, 1, n_fft] (real cos stacked over imag -sin)
        window = torch.hann_window(self.n_fft, periodic=False, dtype=torch.float64)
        n = torch.arange(self.n_fft, dtype=torch.float64).unsqueeze(0)  # [1, n_fft]
        k = torch.arange(self.n_bins, dtype=torch.float64).unsqueeze(1)  # [n_bins, 1]
        angles = 2.0 * math.pi * k * n / float(self.n_fft)
        dft_cos = (torch.cos(angles) * window.unsqueeze(0)).to(torch.float32)  # [n_bins, n_fft]
        dft_sin = (-torch.sin(angles) * window.unsqueeze(0)).to(torch.float32)  # [n_bins, n_fft]
        dft_weight = torch.cat([dft_cos, dft_sin], dim=0).unsqueeze(1)  # [2*n_bins, 1, n_fft]
        self.register_buffer("dft_weight", dft_weight, persistent=True)

        # Slaney Mel filterbank [n_bins, 80]
        mel_fb = _build_mel_filterbank(self.sample_rate, self.n_fft, self.n_mels, f_min, f_max)
        self.register_buffer("mel_fb", mel_fb, persistent=True)

        # Wiener-Khinchin cosine lag matrix [n_bins, n_f0_bins] for ONNX-native F0 & voicing proxy
        log_f0_grid = torch.linspace(math.log(f0_min), math.log(f0_max), self.n_f0_bins, dtype=torch.float64)
        lags = float(self.sample_rate) / torch.exp(log_f0_grid)  # [n_f0_bins] in [32, 213]
        # Symmetric real IDFT weights: 1 for DC/Nyquist, 2 for interior bins
        bin_w = torch.full((self.n_bins, 1), 2.0, dtype=torch.float64)
        bin_w[0, 0] = 1.0
        bin_w[-1, 0] = 1.0
        ac_basis = torch.cos(2.0 * math.pi * k * lags.unsqueeze(0) / float(self.n_fft)) * bin_w
        self.register_buffer("ac_basis", ac_basis.to(torch.float32), persistent=True)  # [n_bins, n_f0_bins]
        self.register_buffer("ac0_weights", bin_w.squeeze(1).to(torch.float32).view(1, self.n_bins, 1), persistent=True)
        self.register_buffer("log_f0_grid", log_f0_grid.to(torch.float32).view(1, 1, self.n_f0_bins), persistent=True)

        # Spectral centroid bin index [1, 80, 1] and high-freq mask (> 3500 Hz) [1, n_bins, 1]
        self.register_buffer(
            "mel_bin_idx",
            torch.linspace(0.0, 1.0, self.n_mels, dtype=torch.float32).view(1, self.n_mels, 1),
            persistent=True,
        )
        freqs = torch.linspace(0.0, self.sample_rate / 2.0, self.n_bins, dtype=torch.float32)
        hf_mask = (freqs >= 3500.0).to(torch.float32).view(1, self.n_bins, 1)
        self.register_buffer("hf_mask", hf_mask, persistent=True)

    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # audio: [B, samples] float32 at 16 kHz
        x = audio.unsqueeze(1)  # [B, 1, N]
        spec = F.conv1d(x, self.dft_weight, stride=self.hop_length, padding=self.n_fft // 2)  # [B, 2*n_bins, T]
        real = spec[:, : self.n_bins, :]
        imag = spec[:, self.n_bins :, :]
        power = real * real + imag * imag  # [B, 201, T]

        # 1) 80 Log-Mel channels (utterance-normalized)
        mel = torch.matmul(power.transpose(1, 2), self.mel_fb).transpose(1, 2)  # [B, 80, T]
        log_mel = torch.log(torch.clamp(mel, min=1e-5))
        mel_mean = log_mel.mean(dim=(1, 2), keepdim=True)
        mel_std = torch.sqrt(((log_mel - mel_mean) ** 2).mean(dim=(1, 2), keepdim=True) + 1e-6)
        norm_mel = (log_mel - mel_mean) / mel_std  # [B, 80, T]

        # 2) RMS energy channel
        tot_power = (power * self.ac0_weights).sum(dim=1, keepdim=True)  # [B, 1, T]
        rms = torch.sqrt(tot_power / float(self.n_fft * self.n_fft) + 1e-8)
        log_rms = torch.log(rms + 1e-5)  # [B, 1, T]
        rms_mean = log_rms.mean(dim=-1, keepdim=True)
        rms_std = torch.sqrt(((log_rms - rms_mean) ** 2).mean(dim=-1, keepdim=True) + 1e-6)
        rms_feat = (log_rms - rms_mean) / rms_std  # [B, 1, T]

        # 3) Wiener-Khinchin autocorrelation -> F0 proxy + Voicing proxy
        ac_lags = torch.matmul(power.transpose(1, 2), self.ac_basis)  # [B, T, n_f0_bins]
        norm_ac = ac_lags / torch.clamp(tot_power.transpose(1, 2), min=1e-6)  # [B, T, n_f0_bins]
        peak_ac = norm_ac.max(dim=-1).values.unsqueeze(1)  # [B, 1, T]
        ac_prob = F.softmax(norm_ac * 18.0, dim=-1)  # [B, T, n_f0_bins]
        log_f0 = (ac_prob * self.log_f0_grid).sum(dim=-1).unsqueeze(1)  # [B, 1, T]

        voicing_proxy = torch.sigmoid((peak_ac - 0.25) * 10.0) * torch.sigmoid((log_rms - (rms_mean - 0.5)) * 4.0)
        lf0_norm = (log_f0 - 4.95303) / 0.32925
        lf0_feat = lf0_norm * voicing_proxy  # [B, 1, T]

        # 4) Delta Log-F0
        delta_lf0 = F.pad(lf0_feat[:, :, 1:] - lf0_feat[:, :, :-1], (1, 0))  # [B, 1, T]

        # 5) Spectral Tilt (high mel - low mel)
        tilt = log_mel[:, 50:, :].mean(dim=1, keepdim=True) - log_mel[:, :20, :].mean(dim=1, keepdim=True)
        tilt_mean = tilt.mean(dim=-1, keepdim=True)
        tilt_std = torch.sqrt(((tilt - tilt_mean) ** 2).mean(dim=-1, keepdim=True) + 1e-6)
        tilt_feat = (tilt - tilt_mean) / tilt_std  # [B, 1, T]

        # 6) High-Frequency Breathiness (> 3.5 kHz log energy ratio)
        hf_power = (power * self.hf_mask).sum(dim=1, keepdim=True)
        breath = torch.log(hf_power + 1e-6) - torch.log(tot_power + 1e-6)
        breath_mean = breath.mean(dim=-1, keepdim=True)
        breath_std = torch.sqrt(((breath - breath_mean) ** 2).mean(dim=-1, keepdim=True) + 1e-6)
        breath_feat = (breath - breath_mean) / breath_std  # [B, 1, T]

        feats = torch.cat(
            [norm_mel, lf0_feat, delta_lf0, voicing_proxy, rms_feat, tilt_feat, breath_feat],
            dim=1,
        )  # [B, 86, T]

        # Utterance-level 16-d raw_prosody statistics (100% vectorized, ONNX opset-17 safe)
        v_w = voicing_proxy / (voicing_proxy.sum(dim=-1, keepdim=True) + 1e-5)  # [B, 1, T]
        f0_m = (lf0_norm * v_w).sum(dim=-1)  # [B, 1]
        f0_s = torch.sqrt((((lf0_norm - f0_m.unsqueeze(-1)) ** 2) * v_w).sum(dim=-1) + 1e-6)  # [B, 1]

        # Smooth lower / upper tail means as ONNX-native p10 / p90 proxies
        w_lo = v_w * torch.sigmoid(-(lf0_norm - f0_m.unsqueeze(-1)) * 4.0)
        w_hi = v_w * torch.sigmoid((lf0_norm - f0_m.unsqueeze(-1)) * 4.0)
        f0_p10 = (lf0_norm * w_lo).sum(dim=-1) / (w_lo.sum(dim=-1) + 1e-5)
        f0_p90 = (lf0_norm * w_hi).sum(dim=-1) / (w_hi.sum(dim=-1) + 1e-5)
        f0_p50 = 0.5 * (f0_p10 + f0_p90)
        f0_rng = f0_p90 - f0_p10
        f0_d_std = torch.sqrt(
            ((delta_lf0 - delta_lf0.mean(dim=-1, keepdim=True)) ** 2).mean(dim=-1) + 1e-6
        )
        v_ratio = voicing_proxy.mean(dim=-1)

        e_m = rms_mean.squeeze(-1)  # [B, 1]
        e_s = rms_std.squeeze(-1)  # [B, 1]
        ew_lo = torch.sigmoid(-(log_rms - rms_mean) * 4.0)
        ew_hi = torch.sigmoid((log_rms - rms_mean) * 4.0)
        e_lo = (log_rms * ew_lo).sum(dim=-1) / (ew_lo.sum(dim=-1) + 1e-5)
        e_hi = (log_rms * ew_hi).sum(dim=-1) / (ew_hi.sum(dim=-1) + 1e-5)
        e_rng = e_hi - e_lo
        act_ratio = torch.sigmoid((log_rms - (rms_mean - 0.5 * rms_std)) * 4.0).mean(dim=-1)

        mel_prob = F.softmax(log_mel, dim=1)
        centroid = (mel_prob * self.mel_bin_idx).sum(dim=1, keepdim=True).mean(dim=-1)
        tilt_m = tilt_mean.squeeze(-1)
        breath_m = breath_mean.squeeze(-1)
        mel_diff = norm_mel[:, :, 1:] - norm_mel[:, :, :-1]
        flux_m = torch.sqrt((mel_diff * mel_diff).mean(dim=1, keepdim=True) + 1e-8).mean(dim=-1)

        raw_prosody = torch.cat(
            [
                f0_m,
                f0_s,
                f0_p10,
                f0_p50,
                f0_p90,
                f0_rng,
                f0_d_std,
                v_ratio,
                e_m,
                e_s,
                e_rng,
                act_ratio,
                centroid,
                tilt_m,
                breath_m,
                flux_m,
            ],
            dim=-1,
        )  # [B, 16]
        return feats, raw_prosody


class _ConvNeXtSE1DBlock(nn.Module):
    """Multi-scale 1D ConvNeXt block with Linear pointwise MLPs (0 ConvInteger) and Squeeze-Excitation."""

    def __init__(
        self,
        dim: int,
        mlp_dim: int,
        kernel_size: int = 7,
        dilation: int = 1,
        se_reduction: int = 4,
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.dwconv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=dim,
        )
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, mlp_dim)
        self.pw2 = nn.Linear(mlp_dim, dim)
        se_hidden = max(16, dim // se_reduction)
        self.se = nn.Sequential(
            nn.Linear(dim, se_hidden),
            nn.SiLU(),
            nn.Linear(se_hidden, dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.pw2(F.gelu(self.pw1(self.norm(h))))
        gate = self.se(h.mean(dim=1, keepdim=True))
        return x + h * gate


class _StylePerceiverLayer(nn.Module):
    """One Perceiver cross-attention + FFN layer over frame-level features."""

    def __init__(self, dim: int, mlp_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(dim)
        self.cross_attn = _MultiHeadAttention(dim, dim, num_heads=num_heads)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, dim),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        q = q + self.cross_attn(self.q_norm(q), kv)
        q = q + self.ffn(self.ffn_norm(q))
        return q


class FullVoiceCloner(nn.Module):
    """Arm B v2: 86-ch Multi-Scale ConvNeXt-SE + MFA + 3-Branch Disentangled Voice Cloner (~1.97M params).

    Architecture:
      - Input stem: Linear(86 -> 192) + LayerNorm + SiLU
      - 4x Multi-Scale ConvNeXt-SE 1D blocks (dilations 1, 2, 4, 8; C=192; 0 ConvInteger)
      - MFA Concat: concat all 4 block outputs (768 -> 256 Linear + SiLU + LayerNorm)
      - Branch 1 (Global Timbre): Multi-Head Attentive Stats Pooling -> film_pack [B, 2786]
      - Branch 2 (Way-of-Speaking): 2-layer 8-Query Style Perceiver Cross-Attn -> style_tokens [B, 8, 192]
      - Branch 3 (Physics Anchor): prosody_head -> prosody_stats [B, 16]
      - Branch 4 (Speaker ID): L2-normalized spk_id [B, 192] for alkove-timbre-1 distillation
    """

    def __init__(
        self,
        in_dim: int = 86,
        backbone_dim: int = 192,
        backbone_mlp_dim: int = 320,
        mfa_dim: int = 256,
        style_dim: int = STYLE_TOKENS_SHAPE[1],
        style_mlp_dim: int = 320,
        num_style_tokens: int = STYLE_TOKENS_SHAPE[0],
        num_heads: int = 4,
        film_bottleneck: int = 112,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.backbone_dim = int(backbone_dim)
        self.mfa_dim = int(mfa_dim)
        self.style_dim = int(style_dim)
        self.num_style_tokens = int(num_style_tokens)

        self.stem = nn.Linear(self.in_dim, self.backbone_dim)
        self.stem_norm = nn.LayerNorm(self.backbone_dim)

        dilations = (1, 2, 4, 8)
        self.blocks = nn.ModuleList(
            [
                _ConvNeXtSE1DBlock(
                    self.backbone_dim,
                    mlp_dim=backbone_mlp_dim,
                    kernel_size=7,
                    dilation=d,
                    se_reduction=4,
                )
                for d in dilations
            ]
        )

        # Multi-layer Feature Aggregation (4 * 192 = 768 -> 256)
        self.mfa_proj = nn.Linear(len(dilations) * self.backbone_dim, self.mfa_dim)
        self.mfa_norm = nn.LayerNorm(self.mfa_dim)

        # Branch 1: Global Timbre (MH-ASP -> film_pack [B, 2786])
        self.asp = _MultiHeadAttentiveStatsPool(self.mfa_dim, num_heads=num_heads, attn_hidden=128)
        self.timbre_proj = nn.Sequential(
            nn.Linear(2 * self.mfa_dim, self.mfa_dim),
            nn.LayerNorm(self.mfa_dim),
            nn.SiLU(),
        )
        self.film_bottleneck = nn.Sequential(
            nn.Linear(self.mfa_dim, film_bottleneck),
            nn.SiLU(),
        )
        self.film_head = nn.Linear(film_bottleneck, FILM_PACK_DIM)

        # Branch 2: Way-of-Speaking (2-layer 8-Query Style Perceiver Cross-Attention)
        self.style_queries = nn.Parameter(torch.randn(1, self.num_style_tokens, self.style_dim) * 0.02)
        self.style_kv_proj = nn.Linear(self.mfa_dim, self.style_dim)
        self.style_kv_norm = nn.LayerNorm(self.style_dim)
        self.style_layers = nn.ModuleList(
            [
                _StylePerceiverLayer(self.style_dim, mlp_dim=style_mlp_dim, num_heads=num_heads),
                _StylePerceiverLayer(self.style_dim, mlp_dim=style_mlp_dim, num_heads=num_heads),
            ]
        )
        self.style_out_norm = nn.LayerNorm(self.style_dim)

        # Branch 3: Physics Anchor -> prosody_stats [B, 16]
        self.prosody_head = nn.Sequential(
            nn.Linear(self.mfa_dim + self.style_dim, 64),
            nn.SiLU(),
            nn.Linear(64, PROSODY_DIM),
        )

        # Branch 4: Speaker ID (L2-normalized [B, 192] for alkove-timbre-1 distillation)
        self.spk_head = nn.Linear(self.mfa_dim, SPK_ID_DIM)

    def forward(self, mel_f0: torch.Tensor) -> ClonerOutput:
        # mel_f0: [B, 86, T]
        bsz = mel_f0.shape[0]
        x = F.silu(self.stem_norm(self.stem(mel_f0.transpose(1, 2))))  # [B, T, 192]

        block_outs: list[torch.Tensor] = []
        for blk in self.blocks:
            x = blk(x)
            block_outs.append(x)

        mfa = self.mfa_norm(F.silu(self.mfa_proj(torch.cat(block_outs, dim=-1))))  # [B, T, 256]

        # Branch 1: Global Timbre -> film_pack
        timbre_emb = self.timbre_proj(self.asp(mfa))  # [B, 256]
        film_pack = self.film_head(self.film_bottleneck(timbre_emb))  # [B, 2786]

        # Branch 2: 2-layer 8-Query Style Perceiver -> style_tokens
        kv = self.style_kv_norm(self.style_kv_proj(mfa))  # [B, T, 192]
        q = self.style_queries.expand(bsz, -1, -1)  # [B, 8, 192]
        for layer in self.style_layers:
            q = layer(q, kv)
        style_tokens = self.style_out_norm(q)  # [B, 8, 192]

        # Branch 3: Physics Anchor -> prosody_stats
        prosody_stats = self.prosody_head(torch.cat([timbre_emb, style_tokens.mean(dim=1)], dim=-1))

        # Branch 4: Speaker ID -> L2-normalized [B, 192]
        spk_id = F.normalize(self.spk_head(timbre_emb), dim=-1, eps=1e-6)

        return ClonerOutput(
            film_pack=film_pack,
            style_tokens=style_tokens,
            prosody_stats=prosody_stats,
            spk_id=spk_id,
        )


class EndToEndVoiceCloner(nn.Module):
    """End-to-end ONNX opset-17 cloner: raw 16 kHz audio [B, samples] -> ClonerOutput.

    Wraps `PhysicsFrontEnd86` + `FullVoiceCloner` into a single ONNX graph so browser WASM
    can feed raw 16 kHz PCM float32 audio directly with zero JS DSP code.
    """

    INPUT_NAMES: tuple[str, ...] = ("audio",)
    OUTPUT_NAMES: tuple[str, ...] = ("film_pack", "style_tokens", "prosody_stats", "spk_id")

    def __init__(
        self,
        cloner: FullVoiceCloner | None = None,
        frontend: PhysicsFrontEnd86 | None = None,
    ) -> None:
        super().__init__()
        self.frontend = frontend if frontend is not None else PhysicsFrontEnd86()
        self.cloner = cloner if cloner is not None else FullVoiceCloner()

    def forward(self, audio: torch.Tensor) -> ClonerOutput:
        feats, _raw_prosody = self.frontend(audio)
        return self.cloner(feats)


__all__ = [
    "MelF0FeatureExtractor",
    "PhysicsFrontEnd86",
    "ClonerOutput",
    "AlkoveHybridCloner",
    "CustomConvNeXtCloner",
    "FullVoiceCloner",
    "EndToEndVoiceCloner",
    "FrozenV05FiLMBridge",
]
