"""Chotu TTS v0.1 Architecture (Paradee-derived Looped XSA-GQA Streaming Transformer)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from chotu_tts.core.xsa import ExclusiveSelfAttention, RMSNorm, SwiGLU


@dataclass
class ChotuV01Config:
    """Configuration for Paradee-derived Chotu TTS v0.1."""

    vocab_size: int = 178
    enc_dim: int = 224
    dec_dim: int = 256
    enc_ffn_dim: int = 512
    dec_ffn_dim: int = 512
    enc_loops: int = 4
    dec_loops: int = 4
    enc_window: int = 16
    enc_lookahead: int = 2
    dec_window: int = 64
    n_heads: int = 8
    n_kv_heads: int = 2
    n_harmonics: int = 32
    sample_rate: int = 24000
    hop: int = 300


class _ParadeeLoopedBlock(nn.Module):
    """Weight-tied K-loop XSA-GQA Transformer block with discrete per-loop embeddings."""

    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        num_kv_heads: int,
        num_loops: int,
        window: int,
        lookahead: int = 0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_loops = int(num_loops)
        self.loop_emb = nn.Parameter(torch.zeros(self.num_loops, 1, 1, self.dim))
        self.attn_scale = nn.Parameter(torch.ones(self.num_loops, 1, 1, self.dim) * 0.5)
        self.ffn_scale = nn.Parameter(torch.ones(self.num_loops, 1, 1, self.dim) * 0.5)
        self.norm1 = RMSNorm(self.dim)
        self.attn = ExclusiveSelfAttention(
            dim=self.dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            window=window,
            lookahead=lookahead,
            use_rope=False,
        )
        self.norm2 = RMSNorm(self.dim)
        self.ffn = SwiGLU(self.dim, hidden_dim=ffn_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = x
        for k in range(self.num_loops):
            h_in = self.norm1(h + self.loop_emb[k])
            h = h + self.attn_scale[k] * self.attn(h_in, mask=mask)
            h = h + self.ffn_scale[k] * self.ffn(self.norm2(h))
        return h


class ChotuV01Model(nn.Module):
    """Paradee-derived Chotu TTS v0.1 (single-speaker looped XSA-GQA + harmonic-noise synthesis)."""

    def __init__(self, config: ChotuV01Config | None = None) -> None:
        super().__init__()
        self.config = config or ChotuV01Config()
        cfg = self.config

        self.emb = nn.Embedding(cfg.vocab_size, cfg.enc_dim)
        self.encoder = _ParadeeLoopedBlock(
            dim=cfg.enc_dim,
            ffn_dim=cfg.enc_ffn_dim,
            num_heads=cfg.n_heads,
            num_kv_heads=cfg.n_kv_heads,
            num_loops=cfg.enc_loops,
            window=cfg.enc_window,
            lookahead=cfg.enc_lookahead,
        )
        self.dur_head = nn.Sequential(
            nn.Linear(cfg.enc_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

        # Expanded encoder + [frac, 1-frac, sin(pi*frac), cos(pi*frac)] ramp -> decoder
        self.dec_in = nn.Linear(cfg.enc_dim + 4, cfg.dec_dim)
        self.prosody_head = nn.Sequential(
            nn.Linear(cfg.dec_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 3),  # [log_f0, voiced_logit, loudness]
        )
        self.prosody_proj = nn.Linear(3, cfg.dec_dim)
        self.decoder = _ParadeeLoopedBlock(
            dim=cfg.dec_dim,
            ffn_dim=cfg.dec_ffn_dim,
            num_heads=cfg.n_heads,
            num_kv_heads=cfg.n_kv_heads,
            num_loops=cfg.dec_loops,
            window=cfg.dec_window,
            lookahead=0,
        )
        self.voc_norm = RMSNorm(cfg.dec_dim)
        self.harmonic_head = nn.Linear(cfg.dec_dim, cfg.n_harmonics)
        self.noise_head = nn.Linear(cfg.dec_dim, 1)

        k_idx = torch.arange(1, cfg.n_harmonics + 1, dtype=torch.float32).view(1, 1, 1, cfg.n_harmonics)
        self.register_buffer("harmonics_k", k_idx, persistent=False)
        n_hop = torch.arange(cfg.hop, dtype=torch.float32).view(1, 1, cfg.hop)
        self.register_buffer("hop_n", n_hop, persistent=False)

    def get_config(self) -> dict:
        return asdict(self.config)

    @staticmethod
    def _expand_batch(
        enc: torch.Tensor, durs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, _, dim = enc.shape
        device = enc.device
        durs_clamped = torch.clamp(durs.long(), min=1)
        t_max = int(durs_clamped.sum(dim=1).max().item())
        exp_enc = enc.new_zeros((bsz, t_max, dim))
        ramp = enc.new_zeros((bsz, t_max, 4))

        for b in range(bsz):
            d_b = durs_clamped[b]
            t_b = int(d_b.sum().item())
            idx = torch.repeat_interleave(torch.arange(d_b.shape[0], device=device), d_b)
            exp_enc[b, :t_b] = enc[b, idx]
            starts = torch.cumsum(d_b, dim=0) - d_b
            j = torch.arange(t_b, device=device, dtype=enc.dtype) - starts[idx].to(enc.dtype)
            dur_f = d_b[idx].to(enc.dtype)
            frac = torch.where(dur_f > 1.0, j / torch.clamp(dur_f - 1.0, min=1.0), torch.full_like(dur_f, 0.5))
            ramp[b, :t_b, 0] = frac
            ramp[b, :t_b, 1] = 1.0 - frac
            ramp[b, :t_b, 2] = torch.sin(math.pi * frac)
            ramp[b, :t_b, 3] = torch.cos(math.pi * frac)
        return exp_enc, ramp

    def _synthesize(
        self,
        h_dec: torch.Tensor,
        pitch_hz: torch.Tensor,
        voiced_prob: torch.Tensor,
        loudness: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.config
        bsz, t_len, _ = h_dec.shape
        h_n = self.voc_norm(h_dec)
        harm_amps = F.softplus(self.harmonic_head(h_n)) * 0.05  # [B, T, K]
        noise_amp = F.softplus(self.noise_head(h_n)) * 0.02  # [B, T, 1]

        two_pi = 2.0 * math.pi
        dphi = (two_pi * cfg.hop / cfg.sample_rate) * pitch_hz  # [B, T]
        phase_end = torch.cumsum(dphi, dim=1)
        phase_start = F.pad(phase_end[:, :-1], (1, 0))
        omega = (two_pi / cfg.sample_rate) * pitch_hz.unsqueeze(-1)  # [B, T, 1]
        theta = phase_start.unsqueeze(-1) + omega * self.hop_n  # [B, T, hop]

        nyq_mask = (pitch_hz.unsqueeze(-1).unsqueeze(-1) * self.harmonics_k) < (0.45 * cfg.sample_rate)
        harm_sig = torch.sin(theta.unsqueeze(-1) * self.harmonics_k) * nyq_mask.to(theta.dtype)
        harm_wav = (harm_sig * harm_amps.unsqueeze(2)).sum(dim=-1) * voiced_prob.unsqueeze(-1)

        noise_wav = torch.randn_like(harm_wav) * noise_amp
        wav = (harm_wav + noise_wav) * loudness.unsqueeze(-1)
        return torch.clamp(wav.reshape(bsz, t_len * cfg.hop), -0.99, 0.99)

    def forward(
        self,
        phoneme_ids: torch.Tensor,
        durations: torch.Tensor | None = None,
        p_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run full-sequence forward pass: [B, L] -> dict with waveform and prosody tensors."""
        ids = phoneme_ids.clamp(0, self.config.vocab_size - 1)
        enc = self.encoder(self.emb(ids), mask=p_mask)
        log_dur = self.dur_head(enc).squeeze(-1)

        if durations is None:
            durs = torch.clamp(torch.round(torch.exp(torch.clamp(log_dur, 0.0, 3.5))), min=1.0).long()
        else:
            durs = durations.long()

        exp_enc, ramp = self._expand_batch(enc, durs)
        h0 = self.dec_in(torch.cat([exp_enc, ramp], dim=-1))
        pros = self.prosody_head(h0)
        log_f0 = torch.clamp(pros[:, :, 0] * 0.35 + 5.1, math.log(50.0), math.log(500.0))
        pitch_hz = torch.exp(log_f0)
        voiced_logit = pros[:, :, 1]
        voiced_prob = torch.sigmoid(voiced_logit)
        loudness = torch.sigmoid(pros[:, :, 2])

        h_dec = self.decoder(h0 + self.prosody_proj(pros))
        waveform = self._synthesize(h_dec, pitch_hz, voiced_prob, loudness)
        return {
            "waveform": waveform,
            "durs": durs,
            "log_dur": log_dur,
            "pitch_hz": pitch_hz,
            "voiced_logit": voiced_logit,
            "loudness": loudness,
        }


__all__ = ["ChotuV01Config", "ChotuV01Model"]
