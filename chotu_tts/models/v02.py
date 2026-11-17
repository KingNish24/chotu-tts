"""Chotu TTS v0.2 Architecture: Hybrid DSP v2.5-fast + 8-Voice Looped XSA-SWA Predictor.

- Predictor: d_enc=96 (W=24), d_dec=128 (W=32, dec_kv [4,2,1,4,32,32]), voice_dim=224 (896 B)
- Vocoder: 80 Hz hop_out=300, win_out=600, n_fft=1024 (ola_tail=300), O(1) Geometric BLIT +
  pre-folded [36, 513] minimum-phase + radix-32 1024-pt Cooley-Tukey RFFT/IRFFT.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chotu_tts.core.dsp import (
    BLK_DILATIONS,
    FS,
    HOP_80HZ,
    LATENT_DIM,
    N_BAP,
    N_BINS_1024,
    N_FFT_1024,
    N_MCEP,
    N_POS_FEAT,
    RADIX_32,
    CausalConvNeXt1dBlock,
    make_bap_matrix,
    make_cola_sqrt_window,
    make_mel_basis,
    make_phi_min_36,
    make_radix32_tables,
)
from chotu_tts.core.xsa import ChannelNorm1d, LoopedXSASWABlock

WIN_OUT_V02 = 600
OLA_TAIL_V02 = WIN_OUT_V02 - HOP_80HZ  # 300


@dataclass
class ChotuV02Config:
    """Configuration for Chotu TTS v0.2 (Hybrid DSP v2.5-fast, 8 voices, 0.91 MB INT8)."""

    vocab_size: int = 179
    pad_id: int = 178
    num_speakers: int = 8
    voice_dim: int = 224  # 96 enc + 128 dec (896 B float32)
    enc_dim: int = 96
    enc_heads: int = 4
    enc_loops: int = 4
    enc_window: int = 24
    enc_lookahead: int = 2
    dec_dim: int = 128
    dec_heads: int = 4
    dec_loops: int = 4
    dec_window: int = 32
    dec_lookahead: int = 2
    voc_dim: int = 120
    voc_mid_dim: int = 240
    lookahead: int = 1
    n_mcep: int = N_MCEP
    n_bap: int = N_BAP
    n_latent: int = LATENT_DIM
    noise_bank_len: int = 8192


class ChotuV02Predictor(nn.Module):
    """8-Voice Looped XSA-SWA Predictor (d_enc=96, d_dec=128, W=32, voice_table [8, 224])."""

    def __init__(self, config: ChotuV02Config | None = None) -> None:
        super().__init__()
        cfg = config or ChotuV02Config()
        self.config = cfg
        self.vocab_size = cfg.vocab_size
        self.pad_id = cfg.pad_id
        self.num_speakers = cfg.num_speakers
        self.voice_dim = cfg.voice_dim
        self.enc_dim = cfg.enc_dim
        self.dec_dim = cfg.dec_dim
        self.n_mcep = cfg.n_mcep
        self.n_bap = cfg.n_bap
        self.n_latent = cfg.n_latent

        self.voice_table = nn.Parameter(torch.randn(cfg.num_speakers, cfg.voice_dim) * 0.05)
        self.emb = nn.Embedding(cfg.vocab_size, cfg.enc_dim)
        self.encoder = LoopedXSASWABlock(
            dim=cfg.enc_dim,
            num_heads=cfg.enc_heads,
            num_loops=cfg.enc_loops,
            window=cfg.enc_window,
            lookahead=cfg.enc_lookahead,
            ffn_mult=2,
        )
        self.dur_head = nn.Sequential(
            nn.Linear(cfg.enc_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.dec_in = nn.Linear(cfg.enc_dim + N_POS_FEAT, cfg.dec_dim)
        self.decoder = LoopedXSASWABlock(
            dim=cfg.dec_dim,
            num_heads=cfg.dec_heads,
            num_loops=cfg.dec_loops,
            window=cfg.dec_window,
            lookahead=cfg.dec_lookahead,
            ffn_mult=2,
        )
        self.out_head = nn.Linear(cfg.dec_dim, 2 + cfg.n_mcep + cfg.n_bap + cfg.n_latent)

        self.register_buffer("lf0_mean", torch.tensor(4.95, dtype=torch.float32))
        self.register_buffer("lf0_std", torch.tensor(0.40, dtype=torch.float32))
        self.register_buffer("mcep_mean", torch.zeros(cfg.n_mcep, dtype=torch.float32))
        self.register_buffer("mcep_std", torch.ones(cfg.n_mcep, dtype=torch.float32))

    def _split_outputs(
        self, out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        log_f0 = out[:, :, 0] * self.lf0_std + self.lf0_mean
        v_logit = out[:, :, 1]
        mcep = out[:, :, 2 : 2 + self.n_mcep] * self.mcep_std + self.mcep_mean
        bap = 0.03 + 0.97 * torch.sigmoid(out[:, :, 2 + self.n_mcep : 2 + self.n_mcep + self.n_bap])
        latent = out[:, :, 2 + self.n_mcep + self.n_bap :]
        return log_f0, v_logit, mcep, bap, latent

    @staticmethod
    def build_expansion_single(
        enc_1: torch.Tensor, durs_1: torch.Tensor, frame_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        durs_i = torch.clamp(durs_1.long(), min=1)
        t_len = int(durs_i.sum().item())
        device = enc_1.device
        idx = torch.repeat_interleave(torch.arange(durs_i.shape[0], device=device), durs_i)
        exp_enc = enc_1[:, idx, :]
        starts = torch.cumsum(durs_i, dim=0) - durs_i
        j_within = torch.arange(t_len, device=device, dtype=torch.float32) - starts[idx].float()
        dur_f = durs_i[idx].float()
        frac = torch.where(
            dur_f > 1.0, j_within / torch.clamp(dur_f - 1.0, min=1.0), torch.full_like(dur_f, 0.5)
        )
        pos_start = torch.clamp(j_within, max=10.0) / 10.0
        pos_end = torch.clamp(dur_f - 1.0 - j_within, max=10.0) / 10.0
        log_dur = torch.log(dur_f)
        t_abs = torch.arange(t_len, device=device, dtype=torch.float32) + float(frame_offset)
        stream_pos = torch.tanh(t_abs / 150.0)
        pos_feats = torch.stack(
            [frac, frac * frac, pos_start, pos_end, log_dur, stream_pos], dim=-1
        ).unsqueeze(0)
        return exp_enc, pos_feats

    def encode_phonemes(
        self, phoneme_ids: torch.Tensor, voice_vec: torch.Tensor, p_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.emb(phoneme_ids) + voice_vec[:, : self.enc_dim].unsqueeze(1)
        enc = self.encoder(x, mask=p_mask)
        return enc, self.dur_head(enc).squeeze(-1)

    def decode_frames(
        self,
        exp_enc: torch.Tensor,
        pos_feats: torch.Tensor,
        voice_vec: torch.Tensor,
        f_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.dec_in(torch.cat([exp_enc, pos_feats], dim=-1)) + voice_vec[:, self.enc_dim :].unsqueeze(1)
        h = self.decoder(h, mask=f_mask)
        return self._split_outputs(self.out_head(h))


class ChotuV02Vocoder(nn.Module):
    """Chotu v0.2 Hybrid DSP Vocoder (n_fft=1024, win=600, hop_out=300, O(1) BLIT + [36, 513] min-phase)."""

    def __init__(
        self,
        dim: int = 120,
        mid_dim: int = 240,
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
        self.latent_dim = int(latent_dim)
        self.la = int(lookahead)
        self.stem_pad_left = 4 - self.la
        self.in_ch = 1 + 1 + N_MCEP + N_BAP + self.latent_dim
        self.silence_gate_thresh = float(silence_gate_thresh)
        self.silence_gate_slope = float(silence_gate_slope)

        self.stem = nn.Sequential(
            nn.Conv1d(self.in_ch, self.dim, kernel_size=5, padding=0),
            ChannelNorm1d(self.dim),
        )
        self.blocks = nn.ModuleList(
            [CausalConvNeXt1dBlock(self.dim, self.mid_dim, kernel_size=7, dilation=d) for d in BLK_DILATIONS]
        )
        self.out_norm = ChannelNorm1d(self.dim)
        self.head = nn.Conv1d(self.dim, N_BINS_1024 * 3, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        self.tilt_head = nn.Conv1d(self.dim, 1, kernel_size=1)
        nn.init.zeros_(self.tilt_head.weight)
        nn.init.zeros_(self.tilt_head.bias)

        f32_re, f32_im, tw_re, tw_im = make_radix32_tables(RADIX_32)
        phi_syn, _ = make_mel_basis(N_BINS_1024, N_MCEP, FS)
        phi_min_36 = make_phi_min_36(phi_syn, N_FFT_1024)
        bap_mat = make_bap_matrix(N_BINS_1024, FS)
        w_sqrt = make_cola_sqrt_window(WIN_OUT_V02, HOP_80HZ)

        self.register_buffer("f32_re", torch.from_numpy(f32_re))
        self.register_buffer("f32_im", torch.from_numpy(f32_im))
        self.register_buffer("tw_re", torch.from_numpy(tw_re))
        self.register_buffer("tw_im", torch.from_numpy(tw_im))
        self.register_buffer("phi_syn", torch.from_numpy(phi_syn))
        self.register_buffer("phi_min_36", torch.from_numpy(phi_min_36))
        self.register_buffer("bap_mat", torch.from_numpy(bap_mat))
        self.register_buffer("w_sqrt", torch.from_numpy(w_sqrt))
        self.register_buffer("conj_idx", torch.arange(N_BINS_1024 - 2, 0, -1, dtype=torch.long))
        self.min_phase_scale = nn.Parameter(torch.full((1, 1, N_BINS_1024), 0.5))

        rng = np.random.default_rng(seed)
        noise_bank = rng.standard_normal(noise_bank_len).astype(np.float32)
        noise_bank = noise_bank / (np.std(noise_bank) + 1e-8)
        self.register_buffer("noise_bank", torch.from_numpy(noise_bank))
        self.noise_bank_len = int(noise_bank_len)
        self.noise_max_start = self.noise_bank_len - WIN_OUT_V02
        self.noise_prime_stride = 4093
        self.register_buffer("win_offsets", torch.arange(WIN_OUT_V02, dtype=torch.long))
        self.register_buffer("win_n", torch.arange(WIN_OUT_V02, dtype=torch.float32).view(1, 1, WIN_OUT_V02))

    def _rfft_1024(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_batch = x.shape[0]
        x2 = x.reshape(n_batch, RADIX_32, RADIX_32).transpose(1, 2)
        s1_re = torch.matmul(x2, self.f32_re)
        s1_im = torch.matmul(x2, self.f32_im)
        t_re = (s1_re * self.tw_re - s1_im * self.tw_im).transpose(1, 2)
        t_im = (s1_re * self.tw_im + s1_im * self.tw_re).transpose(1, 2)
        o_re = torch.matmul(t_re, self.f32_re) - torch.matmul(t_im, self.f32_im)
        o_im = torch.matmul(t_re, self.f32_im) + torch.matmul(t_im, self.f32_re)
        return (
            o_re.transpose(1, 2).reshape(n_batch, N_FFT_1024)[:, :N_BINS_1024],
            o_im.transpose(1, 2).reshape(n_batch, N_FFT_1024)[:, :N_BINS_1024],
        )

    def _irfft_1024(self, y_re: torch.Tensor, y_im: torch.Tensor) -> torch.Tensor:
        n_batch = y_re.shape[0]
        full_re = torch.cat([y_re, y_re[:, self.conj_idx]], dim=1)
        full_im = torch.cat([y_im, -y_im[:, self.conj_idx]], dim=1)
        x_re = full_re.reshape(n_batch, RADIX_32, RADIX_32).transpose(1, 2)
        x_im = full_im.reshape(n_batch, RADIX_32, RADIX_32).transpose(1, 2)
        s1_re = torch.matmul(x_re, self.f32_re) + torch.matmul(x_im, self.f32_im)
        s1_im = torch.matmul(x_im, self.f32_re) - torch.matmul(x_re, self.f32_im)
        t_re = (s1_re * self.tw_re + s1_im * self.tw_im).transpose(1, 2)
        t_im = (s1_im * self.tw_re - s1_re * self.tw_im).transpose(1, 2)
        o_re = torch.matmul(t_re, self.f32_re) + torch.matmul(t_im, self.f32_im)
        return o_re.transpose(1, 2).reshape(n_batch, N_FFT_1024) * (1.0 / float(N_FFT_1024))

    def forward(
        self,
        log_f0: torch.Tensor,
        voicing: torch.Tensor,
        mcep: torch.Tensor,
        bap: torch.Tensor,
        latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, t_len = log_f0.shape
        if latent is None:
            latent = torch.zeros((bsz, t_len, self.latent_dim), device=log_f0.device, dtype=log_f0.dtype)
        v_c = torch.clamp(voicing, 0.0, 1.0)
        log_f0_80 = log_f0.repeat_interleave(2, dim=1)
        v_80 = v_c.repeat_interleave(2, dim=1)
        mcep_80 = mcep.repeat_interleave(2, dim=1)
        bap_80 = bap.repeat_interleave(2, dim=1)
        lat_80 = latent.repeat_interleave(2, dim=1)

        x_80 = torch.cat(
            [
                ((log_f0_80 - 5.2) * 2.5).unsqueeze(-1),
                v_80.unsqueeze(-1),
                mcep_80 * 0.25,
                bap_80,
                lat_80,
            ],
            dim=-1,
        ).transpose(1, 2)

        h_feat = self.stem[1](self.stem[0](F.pad(x_80, (self.stem_pad_left, self.la))))
        for blk in self.blocks:
            h_feat = blk(h_feat)

        t2_len = log_f0_80.shape[1]
        n_samples = t2_len * HOP_80HZ
        f0_80 = torch.exp(torch.clamp(log_f0_80, math.log(50.0), math.log(500.0)))
        two_pi = 2.0 * math.pi
        frame_dphi = (two_pi * HOP_80HZ / FS) * f0_80
        frame_dphi = frame_dphi - two_pi * torch.floor(frame_dphi / two_pi)
        p_init = torch.zeros((bsz, 1), device=log_f0.device, dtype=log_f0.dtype)
        phase_end = p_init + torch.cumsum(frame_dphi, dim=1)
        phase_start = torch.cat([p_init, phase_end[:, :-1]], dim=1)
        phase_start = phase_start - two_pi * torch.floor(phase_start / two_pi)

        omega = (two_pi / FS) * f0_80.unsqueeze(-1)
        theta = phase_start.unsqueeze(-1) + omega * self.win_n
        k_nyq = torch.clamp(torch.floor((0.45 * FS) / f0_80), min=1.0).unsqueeze(-1)

        h_norm = self.out_norm(h_feat)
        raw_r = self.tilt_head(h_norm).transpose(1, 2)
        r = 0.55 + 0.435 * torch.sigmoid(raw_r + 1.5)
        r2 = r * r
        rk = torch.pow(r, k_nyq)
        cos_t = torch.cos(theta)
        denom = 1.0 - 2.0 * r * cos_t + r2
        num = r * cos_t - r2 - (rk * r) * torch.cos((k_nyq + 1.0) * theta) + (rk * r2) * torch.cos(k_nyq * theta)
        rms = torch.sqrt(0.5 * r2 * (1.0 - rk * rk) / (1.0 - r2) + 1e-8)
        h_frames = ((num / denom) / rms) * (v_80.unsqueeze(-1) * self.w_sqrt.view(1, 1, WIN_OUT_V02))

        h_pad = F.pad(h_frames.reshape(bsz * t2_len, WIN_OUT_V02), (0, N_FFT_1024 - WIN_OUT_V02))
        xh_re, xh_im = self._rfft_1024(h_pad)
        xh_re = xh_re.reshape(bsz, t2_len, N_BINS_1024)
        xh_im = xh_im.reshape(bsz, t2_len, N_BINS_1024)

        t_idx = torch.arange(t2_len, device=log_f0.device, dtype=torch.long)
        n_starts = (t_idx * self.noise_prime_stride) % self.noise_max_start
        n_win = self.noise_bank[n_starts[:, None] + self.win_offsets[None, :]] * self.w_sqrt[None, :]
        xn_re, xn_im = self._rfft_1024(F.pad(n_win, (0, N_FFT_1024 - WIN_OUT_V02)))
        xn_re, xn_im = xn_re.unsqueeze(0), xn_im.unsqueeze(0)

        raw = self.head(h_norm).transpose(1, 2)
        g_re_d = raw[:, :, :N_BINS_1024]
        g_im_d = raw[:, :, N_BINS_1024 : 2 * N_BINS_1024]
        log_n_d = raw[:, :, 2 * N_BINS_1024 :]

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

        y_re = (xh_re * g_re - xh_im * g_im + xn_re * n_mag).reshape(bsz * t2_len, N_BINS_1024)
        y_im = (xh_re * g_im + xh_im * g_re + xn_im * n_mag).reshape(bsz * t2_len, N_BINS_1024)

        y_frames = self._irfft_1024(y_re, y_im)[:, :WIN_OUT_V02].reshape(bsz, t2_len, WIN_OUT_V02)
        y_frames = y_frames * self.w_sqrt.view(1, 1, WIN_OUT_V02)

        ola0 = torch.zeros((bsz, 1, OLA_TAIL_V02), device=log_f0.device, dtype=log_f0.dtype)
        prev_tails = torch.cat([ola0, y_frames[:, :-1, HOP_80HZ:]], dim=1)
        out = (y_frames[:, :, :HOP_80HZ] + prev_tails).reshape(bsz, n_samples)
        return torch.clamp(out, -0.99, 0.99)


class ChotuV02Model(nn.Module):
    """Unified Chotu TTS v0.2 model combining 8-voice predictor and hybrid DSP vocoder."""

    def __init__(self, config: ChotuV02Config | None = None) -> None:
        super().__init__()
        self.config = config or ChotuV02Config()
        self.predictor = ChotuV02Predictor(self.config)
        self.vocoder = ChotuV02Vocoder(
            dim=self.config.voc_dim,
            mid_dim=self.config.voc_mid_dim,
            latent_dim=self.config.n_latent,
            lookahead=self.config.lookahead,
            noise_bank_len=self.config.noise_bank_len,
        )

    def get_config(self) -> dict:
        return asdict(self.config)

    def forward(
        self,
        phoneme_ids: torch.Tensor,
        voice_vec: torch.Tensor | None = None,
        speaker_id: torch.Tensor | None = None,
        gt_durs: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Single-item or batch-1 end-to-end forward pass returning waveform and acoustic features."""
        bsz = phoneme_ids.shape[0]
        if voice_vec is None:
            if speaker_id is None:
                speaker_id = torch.zeros((bsz,), device=phoneme_ids.device, dtype=torch.long)
            voice_vec = self.predictor.voice_table[speaker_id.reshape(-1)]

        enc, log_dur = self.predictor.encode_phonemes(phoneme_ids, voice_vec)
        if gt_durs is None:
            durs = torch.clamp(torch.round(torch.exp(torch.clamp(log_dur[0], 0.0, 4.0))), min=1.0).long()
        else:
            durs = gt_durs[0].long() if gt_durs.ndim == 2 else gt_durs.long()

        exp_enc, pos_feats = self.predictor.build_expansion_single(enc[:1], durs)
        log_f0, v_logit, mcep, bap, latent = self.predictor.decode_frames(exp_enc, pos_feats, voice_vec[:1])
        log_f0_c = torch.clamp(log_f0, 3.85, 6.2)
        voicing = torch.sigmoid(v_logit)
        waveform = self.vocoder(log_f0_c, voicing, mcep, bap, latent)
        return {
            "waveform": waveform,
            "durs": durs,
            "log_f0": log_f0_c,
            "voicing": voicing,
            "mcep": mcep,
            "bap": bap,
            "latent": latent,
        }


__all__ = [
    "WIN_OUT_V02",
    "OLA_TAIL_V02",
    "ChotuV02Config",
    "ChotuV02Predictor",
    "ChotuV02Vocoder",
    "ChotuV02Model",
]
