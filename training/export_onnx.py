"""Export Chotu-TTS v0.3 to true stateful streaming ONNX + external voices.

The exported graph mirrors the released HF streaming ONNX API:
  Inputs (12):
    phoneme_chunk [1, L] int64, voice_vec [1, 224] f32, commit_len [1] int64,
    enc_kv [4,2,1,4,60,24] f32, dec_kv [4,2,1,4,122,40] f32,
    enc_pos [1] int64, dec_pos [1] int64,
    stem_buf [1,88,3] f32, conv_buf [1,120,90] f32,
    phase_state [1] f32, ola_tail [1,212] f32, noise_pos [1] int64
  Outputs (10):
    audio_chunk [1, T_commit*300] f32,
    new_enc_kv, new_dec_kv, new_enc_pos, new_dec_pos,
    new_stem_buf, new_conv_buf, new_phase_state, new_ola_tail, new_noise_pos

Outputs per run:
  - <prefix>_fp32.onnx
  - <prefix>_int8.onnx
  - <prefix>_int8_min.onnx (< 1.00 MB)
  - voices/<voice>.bin (raw float32[224]) + voices/index.json
  - vocab.json
  - stream_export_summary.json

Usage:
    uv run python training/export_onnx.py
    uv run python training/export_onnx.py --ckpt runs/v03_s3/checkpoints/v03_s3_latest.pt --out-dir runs/export/v03

Requires the ``export`` extra (onnx, onnxruntime, torch, uccharan).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic

from chotu_tts.cli.hub import get_pt_model_path, get_vocab_path
from chotu_tts.cli.textnorm import text_to_phoneme_ids
from chotu_tts.models.v03 import ChotuV03Predictor, ChotuV03Vocoder
from chotu_tts.models.v03.predictor import apply_rope, exclusive_self_attention_proj
from chotu_tts.models.v03.vocoder import (
    BLK_PADS,
    CONV_BUF_LEN,
    FS,
    N_BINS,
    WIN_OUT,
)
from training.onnx_graph import (
    dedup_and_optimize_onnx,
    dedup_inits,
    find_fft_and_dsp_matmul_nodes,
)
from training.onnx_quant import minify_names, pack_inits_int8_and_fp16

torch.set_num_threads(2)

N_FFT_V03 = WIN_OUT  # 512 = 16 * 32
N_BINS_V03 = N_BINS  # 257

DEFAULT_OUT = Path("runs/export/chotu_v03_stream")

INPUT_NAMES = [
    "phoneme_chunk",
    "voice_vec",
    "commit_len",
    "enc_kv",
    "dec_kv",
    "enc_pos",
    "dec_pos",
    "stem_buf",
    "conv_buf",
    "phase_state",
    "ola_tail",
    "noise_pos",
]
OUTPUT_NAMES = [
    "audio_chunk",
    "new_enc_kv",
    "new_dec_kv",
    "new_enc_pos",
    "new_dec_pos",
    "new_stem_buf",
    "new_conv_buf",
    "new_phase_state",
    "new_ola_tail",
    "new_noise_pos",
]


def make_radix16x32_tables() -> tuple[np.ndarray, ...]:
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


def _looped_block_forward_step(
    blk: nn.Module,
    x_chunk: torch.Tensor,
    kv_cache: torch.Tensor,
    pos_offset: torch.Tensor,
    commit_len: torch.Tensor,
    film: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact streaming step for LoopedXSASWABlock (num_sinks=2, exact window+lookahead)."""
    bsz, chunk_len, _ = x_chunk.shape
    device = x_chunk.device

    pos_off_t = pos_offset.reshape(1).to(device=device, dtype=torch.int64)
    c_len_t = commit_len.reshape(1).to(device=device, dtype=torch.int64)
    c_end = c_len_t[0]

    chunk_pos = pos_off_t + torch.arange(chunk_len, device=device, dtype=torch.int64)
    cache_pos = pos_off_t - blk.window + torch.arange(blk.window, device=device, dtype=torch.int64)
    cos, sin = blk._rope_cos_sin(chunk_pos)

    q_pos = chunk_pos.unsqueeze(1)
    k_cache_pos = cache_pos.unsqueeze(0)
    k_chunk_pos = chunk_pos.unsqueeze(0)

    sink_valid = torch.ones((chunk_len, blk.num_sinks), device=device, dtype=torch.bool)
    cache_valid = (
        (k_cache_pos >= 0)
        & (k_cache_pos >= (q_pos - blk.window + 1))
        & (k_cache_pos <= (q_pos + blk.lookahead))
    )
    chunk_valid = (k_chunk_pos >= (q_pos - blk.window + 1)) & (
        k_chunk_pos <= (q_pos + blk.lookahead)
    )
    valid = torch.cat((sink_valid, cache_valid, chunk_valid), dim=1).unsqueeze(0).unsqueeze(0)

    neg_inf = torch.tensor(-1e9, device=device, dtype=x_chunk.dtype)
    zero = torch.tensor(0.0, device=device, dtype=x_chunk.dtype)
    attn_bias = torch.where(valid, zero, neg_inf)

    h = x_chunk
    new_cache_layers: list[torch.Tensor] = []

    for loop_idx in range(blk.num_loops):
        h_in = blk.norm1(h + blk.loop_emb[loop_idx])
        if film is not None:
            sc = film[:, loop_idx, 0].unsqueeze(1)
            sh = film[:, loop_idx, 1].unsqueeze(1)
            h_in = h_in * (1.0 + sc) + sh

        qkv = blk.qkv(h_in).view(bsz, chunk_len, 3, blk.num_heads, blk.head_dim)
        q = apply_rope(qkv[:, :, 0].transpose(1, 2), cos, sin)
        k = apply_rope(qkv[:, :, 1].transpose(1, 2), cos, sin)
        v = qkv[:, :, 2].transpose(1, 2)

        k_cache = kv_cache[loop_idx, 0]
        v_cache = kv_cache[loop_idx, 1]
        sk = blk.sink_k[loop_idx].expand(bsz, -1, -1, -1)
        sv = blk.sink_v[loop_idx].expand(bsz, -1, -1, -1)

        k_full = torch.cat((sk, k_cache, k), dim=2)
        v_full = torch.cat((sv, v_cache, v), dim=2)

        scores = torch.matmul(q, k_full.transpose(-2, -1)) * blk.scale
        attn = torch.softmax(scores + attn_bias, dim=-1)
        y = torch.matmul(attn, v_full)

        z = exclusive_self_attention_proj(y, v)
        z = z.transpose(1, 2).contiguous().view(bsz, chunk_len, blk.dim)
        h = h + blk.out_proj(z)
        h = h + blk.ffn(blk.norm2(h))

        k_new = torch.cat((k_cache, k[:, :, :c_end, :]), dim=2)[:, :, -blk.window :, :]
        v_new = torch.cat((v_cache, v[:, :, :c_end, :]), dim=2)[:, :, -blk.window :, :]
        new_cache_layers.append(torch.stack((k_new, v_new), dim=0))

    return h, torch.stack(new_cache_layers, dim=0), pos_off_t + c_len_t


class StreamingChotuV03TTS(nn.Module):
    """Unified 100% stateful streaming Chotu-TTS v0.3 (native 80 Hz, no voice_table inside)."""

    def __init__(
        self, pred: ChotuV03Predictor, voc: ChotuV03Vocoder, creak_frames: int = 32
    ) -> None:
        super().__init__()
        self.pred = pred.eval()
        self.voc = voc.eval()

        # Drop voice_table from the exported graph so voices live externally in voices/*.bin.
        if hasattr(self.pred, "voice_table"):
            delattr(self.pred, "voice_table")
        # Shorter creak bank keeps the streaming INT8-MIN model under 1.00 MB.
        if creak_frames > 0:
            self.voc.creak_re = self.voc.creak_re[:creak_frames].contiguous()
            self.voc.creak_im = self.voc.creak_im[:creak_frames].contiguous()

        f16_re, f16_im, f32_re, f32_im, tw_re, tw_im = make_radix16x32_tables()
        self.register_buffer("f16_re", torch.from_numpy(f16_re))
        self.register_buffer("f16_im", torch.from_numpy(f16_im))
        self.register_buffer("f32_re", torch.from_numpy(f32_re))
        self.register_buffer("f32_im", torch.from_numpy(f32_im))
        self.register_buffer("tw_re", torch.from_numpy(tw_re))
        self.register_buffer("tw_im", torch.from_numpy(tw_im))
        self.register_buffer("conj_idx", torch.arange(N_BINS_V03 - 2, 0, -1, dtype=torch.long))

    def init_states(self, batch_size: int = 1):
        p = self.pred
        v = self.voc
        enc_kv = torch.zeros(
            (p.enc_loops, 2, batch_size, p.enc_heads, p.enc_window, p.enc_dim // p.enc_heads),
            dtype=torch.float32,
        )
        dec_kv = torch.zeros(
            (p.dec_loops, 2, batch_size, p.dec_heads, p.dec_window, p.dec_dim // p.dec_heads),
            dtype=torch.float32,
        )
        enc_pos = torch.zeros((1,), dtype=torch.int64)
        dec_pos = torch.zeros((1,), dtype=torch.int64)
        stem_buf = torch.zeros((batch_size, v.in_dim, v.stem_pad_left), dtype=torch.float32)
        conv_buf = torch.zeros((batch_size, v.dim, CONV_BUF_LEN), dtype=torch.float32)
        phase_state = torch.zeros((batch_size,), dtype=torch.float32)
        ola_tail = torch.zeros((batch_size, v.ola_tail), dtype=torch.float32)
        noise_pos = torch.zeros((1,), dtype=torch.int64)
        return enc_kv, dec_kv, enc_pos, dec_pos, stem_buf, conv_buf, phase_state, ola_tail, noise_pos

    def _rfft_512(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_batch = x.shape[0]
        x_mat = x.reshape(n_batch, 16, 32).transpose(1, 2)
        u_re = torch.matmul(x_mat, self.f16_re)
        u_im = torch.matmul(x_mat, self.f16_im)
        v_re = u_re * self.tw_re - u_im * self.tw_im
        v_im = u_re * self.tw_im + u_im * self.tw_re
        y_re = (torch.matmul(self.f32_re, v_re) - torch.matmul(self.f32_im, v_im)).reshape(
            n_batch, N_FFT_V03
        )
        y_im = (torch.matmul(self.f32_im, v_re) + torch.matmul(self.f32_re, v_im)).reshape(
            n_batch, N_FFT_V03
        )
        return y_re[:, :N_BINS_V03], y_im[:, :N_BINS_V03]

    def _irfft_512(self, y_re: torch.Tensor, y_im: torch.Tensor) -> torch.Tensor:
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
        return out_re.reshape(n_batch, N_FFT_V03) * (1.0 / float(N_FFT_V03))

    def _vocoder_stream(
        self,
        log_f0_80: torch.Tensor,
        v_80: torch.Tensor,
        mcep_80: torch.Tensor,
        bap_80: torch.Tensor,
        lat_80: torch.Tensor,
        energy_80: torch.Tensor,
        dec_spk: torch.Tensor,
        stem_buf: torch.Tensor,
        conv_buf: torch.Tensor,
        phase_state: torch.Tensor,
        ola_tail: torch.Tensor,
        noise_pos: torch.Tensor,
        next_x80: torch.Tensor,
    ):
        voc = self.voc
        bsz = log_f0_80.shape[0]
        t_syn = log_f0_80.shape[1]
        v_c = torch.clamp(v_80, 0.0, 1.0)
        feat = torch.cat(
            [
                ((log_f0_80 - 5.2) * 2.5).unsqueeze(-1),
                v_c.unsqueeze(-1),
                mcep_80 * 0.25,
                bap_80,
                lat_80,
                energy_80.unsqueeze(-1),
            ],
            dim=-1,
        ).transpose(1, 2)  # [1, 88, t_syn]

        # Stem with la=1 lookahead halo + unfolded MatMul (fast INT8 MatMul).
        s_cat = torch.cat([stem_buf, feat, next_x80], dim=2)  # [1, 88, t_syn + 4]
        new_stem_buf = s_cat[:, :, -(voc.stem_pad_left + voc.la) : -voc.la]
        s_t = s_cat.transpose(1, 2)
        s_unfold = torch.cat(
            [s_t[:, 0:-4, :], s_t[:, 1:-3, :], s_t[:, 2:-2, :], s_t[:, 3:-1, :], s_t[:, 4:, :]],
            dim=2,
        )  # [1, t_syn, 440]
        w_stem = voc.stem[0].weight.permute(0, 2, 1).reshape(voc.dim, voc.in_dim * 5)
        h = voc.stem[1](F.linear(s_unfold, w_stem, voc.stem[0].bias).transpose(1, 2))

        film = voc.voc_film(dec_spk).view(bsz, len(voc.blocks), 2, voc.dim)
        new_bufs = []
        off = 0
        for bi, (blk, pad_l) in enumerate(zip(voc.blocks, BLK_PADS)):
            h, nb = blk.forward_stream(
                h,
                conv_buf[:, :, off : off + pad_l],
                film[:, bi, 0].unsqueeze(-1),
                film[:, bi, 1].unsqueeze(-1),
            )
            new_bufs.append(nb)
            off += pad_l
        new_conv_buf = torch.cat(new_bufs, dim=2)

        h_norm_t = voc.out_norm(h).transpose(1, 2)
        raw_r = voc.tilt_head(h_norm_t)
        h48 = F.gelu(voc.head0(h_norm_t))

        # Continuous phase across streaming chunks.
        n_samples = t_syn * voc.hop_out
        two_pi = 2.0 * math.pi
        f0_s = torch.exp(torch.clamp(log_f0_80, 3.85, 6.2))
        dphi = (two_pi / FS) * f0_s * voc.hop_out
        dphi = dphi - two_pi * torch.floor(dphi / two_pi)
        p_end = phase_state.unsqueeze(1) + torch.cumsum(dphi, dim=1)
        p_start = torch.cat([phase_state.unsqueeze(1), p_end[:, :-1]], dim=1)
        p_start = p_start - two_pi * torch.floor(p_start / two_pi)
        new_phase = p_end[:, -1] - two_pi * torch.floor(p_end[:, -1] / two_pi)

        omega = (two_pi / FS) * f0_s.unsqueeze(-1)
        theta = p_start.unsqueeze(-1) + omega * voc.win_n.view(1, 1, voc.win_out)
        k_nyq = torch.clamp(torch.floor((0.45 * FS) / f0_s), min=1.0).unsqueeze(-1)
        r = 0.55 + 0.435 * torch.sigmoid(raw_r + 1.5)
        r2 = r * r
        rk = torch.pow(r, k_nyq)
        cos_t = torch.cos(theta)
        num = (
            r * cos_t
            - r2
            - (rk * r) * torch.cos((k_nyq + 1.0) * theta)
            + (rk * r2) * torch.cos(k_nyq * theta)
        )
        denom = 1.0 - 2.0 * r * cos_t + r2
        rms = torch.sqrt(0.5 * r2 * (1.0 - rk * rk) / (1.0 - r2) + 1e-8)
        h_frames = ((num / denom) / rms) * (v_c.unsqueeze(-1) * voc.w_sqrt.view(1, 1, voc.win_out))

        xh_re_2d, xh_im_2d = self._rfft_512(h_frames.reshape(bsz * t_syn, voc.win_out))
        nb = voc.n_bins
        xh_re = xh_re_2d.reshape(bsz, t_syn, nb)
        xh_im = xh_im_2d.reshape(bsz, t_syn, nb)

        # Continuous noise/creak index across streaming chunks.
        base_idx = (noise_pos[0] + torch.arange(t_syn, device=log_f0_80.device, dtype=torch.long)) * 7
        idx = base_idx % 64
        c_idx = base_idx % 32
        new_noise_pos = noise_pos + torch.sum(
            torch.ones_like(log_f0_80[0], dtype=torch.int64)
        ).reshape(1)
        xn_re = voc.noise_re[idx].unsqueeze(0)
        xn_im = voc.noise_im[idx].unsqueeze(0)
        creak_g = 0.15 * torch.sigmoid(voc.creak_head(h48)) * v_c.unsqueeze(-1)
        xh_re = xh_re + creak_g * voc.creak_re[c_idx].unsqueeze(0)
        xh_im = xh_im + creak_g * voc.creak_im[c_idx].unsqueeze(0)

        raw = voc.head2(h48)
        g_re_d, g_im_d, log_n_d = raw[:, :, :nb], raw[:, :, nb : 2 * nb], raw[:, :, 2 * nb :]

        mcep_proj = torch.matmul(mcep_80, voc.phi_fused)
        log_env = torch.clamp(mcep_proj[:, :, :nb], -12.0, 6.0)
        phi_min = mcep_proj[:, :, nb:] * voc.min_phase_scale
        gate = torch.sigmoid((mcep_80[:, :, 0:1] - voc.silence_gate_thresh) * voc.silence_gate_slope)
        env_mag = torch.exp(log_env) * gate

        g_re = env_mag * (1.0 + g_re_d)
        g_im = env_mag * g_im_d
        cp, sp = torch.cos(phi_min), torch.sin(phi_min)
        g_re, g_im = g_re * cp - g_im * sp, g_re * sp + g_im * cp

        aper = torch.clamp(torch.matmul(bap_80, voc.bap_mat), 0.03, 1.0)
        n_mag = (
            env_mag
            * (1.0 - v_c.unsqueeze(-1) * (1.0 - aper))
            * torch.exp(torch.clamp(log_n_d, -4.0, 3.0))
        )

        y_re = xh_re * g_re - xh_im * g_im + xn_re * n_mag
        y_im = xh_re * g_im + xh_im * g_re + xn_im * n_mag

        y_frames = self._irfft_512(y_re.reshape(bsz * t_syn, nb), y_im.reshape(bsz * t_syn, nb)).reshape(
            bsz, t_syn, voc.win_out
        ) * voc.w_sqrt.view(1, 1, voc.win_out)

        # Continuous overlap-add tail across streaming chunks.
        prev_tails = torch.cat([ola_tail.unsqueeze(1), y_frames[:, :-1, voc.hop_out :]], dim=1)
        new_ola_tail = y_frames[:, -1, voc.hop_out :]
        out = torch.cat(
            [y_frames[:, :, : voc.ola_tail] + prev_tails, y_frames[:, :, voc.ola_tail : voc.hop_out]],
            dim=2,
        ).reshape(bsz, n_samples)
        return (
            torch.clamp(out, -0.99, 0.99),
            new_stem_buf,
            new_conv_buf,
            new_phase,
            new_ola_tail,
            new_noise_pos,
        )

    def forward(
        self,
        phoneme_chunk: torch.Tensor,
        voice_vec: torch.Tensor,
        commit_len: torch.Tensor,
        enc_kv: torch.Tensor,
        dec_kv: torch.Tensor,
        enc_pos: torch.Tensor,
        dec_pos: torch.Tensor,
        stem_buf: torch.Tensor,
        conv_buf: torch.Tensor,
        phase_state: torch.Tensor,
        ola_tail: torch.Tensor,
        noise_pos: torch.Tensor,
    ):
        p = self.pred
        ids = phoneme_chunk.to(torch.int64).clamp(0, p.pad_id)
        c_len = commit_len.reshape(1).to(torch.int64)
        enc_spk = voice_vec[:, : p.enc_dim].unsqueeze(1)  # [1, 1, 96]
        dec_spk = voice_vec[:, p.enc_dim :]  # [1, 128]

        # 1. Streaming phoneme encoder (W=60, LA=2, 2 sinks).
        x_enc = p.emb(ids) + enc_spk
        enc_chunk, new_enc_kv, new_enc_pos = _looped_block_forward_step(
            p.encoder, x_enc, enc_kv, enc_pos, commit_len=c_len, film=None
        )
        log_dur_chunk = p.dur_head(enc_chunk).squeeze(-1)

        # 2. Duration regulation (native 80 Hz, opset 17 safe).
        durs_all = torch.clamp(
            torch.round(torch.exp(torch.clamp(log_dur_chunk[0], 0.0, 4.5))), min=1.0
        ).to(torch.int64)
        ends = torch.cumsum(durs_all, dim=0)
        starts = ends - durs_all
        t_all = ends[-1]
        t_commit = ends[c_len[0] - 1]

        frame_idx = torch.arange(t_all, dtype=torch.int64, device=durs_all.device)
        phoneme_idx = torch.sum((frame_idx.unsqueeze(1) >= ends.unsqueeze(0)).to(torch.int64), dim=1)

        exp_enc = enc_chunk[:, phoneme_idx, :]
        dur_f = durs_all[phoneme_idx].to(torch.float32)
        j_within = (frame_idx - starts[phoneme_idx]).to(torch.float32)

        frac = torch.where(
            dur_f > 1.0,
            j_within / torch.clamp(dur_f - 1.0, min=1.0),
            torch.full_like(dur_f, 0.5),
        )
        pos_start = torch.clamp(j_within, max=10.0) / 10.0
        pos_end = torch.clamp(dur_f - 1.0 - j_within, max=10.0) / 10.0
        log_dur = torch.log(dur_f)
        t_abs = frame_idx.to(torch.float32) + dec_pos[0].to(torch.float32)
        stream_pos = torch.tanh(t_abs / 300.0)  # Native 80 Hz scale.
        pos_feats = torch.stack([frac, frac * frac, pos_start, pos_end, log_dur, stream_pos], dim=-1).unsqueeze(0)

        # 3. Streaming frame decoder (native 80 Hz, W=122, LA=4, 2 sinks, per-loop FiLM).
        dec_commit_len = t_commit.reshape(1)
        dec_film = p.dec_film(dec_spk).view(1, p.dec_loops, 2, p.dec_dim)
        h_dec = p.dec_in(torch.cat([exp_enc, pos_feats], dim=-1)) + p.dec_spk_proj(dec_spk).unsqueeze(1)
        h_dec, new_dec_kv, new_dec_pos = _looped_block_forward_step(
            p.decoder, h_dec, dec_kv, dec_pos, commit_len=dec_commit_len, film=dec_film
        )
        out = p.out_head(h_dec)
        log_f0_all = torch.clamp(out[:, :, 0] * p.lf0_std + p.lf0_mean, 3.85, 6.2)
        voicing_all = torch.sigmoid(out[:, :, 1])
        mcep_all = out[:, :, 2 : 2 + p.n_mcep] * p.mcep_std + p.mcep_mean
        bap_all = 0.03 + 0.97 * torch.sigmoid(out[:, :, 2 + p.n_mcep : 2 + p.n_mcep + p.n_bap])
        latent_all = out[:, :, 2 + p.n_mcep + p.n_bap : 2 + p.n_mcep + p.n_bap + p.n_latent]
        energy_all = out[:, :, -1]

        # Build la=1 lookahead halo [1, 88, 1] at frame T_commit.
        feat_80_all = torch.cat(
            [
                ((log_f0_all - 5.2) * 2.5).unsqueeze(-1),
                torch.clamp(voicing_all, 0.0, 1.0).unsqueeze(-1),
                mcep_all * 0.25,
                bap_all,
                latent_all,
                energy_all.unsqueeze(-1),
            ],
            dim=-1,
        ).transpose(1, 2)
        feat_80_pad = F.pad(feat_80_all, (0, 1), mode="constant", value=0.0)
        next_x80 = feat_80_pad[:, :, t_commit : t_commit + 1]

        # 4. Streaming 80 Hz vocoder.
        (
            audio_chunk,
            new_stem_buf,
            new_conv_buf,
            new_phase,
            new_ola_tail,
            new_noise_pos,
        ) = self._vocoder_stream(
            log_f0_all[:, :t_commit],
            voicing_all[:, :t_commit],
            mcep_all[:, :t_commit, :],
            bap_all[:, :t_commit, :],
            latent_all[:, :t_commit, :],
            energy_all[:, :t_commit],
            dec_spk,
            stem_buf,
            conv_buf,
            phase_state,
            ola_tail,
            noise_pos,
            next_x80,
        )
        return (
            audio_chunk,
            new_enc_kv,
            new_dec_kv,
            new_enc_pos,
            new_dec_pos,
            new_stem_buf,
            new_conv_buf,
            new_phase,
            new_ola_tail,
            new_noise_pos,
        )


def run_ort_stream(
    onnx_path: Path,
    toks: list[int],
    voice_vec: np.ndarray,
    chunk_size: int = 8,
    lookahead: int = 8,
    threads: int = 2,
) -> tuple[np.ndarray, float, float, float]:
    """Run chunk-by-chunk stateful streaming through ORT.

    Returns ``(audio, ttfa_ms, total_ms, max_boundary_jump)``.
    """
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    fixed = {"phoneme_chunk", "voice_vec", "commit_len"}

    def _zero_states() -> dict[str, np.ndarray]:
        states: dict[str, np.ndarray] = {}
        for inp in sess.get_inputs():
            if inp.name in fixed:
                continue
            shape = [d if isinstance(d, int) else 1 for d in inp.shape]
            dtype = np.int64 if "int64" in inp.type else np.float32
            states[inp.name] = np.zeros(shape, dtype=dtype)
        return states

    def _run_once():
        states = _zero_states()
        chunks = []
        ttfa_ms = 0.0
        t0 = time.perf_counter()
        n = len(toks)
        pos = 0
        while pos < n:
            c_len = min(chunk_size, n - pos)
            win = toks[pos : min(n, pos + c_len + lookahead)]
            feed = {
                "phoneme_chunk": np.array([win], dtype=np.int64),
                "voice_vec": voice_vec.reshape(1, -1).astype(np.float32),
                "commit_len": np.array([c_len], dtype=np.int64),
                **states,
            }
            outs = sess.run(OUTPUT_NAMES, feed)
            if pos == 0:
                ttfa_ms = (time.perf_counter() - t0) * 1000.0
            new_states = dict(zip(OUTPUT_NAMES[1:], outs[1:]))
            states = {k: new_states.get(f"new_{k}", v) for k, v in states.items()}
            chunks.append(outs[0].squeeze(0))
            pos += c_len
        tot_ms = (time.perf_counter() - t0) * 1000.0
        return chunks, ttfa_ms, tot_ms

    _ = _run_once()  # warmup
    chunks, ttfa_ms, tot_ms = _run_once()
    max_jump = 0.0
    for i in range(len(chunks) - 1):
        if len(chunks[i]) > 0 and len(chunks[i + 1]) > 0:
            max_jump = max(max_jump, float(abs(chunks[i][-1] - chunks[i + 1][0])))
    return np.concatenate(chunks, axis=0), ttfa_ms, tot_ms, max_jump


def _load_checkpoint(ck_path: Path) -> tuple[ChotuV03Predictor, ChotuV03Vocoder, list[str], np.ndarray]:
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    pred_cfg = ck.get("predictor_config") or ck.get("model_config") or {}
    voc_cfg = ck.get("vocoder_config") or {}
    # train_vocoder.py writes "predictor_state_dict"; the released file uses "pred_state_dict".
    pred_sd = (
        ck.get("pred_state_dict") or ck.get("predictor_state_dict") or ck.get("model_state_dict")
    )
    voc_sd = ck.get("vocoder_state_dict")
    if pred_sd is None or voc_sd is None:
        raise KeyError(f"{ck_path}: expected predictor + vocoder state dicts")

    pred = ChotuV03Predictor(pred_cfg).eval()
    voc = ChotuV03Vocoder(voc_cfg).eval()
    pred.load_state_dict(pred_sd, strict=True)
    voc.load_state_dict(voc_sd, strict=True)

    voices = list(ck.get("voices") or [f"voice_{i}" for i in range(pred.num_speakers)])
    voice_table = pred_sd["voice_table"].detach().cpu().numpy().astype(np.float32)
    if voice_table.shape != (len(voices), pred.voice_dim):
        raise ValueError(
            f"Unexpected voice_table shape {voice_table.shape} for {len(voices)} voices "
            f"(expected {(len(voices), pred.voice_dim)})"
        )
    return pred, voc, voices, voice_table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=str, default=None, help="Checkpoint (.pt). Default: HF chotu_tts_v0_3.pt")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT))
    ap.add_argument("--vocab", type=str, default=None, help="vocab.json. Default: HF copy")
    ap.add_argument("--prefix", type=str, default="chotu_v0_3_stream")
    ap.add_argument("--creak-frames", type=int, default=32, help="0 keeps the full 64-frame creak bank")
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--lookahead", type=int, default=8)
    ap.add_argument("--skip-smoke", action="store_true", help="Skip ORT streaming smoke tests")
    args = ap.parse_args()

    ck_path = Path(args.ckpt) if args.ckpt else get_pt_model_path()
    vocab_path = Path(args.vocab) if args.vocab else get_vocab_path()
    out_dir = Path(args.out_dir)
    voices_dir = out_dir / "voices"
    out_dir.mkdir(parents=True, exist_ok=True)
    voices_dir.mkdir(parents=True, exist_ok=True)

    pred, voc, voices, voice_table = _load_checkpoint(ck_path)

    # 1. Save external voices/*.bin + voices/index.json + vocab.json.
    v_index = {}
    for vi, vname in enumerate(voices):
        vp = voices_dir / f"{vname}.bin"
        voice_table[vi].tofile(str(vp))
        v_index[vname] = {"id": vi, "file": f"{vname}.bin", "dim": int(voice_table.shape[1]), "bytes": vp.stat().st_size}
    (voices_dir / "index.json").write_text(json.dumps(v_index, indent=2), encoding="utf-8")
    shutil.copyfile(vocab_path, out_dir / "vocab.json")
    print(f"[Voices] Exported {len(voices)} external .bin files + vocab.json", flush=True)

    # 2. Build the streaming wrapper and check PyTorch streaming vs full-sentence PyTorch.
    test_txt = "Good morning everyone, welcome back to the show. Today we have a really interesting story to share."
    toks = text_to_phoneme_ids(test_txt, vocab_path, voices[0] if voices else "af_heart")
    ids_full = torch.tensor([toks], dtype=torch.long)
    spk_0 = torch.tensor([0], dtype=torch.long)
    vvec_0 = torch.from_numpy(voice_table[0:1])

    with torch.no_grad():
        _, lf0, voi, mcep, bap, lat, energy = pred.infer_single(ids_full, spk_0)
        pt_full = voc(lf0, voi, mcep, bap, lat, energy, dec_spk=pred.get_dec_spk(spk_0)).squeeze().numpy()

    stream_mod = StreamingChotuV03TTS(pred, voc, creak_frames=args.creak_frames).eval()

    with torch.no_grad():
        st = list(stream_mod.init_states(1))
        pt_chunks = []
        pos = 0
        while pos < len(toks):
            c_len = min(args.chunk_size, len(toks) - pos)
            win = toks[pos : min(len(toks), pos + c_len + args.lookahead)]
            outs = stream_mod(
                torch.tensor([win], dtype=torch.long),
                vvec_0,
                torch.tensor([c_len], dtype=torch.long),
                *st,
            )
            pt_chunks.append(outs[0].squeeze(0).numpy())
            st = list(outs[1:])
            pos += c_len
        pt_stream = np.concatenate(pt_chunks, axis=0)
    n_cmp = min(len(pt_full), len(pt_stream))
    pt_corr = float(np.corrcoef(pt_full[:n_cmp], pt_stream[:n_cmp])[0, 1])
    pt_diff = float(np.max(np.abs(pt_full[:n_cmp] - pt_stream[:n_cmp])))
    print(
        f"[PyTorch Stream Parity] full_len={len(pt_full)} stream_len={len(pt_stream)} "
        f"corr={pt_corr:.6f} max_diff={pt_diff:.5f}",
        flush=True,
    )

    # 3. Export FP32 streaming ONNX (opset 17, dynamic phoneme chunk length).
    raw_fp32 = out_dir / f"{args.prefix}_raw_fp32.onnx"
    fp32_path = out_dir / f"{args.prefix}_fp32.onnx"
    init_st = stream_mod.init_states(1)
    dummy_in = (
        torch.tensor([toks[:16]], dtype=torch.long),
        vvec_0,
        torch.tensor([args.chunk_size], dtype=torch.long),
        *init_st,
    )
    with torch.no_grad():
        torch.onnx.export(
            stream_mod,
            dummy_in,
            str(raw_fp32),
            input_names=INPUT_NAMES,
            output_names=OUTPUT_NAMES,
            dynamic_axes={"phoneme_chunk": {1: "chunk_len"}, "audio_chunk": {1: "audio_len"}},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    fp32_info = dedup_and_optimize_onnx(raw_fp32, fp32_path, run_ort_basic=True, pack_fp16_tables=False)
    raw_fp32.unlink()
    print(f"[Stream FP32] {fp32_path} -> {fp32_info}", flush=True)

    # 4. Export INT8 (MatMul+Gemm; FFT/DSP stay FP32; FP16 static tables).
    exclude_nodes = find_fft_and_dsp_matmul_nodes(fp32_path, n_bins=N_BINS_V03)
    print(f"[Stream INT8] Excluding {len(exclude_nodes)} FFT/DSP MatMul nodes", flush=True)
    raw_int8 = out_dir / f"{args.prefix}_raw_int8.onnx"
    int8_path = out_dir / f"{args.prefix}_int8.onnx"
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(raw_int8),
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_exclude=exclude_nodes,
        weight_type=QuantType.QUInt8,
    )
    int8_info = dedup_and_optimize_onnx(raw_int8, int8_path, run_ort_basic=False, pack_fp16_tables=True)
    raw_int8.unlink()
    print(f"[Stream INT8] {int8_path} -> {int8_info}", flush=True)

    # 5. Export INT8-MIN (< 1.00 MB): INT8-pack noise/creak/emb/dw/bap/phi + FP16 >= 64 B + minify.
    raw_min = out_dir / f"{args.prefix}_raw_int8_min.onnx"
    min_path = out_dir / f"{args.prefix}_int8_min.onnx"
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(raw_min),
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_exclude=exclude_nodes,
        weight_type=QuantType.QUInt8,
    )
    m_min = onnx.load(str(raw_min))
    raw_min.unlink()
    int8_scalar = {"voc.noise_re", "voc.noise_im", "voc.creak_re", "voc.creak_im"}
    int8_per_row = {"pred.emb.weight", "voc.bap_mat", "voc.phi_fused"}
    n_i8, n_f16 = pack_inits_int8_and_fp16(m_min, int8_scalar, int8_per_row, fp16_min_bytes=64)
    n_dedup = dedup_inits(m_min)
    used_domains = {n.domain or "" for n in m_min.graph.node}
    kept_opsets = [op for op in m_min.opset_import if (op.domain or "") in used_domains]
    if not any((op.domain or "") == "" for op in kept_opsets):
        kept_opsets.insert(0, onnx.helper.make_opsetid("", 17))
    del m_min.opset_import[:]
    m_min.opset_import.extend(kept_opsets)
    m_min.doc_string = ""
    m_min.graph.doc_string = ""
    del m_min.graph.value_info[:]
    for node in m_min.graph.node:
        node.doc_string = ""
    for init in m_min.graph.initializer:
        init.doc_string = ""
    minify_names(m_min)
    onnx.checker.check_model(m_min)
    onnx.save(m_min, str(min_path))
    min_info = {
        "nodes": len(m_min.graph.node),
        "int8_tables": n_i8,
        "fp16_tables": n_f16,
        "deduped": n_dedup,
        "size_bytes": min_path.stat().st_size,
        "size_mb": round(min_path.stat().st_size / 1e6, 3),
    }
    print(f"[Stream INT8-MIN] {min_path} -> {min_info}", flush=True)

    # 6. Verify chunk-by-chunk streaming on all 3 variants.
    results = {}
    if not args.skip_smoke:
        for label, path, info in [
            ("stream_fp32", fp32_path, fp32_info),
            ("stream_int8", int8_path, int8_info),
            ("stream_int8_min", min_path, min_info),
        ]:
            w1, ttfa1, tot1, jump1 = run_ort_stream(
                path, toks, voice_table[0], chunk_size=args.chunk_size, lookahead=args.lookahead, threads=1
            )
            _, ttfa2, tot2, _ = run_ort_stream(
                path, toks, voice_table[0], chunk_size=args.chunk_size, lookahead=args.lookahead, threads=2
            )
            aud_s = len(w1) / float(FS)
            n_c = min(len(w1), len(pt_full))
            corr = float(np.corrcoef(w1[:n_c], pt_full[:n_c])[0, 1]) if len(w1) == len(pt_full) else None
            results[label] = {
                **info,
                "path": str(path),
                "len": int(len(w1)),
                "aud_sec": round(aud_s, 3),
                "rms": round(float(np.sqrt(np.mean(w1**2))), 4),
                "peak": round(float(np.max(np.abs(w1))), 4),
                "finite": bool(np.all(np.isfinite(w1))),
                "max_boundary_jump": round(jump1, 5),
                "corr_vs_pt_full": round(corr, 6) if corr is not None else None,
                "ttfa_ms_t1": round(ttfa1, 2),
                "ttfa_ms_t2": round(ttfa2, 2),
                "xrt_t1": round(aud_s / (tot1 / 1000.0), 1),
                "xrt_t2": round(aud_s / (tot2 / 1000.0), 1),
            }

    summary = {
        "ckpt": str(ck_path),
        "voices": voices,
        "bos_eos": True,
        "chunk_size_default": args.chunk_size,
        "lookahead_default": args.lookahead,
        "creak_frames": args.creak_frames,
        "state_shapes": {k: list(v.shape) for k, v in zip(INPUT_NAMES[3:], init_st)},
        "pt_stream_vs_full": {
            "full_len": int(len(pt_full)),
            "stream_len": int(len(pt_stream)),
            "corr": round(pt_corr, 6),
            "max_diff": round(pt_diff, 5),
        },
        "models": results,
    }
    (out_dir / "stream_export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
