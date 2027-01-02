"""Chotu-TTS v04 predictor: direct 12 kHz waveform at 80 fps (hop 150).

Minimal port of ``multilingual/src/chotu_tts/models/v04_ipa/predictor.py``
with the DSP vocoder and the 88-dim acoustic head (lf0/voicing/mcep/bap/
latent/energy) removed. The decoder hidden state [T, dec_dim=160] is turned
into 150 raw waveform samples per frame (80 * 150 = 12,000 = 12 kHz output):

  * ``head="interp"`` (default, the experiment): reshape to [T, 5, 32],
    fixed linear interpolation 32 -> 30 per chunk, concat -> [T, 150].
    Zero learned parameters in the head.
  * ``head="linear"`` (ablation): ``Linear(dec_dim -> 150)``.

Synthesis boundary handling is switchable for ablation:
  * ``boundary="raw"``: concatenate frames directly (seams every 150 samples
    plus 30-sample chunk seams after interpolation).
  * ``boundary="ola"``: each frame predicts a 300-sample window (150 hop via
    ``predictor.py:ola_factor``), overlap-added with a Hann crossfade.

Voice conditioning, stress/tone embeddings, duration head, positional
features and the looped XSA-SWA blocks are the v04_ipa design unchanged:
per-voice FiLM/projection/sinks live in the flat voice vector (5,312 floats
with defaults, see ``voice_layout.py``).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .voice_layout import VoiceLayout

N_POS_FEAT = 6  # frac, frac^2, pos_start, pos_end, log_dur, stream_pos
HOP_12K = 150  # samples per 80 Hz frame at 12 kHz (150 * 80 = 12000)
SAMPLE_RATE_12K = 12000


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


def exclusive_self_attention_proj(y: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """XSA: remove the self-value direction from the attention output."""
    s = torch.linalg.norm(v, dim=-1, keepdim=True) + 1e-6
    return y - ((y * v).sum(dim=-1, keepdim=True) / (s * s)) * v


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, ffn_mult: int = 2) -> None:
        super().__init__()
        self.hidden_dim = int(dim * ffn_mult)
        self.w_gate_up = nn.Linear(dim, 2 * self.hidden_dim, bias=True)
        self.w_down = nn.Linear(self.hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.w_gate_up(x)
        gate, up = gate_up.chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class LoopedXSASWABlockV04(nn.Module):
    """Weight-tied K-loop XSA-SWA block with per-voice pinned NoPE sinks.

    ``sink_k`` / ``sink_v`` are supplied by the caller with shape
    ``[bsz, num_loops, num_heads, num_sinks, head_dim]``.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_loops: int = 4,
        window: int = 60,
        lookahead: int = 2,
        num_sinks: int = 1,
        ffn_mult: int = 2,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        head_dim = dim // num_heads
        assert head_dim % 2 == 0

        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.num_loops = int(num_loops)
        self.window = int(window)
        self.lookahead = int(lookahead)
        self.num_sinks = int(num_sinks)
        self.total_window = self.num_sinks + self.window + self.lookahead
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.loop_emb = nn.Parameter(torch.zeros(self.num_loops, 1, 1, self.dim))
        self.norm1 = nn.LayerNorm(self.dim)
        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=True)
        self.out_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.norm2 = nn.LayerNorm(self.dim)
        self.ffn = SwiGLUFFN(self.dim, ffn_mult=ffn_mult)

        inv_freq = 1.0 / (
            rope_base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._attn_bias_cache: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
        self._step_const_cache: dict[tuple[torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_step_consts(self, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (dtype, device)
        pair = self._step_const_cache.get(key)
        if pair is None:
            pair = (
                torch.tensor(-1e9, device=device, dtype=dtype),
                torch.tensor(0.0, device=device, dtype=dtype),
            )
            self._step_const_cache[key] = pair
        return pair

    def _get_block_biases(
        self, seq_len: int, block_q: int, dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, ...]:
        key = (seq_len, block_q, self.window, self.lookahead, self.num_sinks, dtype, device)
        cached = self._attn_bias_cache.get(key)
        if cached is not None:
            return cached
        neg_inf, zero = self._get_step_consts(dtype, device)
        biases: list[torch.Tensor] = []
        for q0 in range(0, seq_len, block_q):
            q1 = min(seq_len, q0 + block_q)
            k0 = max(0, q0 - self.window + 1)
            k1 = min(seq_len, q1 + self.lookahead)
            q_pos = torch.arange(q0, q1, device=device, dtype=torch.int64).unsqueeze(1)
            k_pos = torch.arange(k0, k1, device=device, dtype=torch.int64).unsqueeze(0)
            win_valid = (k_pos >= (q_pos - self.window + 1)) & (k_pos <= (q_pos + self.lookahead))
            sink_valid = torch.ones((q1 - q0, self.num_sinks), device=device, dtype=torch.bool)
            valid = torch.cat((sink_valid, win_valid), dim=1).unsqueeze(0).unsqueeze(0)
            biases.append(torch.where(valid, zero, neg_inf))
        result = tuple(biases)
        if len(self._attn_bias_cache) >= 32:
            self._attn_bias_cache.clear()
        self._attn_bias_cache[key] = result
        return result

    def _rope_cos_sin(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions.to(dtype=self.inv_freq.dtype).unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        return torch.cos(freqs).unsqueeze(0).unsqueeze(0), torch.sin(freqs).unsqueeze(0).unsqueeze(0)

    @staticmethod
    def _film(h: torch.Tensor, loop_idx: int, film: torch.Tensor | None) -> torch.Tensor:
        if film is None:
            return h
        scale = film[:, loop_idx, 0].unsqueeze(1)
        shift = film[:, loop_idx, 1].unsqueeze(1)
        return h * (1.0 + scale) + shift

    def forward(
        self,
        x: torch.Tensor,
        sink_k: torch.Tensor,
        sink_v: torch.Tensor,
        mask: torch.Tensor | None = None,
        film: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        device = x.device
        pos = torch.arange(seq_len, device=device, dtype=torch.int64)
        cos, sin = self._rope_cos_sin(pos)

        block_q = 64 if seq_len <= 256 else 128
        neg_inf, zero = self._get_step_consts(x.dtype, device)
        block_biases = self._get_block_biases(seq_len, block_q, x.dtype, device)
        if mask is None:
            key_pad_full = None
            sink_pad = None
        else:
            key_pad_full = mask.to(dtype=torch.bool)
            sink_pad = torch.ones((bsz, 1, 1, self.num_sinks), device=device, dtype=torch.bool)

        h = x
        for loop_idx in range(self.num_loops):
            h_in = self._film(self.norm1(h + self.loop_emb[loop_idx]), loop_idx, film)

            qkv = self.qkv(h_in).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
            q = apply_rope(qkv[:, :, 0].transpose(1, 2), cos, sin)
            k = apply_rope(qkv[:, :, 1].transpose(1, 2), cos, sin)
            v = qkv[:, :, 2].transpose(1, 2)

            sk = sink_k[:, loop_idx]
            sv = sink_v[:, loop_idx]

            if seq_len <= block_q:
                k_full = torch.cat((sk, k), dim=2)
                v_full = torch.cat((sv, v), dim=2)
                attn_bias = block_biases[0]
                if key_pad_full is not None:
                    pad_valid = torch.cat((sink_pad, key_pad_full.unsqueeze(1).unsqueeze(2)), dim=-1)
                    attn_bias = torch.where(pad_valid, attn_bias, neg_inf)
                scores = torch.matmul(q, k_full.transpose(-2, -1)) * self.scale
                attn = torch.softmax(scores + attn_bias, dim=-1)
                y = torch.matmul(attn, v_full)
            else:
                y_chunks: list[torch.Tensor] = []
                for bi, q0 in enumerate(range(0, seq_len, block_q)):
                    q1 = min(seq_len, q0 + block_q)
                    k0 = max(0, q0 - self.window + 1)
                    k1 = min(seq_len, q1 + self.lookahead)
                    k_full = torch.cat((sk, k[:, :, k0:k1, :]), dim=2)
                    v_full = torch.cat((sv, v[:, :, k0:k1, :]), dim=2)
                    attn_bias = block_biases[bi]
                    if key_pad_full is not None:
                        pad_valid = torch.cat(
                            (sink_pad, key_pad_full[:, k0:k1].unsqueeze(1).unsqueeze(2)), dim=-1
                        )
                        attn_bias = torch.where(pad_valid, attn_bias, neg_inf)
                    scores = torch.matmul(q[:, :, q0:q1, :], k_full.transpose(-2, -1)) * self.scale
                    attn = torch.softmax(scores + attn_bias, dim=-1)
                    y_chunks.append(torch.matmul(attn, v_full))
                y = torch.cat(y_chunks, dim=2)

            z = exclusive_self_attention_proj(y, v)
            z = z.transpose(1, 2).contiguous().view(bsz, seq_len, self.dim)
            h = h + self.out_proj(z)
            h = h + self.ffn(self.norm2(h))
            if mask is not None:
                h = h * mask.unsqueeze(-1)
        return h

    def forward_step(
        self,
        x_chunk: torch.Tensor,
        kv_cache: torch.Tensor,
        pos_offset: torch.Tensor,
        commit_len: torch.Tensor,
        sink_k: torch.Tensor,
        sink_v: torch.Tensor,
        film: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact streaming step. ``kv_cache`` is [loops, 2, B, heads, window, head_dim]."""
        bsz, chunk_len, _ = x_chunk.shape
        device = x_chunk.device

        pos_off_t = pos_offset.reshape(1).to(device=device, dtype=torch.int64)
        c_len_t = commit_len.reshape(1).to(device=device, dtype=torch.int64)
        c_end = int(c_len_t[0])

        chunk_pos = pos_off_t + torch.arange(chunk_len, device=device, dtype=torch.int64)
        cache_pos = pos_off_t - self.window + torch.arange(self.window, device=device, dtype=torch.int64)
        cos, sin = self._rope_cos_sin(chunk_pos)

        q_pos = chunk_pos.unsqueeze(1)
        k_cache_pos = cache_pos.unsqueeze(0)
        k_chunk_pos = chunk_pos.unsqueeze(0)

        sink_valid = torch.ones((chunk_len, self.num_sinks), device=device, dtype=torch.bool)
        cache_valid = (
            (k_cache_pos >= 0)
            & (k_cache_pos >= (q_pos - self.window + 1))
            & (k_cache_pos <= (q_pos + self.lookahead))
        )
        chunk_valid = (
            (k_chunk_pos >= (q_pos - self.window + 1))
            & (k_chunk_pos <= (q_pos + self.lookahead))
        )
        valid = torch.cat((sink_valid, cache_valid, chunk_valid), dim=1).unsqueeze(0).unsqueeze(0)

        neg_inf, zero = self._get_step_consts(x_chunk.dtype, device)
        attn_bias = torch.where(valid, zero, neg_inf)

        h = x_chunk
        new_cache_layers: list[torch.Tensor] = []

        for loop_idx in range(self.num_loops):
            h_in = self._film(self.norm1(h + self.loop_emb[loop_idx]), loop_idx, film)

            qkv = self.qkv(h_in).view(bsz, chunk_len, 3, self.num_heads, self.head_dim)
            q = apply_rope(qkv[:, :, 0].transpose(1, 2), cos, sin)
            k = apply_rope(qkv[:, :, 1].transpose(1, 2), cos, sin)
            v = qkv[:, :, 2].transpose(1, 2)

            k_cache = kv_cache[loop_idx, 0]
            v_cache = kv_cache[loop_idx, 1]
            sk = sink_k[:, loop_idx]
            sv = sink_v[:, loop_idx]

            k_full = torch.cat((sk, k_cache, k), dim=2)
            v_full = torch.cat((sv, v_cache, v), dim=2)

            scores = torch.matmul(q, k_full.transpose(-2, -1)) * self.scale
            attn = torch.softmax(scores + attn_bias, dim=-1)
            y = torch.matmul(attn, v_full)

            z = exclusive_self_attention_proj(y, v)
            z = z.transpose(1, 2).contiguous().view(bsz, chunk_len, self.dim)
            h = h + self.out_proj(z)
            h = h + self.ffn(self.norm2(h))

            if c_end == 0:
                k_new, v_new = k_cache, v_cache
            elif c_end >= self.window:
                k_new = k[:, :, c_end - self.window : c_end, :]
                v_new = v[:, :, c_end - self.window : c_end, :]
            else:
                k_new = torch.cat((k_cache[:, :, c_end:, :], k[:, :, :c_end, :]), dim=2)
                v_new = torch.cat((v_cache[:, :, c_end:, :], v[:, :, :c_end, :]), dim=2)
            new_cache_layers.append(torch.stack((k_new, v_new), dim=0))

        return h, torch.stack(new_cache_layers, dim=0), pos_off_t + c_len_t


class WaveformHead(nn.Module):
    """Decoder hidden [B, T, dec_dim] -> waveform frames [B, T, hop*ola_factor].

    ``mode="interp"``: reshape to [B, T, n_chunks, chunk_in], fixed linear
    interpolation chunk_in -> chunk_out, concat. No learned parameters.
    Requires dec_dim == n_chunks * chunk_in and frames_out == n_chunks * chunk_out.
    ``mode="linear"``: single learned ``Linear(dec_dim -> frames_out)``.
    """

    def __init__(
        self,
        dec_dim: int,
        frames_out: int,
        mode: str = "interp",
        n_chunks: int = 5,
        chunk_in: int = 32,
        chunk_out: int = 30,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.dec_dim = int(dec_dim)
        self.frames_out = int(frames_out)
        self.n_chunks = int(n_chunks)
        self.chunk_in = int(chunk_in)
        self.chunk_out = int(chunk_out)
        if mode == "interp":
            if self.dec_dim != self.n_chunks * self.chunk_in:
                raise ValueError(
                    f"interp head: dec_dim={dec_dim} != n_chunks*chunk_in="
                    f"{n_chunks * chunk_in}"
                )
            if self.frames_out != self.n_chunks * self.chunk_out:
                raise ValueError(
                    f"interp head: frames_out={frames_out} != n_chunks*chunk_out="
                    f"{n_chunks * chunk_out}"
                )
            self.proj = None
        elif mode == "linear":
            self.proj = nn.Linear(self.dec_dim, self.frames_out)
        else:
            raise ValueError(f"unknown waveform head mode: {mode!r} (want 'interp' or 'linear')")

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.mode == "linear":
            return self.proj(h)
        bsz, t_len, _ = h.shape
        x = h.view(bsz, t_len, self.n_chunks, self.chunk_in)
        x = x.reshape(bsz * t_len * self.n_chunks, 1, self.chunk_in)
        x = F.interpolate(x, size=self.chunk_out, mode="linear", align_corners=False)
        x = x.view(bsz, t_len, self.n_chunks * self.chunk_out)
        return x

    def extra_repr(self) -> str:
        return f"mode={self.mode}, dec_dim={self.dec_dim}, frames_out={self.frames_out}"


def chunk_interp_to_waveform(
    frames: torch.Tensor, hop: int = HOP_12K, ola_factor: int = 1
) -> torch.Tensor:
    """[B, T, hop*ola_factor] -> [B, T*hop] waveform (raw concat or Hann OLA)."""
    if frames.dim() != 3:
        raise ValueError(f"expected [B,T,C] frames, got {tuple(frames.shape)}")
    bsz, t_len, width = frames.shape
    if width != hop * ola_factor:
        raise ValueError(f"frame width {width} != hop*ola_factor={hop * ola_factor}")
    if ola_factor == 1:
        return frames.reshape(bsz, t_len * hop)
    win_len = hop * ola_factor
    win = torch.hann_window(win_len, device=frames.device, dtype=frames.dtype)
    out_len = (t_len - 1) * hop + win_len
    out = torch.zeros(bsz, out_len, device=frames.device, dtype=frames.dtype)
    norm = torch.zeros(out_len, device=frames.device, dtype=frames.dtype)
    for t in range(t_len):
        s = t * hop
        out[:, s : s + win_len] = out[:, s : s + win_len] + frames[:, t, :] * win.unsqueeze(0)
        norm[s : s + win_len] = norm[s : s + win_len] + win
    return out / norm.clamp(min=1e-6).unsqueeze(0)


def seam_click_energy(wav: torch.Tensor, hop: int = HOP_12K, chunk_out: int = 30) -> dict[str, float]:
    """Measure boundary discontinuities in a [B, S] (or [S]) waveform.

    Reports mean |first difference| at 30-sample chunk seams and at 150-sample
    frame seams, normalized by the same statistic over all samples. Values
    >> 1.0 mean the seams click relative to surrounding signal.
    """
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    d = wav[:, 1:] - wav[:, :-1]
    idx = torch.arange(d.shape[1], device=wav.device)
    overall = float(d.abs().mean().item()) if d.numel() else 0.0

    def _m(mask_pos: torch.Tensor) -> float:
        sel = d[:, mask_pos]
        return float(sel.abs().mean().item()) if sel.numel() else 0.0

    # difference index k sits between sample k and k+1; seam before sample s is k=s-1.
    frame_pos = torch.arange(hop - 1, d.shape[1], hop, device=wav.device)
    chunk_pos = torch.arange(chunk_out - 1, d.shape[1], chunk_out, device=wav.device)
    chunk_only = chunk_pos[(chunk_pos + 1) % hop != 0]
    return {
        "overall_mean_abs_diff": overall,
        "frame_seam_mean_abs_diff": _m(frame_pos),
        "chunk_seam_mean_abs_diff": _m(chunk_only),
        "frame_seam_ratio": (_m(frame_pos) / overall) if overall > 0 else 0.0,
        "chunk_seam_ratio": (_m(chunk_only) / overall) if overall > 0 else 0.0,
    }


class FlowTCN(nn.Module):
    """Dilated TCN velocity network for conditional flow matching.

    v_theta(x_t, t, mu) -> velocity with same shape as x_t ([B,T,frames_out]).
    Inputs are concatenated along the channel dim: [x_t | mu | time-embed].
    Depthwise-free: conv1d over the frame dim (causal), dilation 1..32.
    """

    def __init__(
        self,
        frames_out: int = 150,
        cond_dim: int = 160,
        hidden: int = 256,
        kernel: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        t_dim: int = 32,
    ) -> None:
        super().__init__()
        self.frames_out = int(frames_out)
        self.cond_dim = int(cond_dim)
        self.hidden = int(hidden)
        self.t_dim = int(t_dim)
        self.t_emb = nn.Sequential(
            nn.Linear(t_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
        )
        self.in_proj = nn.Linear(self.frames_out + self.cond_dim + hidden, hidden)
        self.blocks = nn.ModuleList()
        for d in dilations:
            self.blocks.append(
                nn.Conv1d(hidden, hidden, kernel, dilation=d, padding=0)
            )
        self._pads = [d * (kernel - 1) for d in dilations]
        self.out_proj = nn.Linear(hidden, self.frames_out)

    def _time_embed(self, t: torch.Tensor) -> torch.Tensor:
        # sinusoidal embedding of scalar t in [0,1]
        half = self.t_dim // 2
        freq = torch.arange(half, device=t.device, dtype=t.dtype)
        ang = t.unsqueeze(-1) * 100.0 * (1000.0 ** (-freq / max(half - 1, 1)))
        emb = torch.cat([ang.sin(), ang.cos()], dim=-1)
        if emb.shape[-1] < self.t_dim:
            emb = torch.nn.functional.pad(emb, (0, self.t_dim - emb.shape[-1]))
        return self.t_emb(emb)

    def forward(self, x_t: torch.Tensor, mu: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """x_t, mu: [B,T,C]; t: [B] scalars in [0,1]. Returns [B,T,frames_out]."""
        te = self._time_embed(t)  # [B, hidden]
        te = te.unsqueeze(1).expand(-1, x_t.shape[1], -1)  # [B,T,hidden]
        h = torch.cat((x_t, mu, te), dim=-1)
        h = self.in_proj(h).transpose(1, 2)  # [B,hidden,T]
        for conv, pad in zip(self.blocks, self._pads):
            h = h + conv(torch.nn.functional.pad(torch.nn.functional.silu(h), (pad, 0)))
        return self.out_proj(h.transpose(1, 2))  # [B,T,frames_out]


def flow_loss(v_pred: torch.Tensor, x1: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """OT-CFM loss is computed inside flow_compute; placeholder kept for symmetry."""
    return ((v_pred - x1) ** 2).mean()


class ChotuV04Predictor(nn.Module):
    """Chotu v04 predictor: direct per-voice values, per-voice sinks, wave head."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__()
        c = cfg or {}
        self.vocab_size = int(c.get("vocab_size", 192))
        self.pad_id = int(c.get("pad_id", 2))
        self.num_speakers = int(c.get("num_speakers", 8))
        self.enc_dim = int(c.get("enc_dim", 96))
        self.enc_heads = int(c.get("enc_heads", 4))
        self.enc_loops = int(c.get("enc_loops", 4))
        self.enc_sinks = int(c.get("enc_sinks", 1))
        self.enc_window = int(c.get("enc_window", 60))
        self.enc_lookahead = int(c.get("enc_lookahead", 2))
        self.dec_dim = int(c.get("dec_dim", 160))
        self.dec_heads = int(c.get("dec_heads", 4))
        self.dec_loops = int(c.get("dec_loops", 4))
        self.dec_sinks = int(c.get("dec_sinks", 1))
        self.dec_window = int(c.get("dec_window", 122))
        self.dec_lookahead = int(c.get("dec_lookahead", 4))
        self.hop = int(c.get("hop", HOP_12K))
        self.sample_rate = int(c.get("sample_rate", SAMPLE_RATE_12K))
        self.wave_head = str(c.get("wave_head", "interp"))
        self.n_chunks = int(c.get("n_chunks", 5))
        self.chunk_in = int(c.get("chunk_in", 32))
        self.chunk_out = int(c.get("chunk_out", 30))
        self.ola_factor = int(c.get("ola_factor", 1))
        if self.sample_rate != self.hop * 80:
            raise ValueError(
                f"sample_rate={self.sample_rate} must equal hop*80={self.hop * 80} for 80 fps"
            )
        if self.wave_head == "interp" and self.ola_factor != 1:
            raise ValueError(
                "interp wave head requires ola_factor=1 (frames_out=150); "
                "use wave_head='linear' for OLA ablation"
            )
        # Vocoder FiLM slice is kept for layout compatibility with v04_ipa
        # voice vectors even though there is no vocoder in v04-12k-direct.
        self.vocoder_cfg = dict(c.get("vocoder") or {"dim": 120, "blocks": 4})
        self.layout = VoiceLayout.from_config(c, self.vocoder_cfg)

        self.emb = nn.Embedding(self.vocab_size, self.enc_dim)
        self.stress_emb = nn.Embedding(int(c.get("n_stress", 8)), self.enc_dim)
        self.tone_emb = nn.Embedding(int(c.get("n_tone", 6)), self.enc_dim)
        self.voice_table = nn.Parameter(torch.randn(self.num_speakers, self.layout.total) * 0.05)
        # Stress fusion mode: "add" = emb + stress_emb (default, free);
        # "concat" = Linear(cat(emb, stress_emb)) learned mixing.
        self.stress_fusion = str(c.get("stress_fusion", "add"))
        self.stress_dim = int(c.get("stress_dim", 16))
        if self.stress_fusion == "concat":
            self.stress_emb = nn.Embedding(int(c.get("n_stress", 8)), self.stress_dim)
            self.phon_in = nn.Linear(self.enc_dim + self.stress_dim, self.enc_dim)
        elif self.stress_fusion != "add":
            raise ValueError(f"unknown stress_fusion: {self.stress_fusion!r}")

        self.encoder = LoopedXSASWABlockV04(
            self.enc_dim,
            self.enc_heads,
            self.enc_loops,
            window=self.enc_window,
            lookahead=self.enc_lookahead,
            num_sinks=self.enc_sinks,
        )
        self.dur_hidden = int(c.get("dur_hidden", 128))
        self.dur_head = nn.Sequential(
            nn.Linear(self.enc_dim, self.dur_hidden),
            nn.SiLU(),
            nn.LayerNorm(self.dur_hidden),
            nn.Linear(self.dur_hidden, self.dur_hidden // 2),
            nn.SiLU(),
            nn.Linear(self.dur_hidden // 2, 1),
        )

        self.dec_in = nn.Linear(self.enc_dim + N_POS_FEAT, self.dec_dim)
        self.decoder = LoopedXSASWABlockV04(
            self.dec_dim,
            self.dec_heads,
            self.dec_loops,
            window=self.dec_window,
            lookahead=self.dec_lookahead,
            num_sinks=self.dec_sinks,
        )
        self.n_mels = int(c.get("n_mels", 80))
        if self.wave_head == "mel":
            self.frames_out = self.n_mels
            self.wave_out = nn.Linear(self.dec_dim, self.n_mels)
        elif self.wave_head == "stft":
            # complex STFT: real+imag of n_fft//2+1 bins
            self.n_freq = int(c.get("n_fft", 1024)) // 2 + 1
            self.frames_out = 2 * self.n_freq
            self.wave_out = nn.Linear(self.dec_dim, self.frames_out)
        elif self.wave_head == "flow":
            # Flow-matching decoder: TCN predicts velocity from (x_t, mu, t).
            self.frames_out = self.hop * self.ola_factor
            self.flow_tcn = FlowTCN(
                frames_out=self.frames_out,
                cond_dim=self.dec_dim,
                hidden=int(c.get("flow_hidden", 256)),
            )
            self.wave_out = None
        else:
            self.frames_out = self.hop * self.ola_factor
            self.wave_out = WaveformHead(
                self.dec_dim,
                self.frames_out,
                mode=self.wave_head,
                n_chunks=self.n_chunks,
                chunk_in=self.chunk_in,
                chunk_out=self.chunk_out,
            )

        self._enc_sink_shape = (self.enc_loops, self.enc_heads, self.enc_sinks, self.enc_dim // self.enc_heads)
        self._dec_sink_shape = (self.dec_loops, self.dec_heads, self.dec_sinks, self.dec_dim // self.dec_heads)

    def config(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "pad_id": self.pad_id,
            "num_speakers": self.num_speakers,
            "enc_dim": self.enc_dim,
            "enc_heads": self.enc_heads,
            "enc_loops": self.enc_loops,
            "enc_sinks": self.enc_sinks,
            "enc_window": self.enc_window,
            "enc_lookahead": self.enc_lookahead,
            "dec_dim": self.dec_dim,
            "dec_heads": self.dec_heads,
            "dec_loops": self.dec_loops,
            "dec_sinks": self.dec_sinks,
            "dec_window": self.dec_window,
            "dec_lookahead": self.dec_lookahead,
            "dur_hidden": self.dur_hidden,
            "n_stress": int(c_stress(self)),
            "n_tone": int(c_tone(self)),
            "vocoder": dict(self.vocoder_cfg),
            "voice_floats": self.layout.total,
            "frame_rate_hz": 80,
            "hop": self.hop,
            "sample_rate": self.sample_rate,
            "stress_fusion": self.stress_fusion,
            "stress_dim": self.stress_dim,
            "wave_head": self.wave_head,
            "n_chunks": self.n_chunks,
            "chunk_in": self.chunk_in,
            "chunk_out": self.chunk_out,
            "ola_factor": self.ola_factor,
            "frames_out": self.frames_out,
        }

    # -- voice helpers -----------------------------------------------------
    def get_voice(self, speaker_id: torch.Tensor) -> torch.Tensor:
        return self.voice_table[speaker_id.reshape(-1)]

    def _as_batched(self, voice_vec: torch.Tensor) -> torch.Tensor:
        return voice_vec.unsqueeze(0) if voice_vec.dim() == 1 else voice_vec

    def split_voice(self, voice_vec: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.layout.unpack(self._as_batched(voice_vec))

    def _enc_sinks(self, parts: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = parts["sink_k"].shape[0]
        n = self.enc_loops * self.enc_sinks * self.enc_dim
        sk = parts["sink_k"][..., :n].reshape(bsz, *self._enc_sink_shape)
        sv = parts["sink_v"][..., :n].reshape(bsz, *self._enc_sink_shape)
        return sk, sv

    def _dec_sinks(self, parts: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = parts["sink_k"].shape[0]
        off = self.enc_loops * self.enc_sinks * self.enc_dim
        sk = parts["sink_k"][..., off:].reshape(bsz, *self._dec_sink_shape)
        sv = parts["sink_v"][..., off:].reshape(bsz, *self._dec_sink_shape)
        return sk, sv

    # -- inference ---------------------------------------------------------
    def encode_phonemes(
        self,
        ids: torch.Tensor,
        speaker_id: torch.Tensor,
        p_mask: torch.Tensor | None = None,
        stress: torch.Tensor | None = None,
        tone: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        parts = self.split_voice(self.get_voice(speaker_id))
        return self.encode_phonemes_voice(
            ids,
            parts["enc_spk"],
            p_mask=p_mask,
            enc_sink_k=parts["sink_k"],
            enc_sink_v=parts["sink_v"],
            enc_film=parts["enc_film"],
            stress=stress,
            tone=tone,
        )

    def encode_phonemes_voice(
        self,
        ids: torch.Tensor,
        enc_spk: torch.Tensor,
        p_mask: torch.Tensor | None = None,
        enc_sink_k: torch.Tensor | None = None,
        enc_sink_v: torch.Tensor | None = None,
        enc_film: torch.Tensor | None = None,
        stress: torch.Tensor | None = None,
        tone: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = ids.shape[0]
        enc_sink_n = self.enc_loops * self.enc_sinks * self.enc_dim
        if enc_sink_k is None:
            enc_sink_k = torch.zeros(bsz, enc_sink_n, device=ids.device, dtype=enc_spk.dtype)
        if enc_sink_v is None:
            enc_sink_v = torch.zeros(bsz, enc_sink_n, device=ids.device, dtype=enc_spk.dtype)
        sk = enc_sink_k[..., :enc_sink_n].reshape(bsz, *self._enc_sink_shape)
        sv = enc_sink_v[..., :enc_sink_n].reshape(bsz, *self._enc_sink_shape)
        film = None
        if enc_film is not None:
            film = enc_film.view(bsz, self.enc_loops, 2, self.enc_dim)
        if self.stress_fusion == "concat" and stress is not None:
            x = self.phon_in(torch.cat((self.emb(ids), self.stress_emb(stress)), dim=-1))
        else:
            x = self.emb(ids)
            if stress is not None:
                x = x + self.stress_emb(stress)
        x = x + enc_spk.unsqueeze(1)
        if tone is not None:
            x = x + self.tone_emb(tone)
        if p_mask is not None:
            x = x * p_mask.unsqueeze(-1)
        enc = self.encoder(x, sink_k=sk, sink_v=sv, mask=p_mask, film=film)
        log_dur = self.dur_head(enc).squeeze(-1)
        return enc, log_dur

    @staticmethod
    def build_expansion_single(
        enc_1: torch.Tensor, durs_1: torch.Tensor, frame_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Expand [1, P, C] by integer 80 Hz durations [P]."""
        durs_i = torch.clamp(durs_1.long(), min=1)
        t_len = int(durs_i.sum().item())
        device = enc_1.device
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
        stream_pos = torch.tanh(t_abs / 300.0)
        pos_feats = torch.stack(
            [frac, frac * frac, pos_start, pos_end, log_dur, stream_pos], dim=-1
        ).unsqueeze(0)
        return exp_enc, pos_feats

    def _decoder_hidden(
        self, exp_enc: torch.Tensor, pos_feats: torch.Tensor, dec_proj: torch.Tensor
    ) -> torch.Tensor:
        return self.dec_in(torch.cat([exp_enc, pos_feats], dim=-1)) + dec_proj.unsqueeze(1)

    def decode_waveform_frames(
        self,
        exp_enc: torch.Tensor,
        pos_feats: torch.Tensor,
        dec_proj: torch.Tensor,
        dec_film: torch.Tensor,
        sink_k: torch.Tensor,
        sink_v: torch.Tensor,
        f_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(wave_frames [B,T,frames_out], hidden [B,T,dec_dim])``."""
        h = self._decoder_hidden(exp_enc, pos_feats, dec_proj)
        if f_mask is not None:
            h = h * f_mask.unsqueeze(-1)
        h = self.decoder(h, sink_k=sink_k, sink_v=sink_v, mask=f_mask, film=dec_film)
        if self.wave_head == "flow":
            # For flow: return the conditioning μ (decoder hidden) as 'frames'.
            return h, h
        return self.wave_out(h), h

    def decode_frames_voice(
        self,
        exp_enc: torch.Tensor,
        pos_feats: torch.Tensor,
        dec_proj: torch.Tensor,
        dec_film: torch.Tensor,
        sink_k: torch.Tensor,
        sink_v: torch.Tensor,
        f_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        frames, _ = self.decode_waveform_frames(exp_enc, pos_feats, dec_proj, dec_film, sink_k, sink_v, f_mask=f_mask)
        return frames

    def decode_frames(
        self,
        exp_enc: torch.Tensor,
        pos_feats: torch.Tensor,
        speaker_id: torch.Tensor,
        f_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parts = self.split_voice(self.get_voice(speaker_id))
        sink_k, sink_v = self._dec_sinks(parts)
        return self.decode_frames_voice(
            exp_enc,
            pos_feats,
            parts["dec_proj"],
            parts["dec_film"].view(-1, self.dec_loops, 2, self.dec_dim),
            sink_k,
            sink_v,
            f_mask=f_mask,
        )

    def sample_flow(self, mu: torch.Tensor, n_steps: int = 8, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Euler ODE sampling of the flow: returns [B,T,frames_out] (waveform frames)."""
        bsz, t_len, _ = mu.shape
        x = torch.randn(bsz, t_len, self.frames_out, device=mu.device, dtype=mu.dtype)
        dt = 1.0 / max(int(n_steps), 1)
        for i in range(int(n_steps)):
            tt = torch.full((bsz,), dt * i, device=mu.device, dtype=mu.dtype)
            v = self.flow_tcn(x, mu, tt)
            x = x + dt * v
        if mask is not None:
            x = x * mask.unsqueeze(-1)
        return x

    def synthesize_waveform(self, frames: torch.Tensor, gl_iters: int = 60,
                            flow_steps: int = 8, flow_mask: torch.Tensor | None = None) -> torch.Tensor:
        """[B,T,C] frames -> [B, S] at 12 kHz (raw concat, Hann OLA, Griffin-Lim or flow)."""
        if self.wave_head == "mel":
            from .mel_gl import griffin_lim_from_logmel

            return griffin_lim_from_logmel(frames, n_iters=gl_iters)
        if self.wave_head == "stft":
            from .mel_gl import istft_from_complex

            return istft_from_complex(frames)
        if self.wave_head == "flow":
            frames = self.sample_flow(frames, n_steps=flow_steps, mask=flow_mask)
        return chunk_interp_to_waveform(frames, hop=self.hop, ola_factor=self.ola_factor)

    def infer_single(
        self,
        phoneme_ids_1: torch.Tensor,
        speaker_id_1: torch.Tensor,
        stress: torch.Tensor | None = None,
        tone: torch.Tensor | None = None,
    ):
        return self.infer_from_voice(phoneme_ids_1, self.get_voice(speaker_id_1), stress=stress, tone=tone)

    def infer_from_voice(
        self,
        phoneme_ids_1: torch.Tensor,
        voice_vec: torch.Tensor,
        stress: torch.Tensor | None = None,
        tone: torch.Tensor | None = None,
    ):
        parts = self.split_voice(voice_vec)
        dec_sk, dec_sv = self._dec_sinks(parts)
        enc, log_dur = self.encode_phonemes_voice(
            phoneme_ids_1,
            parts["enc_spk"],
            p_mask=None,
            enc_sink_k=parts["sink_k"],
            enc_sink_v=parts["sink_v"],
            enc_film=parts["enc_film"],
            stress=stress,
            tone=tone,
        )
        durs = torch.clamp(torch.round(torch.exp(torch.clamp(log_dur[0], 0.0, 4.5))), min=1.0).long()
        exp_enc, pos_feats = self.build_expansion_single(enc, durs)
        frames = self.decode_frames_voice(
            exp_enc,
            pos_feats,
            parts["dec_proj"],
            parts["dec_film"].view(-1, self.dec_loops, 2, self.dec_dim),
            dec_sk,
            dec_sv,
            f_mask=None,
        )
        wav = self.synthesize_waveform(frames)
        return durs, wav, frames


def c_stress(m: "ChotuV04Predictor") -> int:
    return m.stress_emb.num_embeddings


def c_tone(m: "ChotuV04Predictor") -> int:
    return m.tone_emb.num_embeddings
