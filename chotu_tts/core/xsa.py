"""Shared PyTorch neural building blocks for Chotu TTS v0.1-v0.5.

Includes:
  - RMSNorm, ChannelNorm1d
  - RotaryEmbedding & apply_rope
  - exclusive_self_attention_proj & ExclusiveSelfAttention (XSA / GQA)
  - SwiGLU (alias SwiGLUFFN)
  - FiLM (per-loop / per-block affine speaker conditioning)
  - LoRALinear
  - LoopedXSASWABlock (weight-tied K-loop XSA-SWA Transformer with streaming KV cache,
    optional per-loop FiLM, and optional per-loop LoRA)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class ChannelNorm1d(nn.Module):
    """Channels-first LayerNorm over dim=1 for [B, C, T] tensors (ONNX opset 17 safe)."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.channels = int(channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, self.channels, 1))
        self.bias = nn.Parameter(torch.zeros(1, self.channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply Rotary Position Embedding (RoPE) to x of shape [B, H, T, D_h]."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) generator for arbitrary position tensors."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        self.head_dim = int(head_dim)
        self.base = float(base)
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def cos_sin(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions.to(dtype=self.inv_freq.dtype).unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        return torch.cos(freqs).unsqueeze(0).unsqueeze(0), torch.sin(freqs).unsqueeze(0).unsqueeze(0)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        cos, sin = self.cos_sin(positions)
        return apply_rope(x, cos, sin)


def exclusive_self_attention_proj(y: torch.Tensor, v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exclusive Self-Attention (XSA) orthogonal projection removing self-value leakage.

    Computes:
      vn = v / (||v||_2 + eps)
      z  = y - <y, vn> * vn
    """
    v_norm = torch.sqrt(torch.sum(v * v, dim=-1, keepdim=True) + eps)
    vn = v / v_norm
    proj = torch.sum(y * vn, dim=-1, keepdim=True) * vn
    return y - proj


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network (used across Chotu v0.1-v0.5)."""

    def __init__(self, dim: int, hidden_dim: int | None = None, ffn_mult: int = 2) -> None:
        super().__init__()
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else int(dim * ffn_mult)
        self.w_gate_up = nn.Linear(self.dim, 2 * self.hidden_dim, bias=True)
        self.w_down = nn.Linear(self.hidden_dim, self.dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


SwiGLUFFN = SwiGLU


class FiLM(nn.Module):
    """Feature-wise Linear Modulation: maps conditioning vector -> (scale, shift) affine transform."""

    def __init__(self, cond_dim: int, feat_dim: int, hidden_dim: int = 32, zero_init: bool = True) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.feat_dim = int(feat_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.cond_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 2 * self.feat_dim),
        )
        if zero_init:
            nn.init.zeros_(self.net[2].weight)
            nn.init.zeros_(self.net[2].bias)

    def params(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale, shift = self.net(cond).chunk(2, dim=-1)
        return scale, shift

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.params(cond)
        if x.ndim == 3:
            if x.shape[-1] == self.feat_dim:
                return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
            if x.shape[1] == self.feat_dim:
                return x * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        return x * (1.0 + scale) + shift


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around nn.Linear (clean INT8 MatMul friendly)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 16,
        alpha: float | None = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.scale = (float(alpha) / self.rank) if (alpha is not None and self.rank > 0) else 1.0
        self.base = nn.Linear(self.in_features, self.out_features, bias=bias)
        if self.rank > 0:
            self.lora_a = nn.Linear(self.in_features, self.rank, bias=False)
            self.lora_b = nn.Linear(self.rank, self.out_features, bias=False)
            nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_b.weight)
        else:
            self.lora_a = None
            self.lora_b = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.lora_a is not None and self.lora_b is not None:
            out = out + self.lora_b(self.lora_a(x)) * self.scale
        return out


class ExclusiveSelfAttention(nn.Module):
    """Standalone Exclusive Self-Attention (XSA) with optional GQA and RoPE."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        num_kv_heads: int | None = None,
        window: int | None = None,
        lookahead: int = 0,
        use_rope: bool = True,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads) if num_kv_heads is not None else self.num_heads
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be a multiple of num_kv_heads")
        self.head_dim = self.dim // self.num_heads
        self.kv_repeat = self.num_heads // self.num_kv_heads
        self.window = window
        self.lookahead = int(lookahead)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(self.dim, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.dim, self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.dim, self.num_kv_heads * self.head_dim, bias=True)
        self.out_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.rope = RotaryEmbedding(self.head_dim, base=rope_base) if use_rope else None

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        device = x.device
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.rope is not None:
            pos = torch.arange(seq_len, device=device, dtype=torch.int64)
            cos, sin = self.rope.cos_sin(pos)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        if self.kv_repeat > 1:
            k = k.repeat_interleave(self.kv_repeat, dim=1)
            v = v.repeat_interleave(self.kv_repeat, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if self.window is not None:
            pos = torch.arange(seq_len, device=device, dtype=torch.int64)
            valid = (pos.unsqueeze(0) >= (pos.unsqueeze(1) - self.window + 1)) & (
                pos.unsqueeze(0) <= (pos.unsqueeze(1) + self.lookahead)
            )
            scores = scores.masked_fill(~valid.unsqueeze(0).unsqueeze(0), -1e9)
        if mask is not None:
            key_valid = mask.to(dtype=torch.bool).unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(~key_valid, -1e9)

        attn = torch.softmax(scores, dim=-1)
        y = torch.matmul(attn, v)
        z = exclusive_self_attention_proj(y, v)
        z = z.transpose(1, 2).contiguous().view(bsz, seq_len, self.dim)
        return self.out_proj(z)


class LoopedXSASWABlock(nn.Module):
    """Weight-tied K-loop XSA-SWA Transformer block with optional per-loop FiLM & LoRA.

    KV cache layout: float32[K, 2, B, H, W, D_h].
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_loops: int = 4,
        window: int = 24,
        lookahead: int = 2,
        ffn_mult: int = 2,
        rope_base: float = 10000.0,
        lora_rank: int = 0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        head_dim = dim // num_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even")

        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.num_loops = int(num_loops)
        self.window = int(window)
        self.lookahead = int(lookahead)
        self.lora_rank = int(lora_rank)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.loop_emb = nn.Parameter(torch.zeros(self.num_loops, 1, 1, self.dim))
        self.sink_k = nn.Parameter(
            torch.randn(self.num_loops, 1, self.num_heads, 1, self.head_dim) * 0.02
        )
        self.sink_v = nn.Parameter(
            torch.randn(self.num_loops, 1, self.num_heads, 1, self.head_dim) * 0.02
        )

        self.norm1 = nn.LayerNorm(self.dim)
        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=True)
        self.out_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.norm2 = nn.LayerNorm(self.dim)
        self.ffn = SwiGLU(self.dim, ffn_mult=ffn_mult)

        if self.lora_rank > 0:
            self.lora_qkv_a = nn.ModuleList(
                [nn.Linear(self.dim, self.lora_rank, bias=False) for _ in range(self.num_loops)]
            )
            self.lora_qkv_b = nn.ModuleList(
                [nn.Linear(self.lora_rank, 3 * self.dim, bias=False) for _ in range(self.num_loops)]
            )
            self.lora_out_a = nn.ModuleList(
                [nn.Linear(self.dim, self.lora_rank, bias=False) for _ in range(self.num_loops)]
            )
            self.lora_out_b = nn.ModuleList(
                [nn.Linear(self.lora_rank, self.dim, bias=False) for _ in range(self.num_loops)]
            )
            for k in range(self.num_loops):
                nn.init.kaiming_uniform_(self.lora_qkv_a[k].weight, a=math.sqrt(5))
                nn.init.zeros_(self.lora_qkv_b[k].weight)
                nn.init.kaiming_uniform_(self.lora_out_a[k].weight, a=math.sqrt(5))
                nn.init.zeros_(self.lora_out_b[k].weight)

        inv_freq = 1.0 / (
            rope_base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def init_kv_cache(
        self,
        batch_size: int = 1,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        dev = device if device is not None else self.loop_emb.device
        return torch.zeros(
            self.num_loops,
            2,
            batch_size,
            self.num_heads,
            self.window,
            self.head_dim,
            device=dev,
            dtype=dtype,
        )

    def _rope_cos_sin(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions.to(dtype=self.inv_freq.dtype).unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        return torch.cos(freqs).unsqueeze(0).unsqueeze(0), torch.sin(freqs).unsqueeze(0).unsqueeze(0)

    def _project_qkv(
        self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, loop_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h.shape
        qkv = self.qkv(h)
        if self.lora_rank > 0:
            qkv = qkv + self.lora_qkv_b[loop_idx](self.lora_qkv_a[loop_idx](h))
        qkv = qkv.view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q = apply_rope(qkv[:, :, 0].transpose(1, 2), cos, sin)
        k = apply_rope(qkv[:, :, 1].transpose(1, 2), cos, sin)
        v = qkv[:, :, 2].transpose(1, 2)
        return q, k, v

    def _project_out(self, z: torch.Tensor, loop_idx: int) -> torch.Tensor:
        y = self.out_proj(z)
        if self.lora_rank > 0:
            y = y + self.lora_out_b[loop_idx](self.lora_out_a[loop_idx](z))
        return y

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        film: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Full-sequence forward pass. film: optional [B, K, 2, D] -> (scale, shift) per loop."""
        bsz, seq_len, _ = x.shape
        device = x.device
        pos = torch.arange(seq_len, device=device, dtype=torch.int64)
        cos, sin = self._rope_cos_sin(pos)

        q_pos = pos.unsqueeze(1)
        k_pos = pos.unsqueeze(0)
        win_valid = (k_pos >= (q_pos - self.window + 1)) & (k_pos <= (q_pos + self.lookahead))
        sink_valid = torch.ones((seq_len, 1), device=device, dtype=torch.bool)
        valid = torch.cat((sink_valid, win_valid), dim=1).unsqueeze(0).unsqueeze(0)

        if mask is not None:
            key_pad = mask.to(dtype=torch.bool).unsqueeze(1).unsqueeze(2)
            sink_pad = torch.ones((bsz, 1, 1, 1), device=device, dtype=torch.bool)
            valid = valid & torch.cat((sink_pad, key_pad), dim=-1)

        neg_inf = torch.tensor(-1e9, device=device, dtype=x.dtype)
        zero = torch.tensor(0.0, device=device, dtype=x.dtype)
        attn_bias = torch.where(valid, zero, neg_inf)

        h = x
        for loop_idx in range(self.num_loops):
            h_in = self.norm1(h + self.loop_emb[loop_idx])
            if film is not None:
                sc = film[:, loop_idx, 0].unsqueeze(1)
                sh = film[:, loop_idx, 1].unsqueeze(1)
                h_in = h_in * (1.0 + sc) + sh

            q, k, v = self._project_qkv(h_in, cos, sin, loop_idx)
            sk = self.sink_k[loop_idx].expand(bsz, -1, -1, -1)
            sv = self.sink_v[loop_idx].expand(bsz, -1, -1, -1)
            k_full = torch.cat((sk, k), dim=2)
            v_full = torch.cat((sv, v), dim=2)

            scores = torch.matmul(q, k_full.transpose(-2, -1)) * self.scale
            attn = torch.softmax(scores + attn_bias, dim=-1)
            y = torch.matmul(attn, v_full)

            z = exclusive_self_attention_proj(y, v)
            z = z.transpose(1, 2).contiguous().view(bsz, seq_len, self.dim)
            h = h + self._project_out(z, loop_idx)
            h = h + self.ffn(self.norm2(h))

        return h

    def forward_step(
        self,
        x_chunk: torch.Tensor,
        kv_cache: torch.Tensor | None,
        pos_offset: torch.Tensor | int,
        commit_len: torch.Tensor | int | None = None,
        film: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact streaming step with fixed-window KV cache + optional per-loop FiLM."""
        bsz, chunk_len, _ = x_chunk.shape
        device = x_chunk.device

        if kv_cache is None:
            kv_cache = self.init_kv_cache(batch_size=bsz, device=device, dtype=x_chunk.dtype)

        pos_off_t = (
            torch.tensor([pos_offset], device=device, dtype=torch.int64)
            if isinstance(pos_offset, int)
            else pos_offset.reshape(1).to(device=device, dtype=torch.int64)
        )
        if commit_len is None:
            c_len_t = torch.sum(torch.ones_like(x_chunk[0, :, 0], dtype=torch.int64)).reshape(1)
        elif isinstance(commit_len, int):
            c_len_t = torch.tensor([commit_len], device=device, dtype=torch.int64)
        else:
            c_len_t = commit_len.reshape(1).to(device=device, dtype=torch.int64)

        chunk_pos = pos_off_t + torch.arange(chunk_len, device=device, dtype=torch.int64)
        cache_pos = pos_off_t - self.window + torch.arange(self.window, device=device, dtype=torch.int64)
        cos, sin = self._rope_cos_sin(chunk_pos)

        q_pos = chunk_pos.unsqueeze(1)
        k_cache_pos = cache_pos.unsqueeze(0)
        k_chunk_pos = chunk_pos.unsqueeze(0)

        sink_valid = torch.ones((chunk_len, 1), device=device, dtype=torch.bool)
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

        neg_inf = torch.tensor(-1e9, device=device, dtype=x_chunk.dtype)
        zero = torch.tensor(0.0, device=device, dtype=x_chunk.dtype)
        attn_bias = torch.where(valid, zero, neg_inf)

        c_end = c_len_t[0]
        h = x_chunk
        new_cache_layers: list[torch.Tensor] = []

        for loop_idx in range(self.num_loops):
            h_in = self.norm1(h + self.loop_emb[loop_idx])
            if film is not None:
                sc = film[:, loop_idx, 0].unsqueeze(1)
                sh = film[:, loop_idx, 1].unsqueeze(1)
                h_in = h_in * (1.0 + sc) + sh

            q, k, v = self._project_qkv(h_in, cos, sin, loop_idx)
            k_cache = kv_cache[loop_idx, 0]
            v_cache = kv_cache[loop_idx, 1]
            sk = self.sink_k[loop_idx].expand(bsz, -1, -1, -1)
            sv = self.sink_v[loop_idx].expand(bsz, -1, -1, -1)

            k_full = torch.cat((sk, k_cache, k), dim=2)
            v_full = torch.cat((sv, v_cache, v), dim=2)

            scores = torch.matmul(q, k_full.transpose(-2, -1)) * self.scale
            attn = torch.softmax(scores + attn_bias, dim=-1)
            y = torch.matmul(attn, v_full)

            z = exclusive_self_attention_proj(y, v)
            z = z.transpose(1, 2).contiguous().view(bsz, chunk_len, self.dim)
            h = h + self._project_out(z, loop_idx)
            h = h + self.ffn(self.norm2(h))

            k_new = torch.cat((k_cache, k[:, :, :c_end, :]), dim=2)[:, :, -self.window :, :]
            v_new = torch.cat((v_cache, v[:, :, :c_end, :]), dim=2)[:, :, -self.window :, :]
            new_cache_layers.append(torch.stack((k_new, v_new), dim=0))

        return h, torch.stack(new_cache_layers, dim=0), pos_off_t + c_len_t


__all__ = [
    "RMSNorm",
    "ChannelNorm1d",
    "RotaryEmbedding",
    "apply_rope",
    "exclusive_self_attention_proj",
    "ExclusiveSelfAttention",
    "SwiGLU",
    "SwiGLUFFN",
    "FiLM",
    "LoRALinear",
    "LoopedXSASWABlock",
]
