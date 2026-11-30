"""Chotu TTS v0.6 ReDimNet + CAM++ + CMVN + VAD-Gated ASP Voice Cloner.

Drop-in replacement for `EndToEndVoiceCloner` / `FullVoiceCloner` designed for
frozen `v06_best.pt` TTS (`~1.96M` params -> `~2.0-2.3 MB` INT8 ONNX, `< 10 ms`
CPU on a 3s clip, `0 ConvInteger` nodes):

  - `PhysicsFrontEnd86CMVN`: Inherits `PhysicsFrontEnd86` (ONNX opset-17 fixed DFT
    matrix, zero `rfft`) and applies per-clip CMVN on the 80 log-mel channels so
    microphone EQ & gain differences vanish while keeping the 6 physics channels
    (`Log-F0, ΔF0, Voicing, Energy, Tilt, Breathiness`) intact.
  - `ReDim2DStem`: Lightweight 2-layer 2D Conv stem on `[B, 1, 80, T]` (< 5K params,
    FP32 in ONNX -> 0 ConvInteger) reshaped `[B, 640, T]`, concatenated with 6-ch
    physics -> `Linear(646, 224) + LayerNorm + SiLU`.
  - `CAMBlock1D`: Context-Aware Masking 1D block (depthwise dilated `Conv1d` +
    Linear pointwise MLP + global/local context sigmoid gate).
  - `VADGatedASP`: Multi-head attentive statistics pooling with additive learned
    voicing+energy VAD bias so silence/unvoiced frames receive near-zero weight.
  - `ReDimCAMCloner` & `EndToEndReDimCAMCloner`: Surgical drop-in heads producing
    the exact 4-tuple `ClonerOutput(film_pack [B, 2786], style_tokens [B, 8, 192],
    prosody_stats [B, 16], spk_id [B, 192])` plus training-only `ws_proj [B, 256]`
    via `.forward_with_ws(...)`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from chotu_tts.v06.cloner import ClonerOutput, PhysicsFrontEnd86
from chotu_tts.v06.voicepack import (
    DEC_FILM_FLAT,
    DEC_SPK_DIM,
    ENC_SPK_DIM,
    FILM_PACK_DIM,
    PROSODY_DIM,
    SPK_ID_DIM,
    STYLE_TOKENS_SHAPE,
    VOC_FILM_FLAT,
)

_SPK_FILM_DIM: int = ENC_SPK_DIM + DEC_SPK_DIM  # 96 + 192 = 288
_REST_FILM_DIM: int = DEC_FILM_FLAT + VOC_FILM_FLAT + 2  # 1536 + 960 + 2 = 2498
assert _SPK_FILM_DIM + _REST_FILM_DIM == FILM_PACK_DIM


class PhysicsFrontEnd86CMVN(PhysicsFrontEnd86):
    """`PhysicsFrontEnd86` with per-clip CMVN on the 80 log-mel channels.

    Per-channel mean subtraction (`mel = mel - mel.mean(dim=-1, keepdim=True)`)
    removes static microphone EQ coloration and recording gain offsets while
    preserving the 6 physics channels (`[80:86]`) untouched.
    """

    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats, raw_prosody = super().forward(audio)
        mel = feats[:, : self.n_mels, :]
        mel = mel - mel.mean(dim=-1, keepdim=True)
        feats = torch.cat([mel, feats[:, self.n_mels :, :]], dim=1)
        return feats, raw_prosody


class ReDim2DStem(nn.Module):
    """Lightweight 2D-to-1D ReDimNet stem: `(mel [B, 80, T], phys [B, 6, T]) -> [B, T, out_dim]`."""

    def __init__(
        self,
        n_mels: int = 80,
        n_phys: int = 6,
        c1: int = 16,
        c2: int = 32,
        out_dim: int = 224,
    ) -> None:
        super().__init__()
        if n_mels % 4 != 0:
            raise ValueError(f"n_mels ({n_mels}) must be divisible by 4 for 2x stride-(2,1) 2D convs")
        self.n_mels = int(n_mels)
        self.n_phys = int(n_phys)
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.out_dim = int(out_dim)
        self.flat_2d_dim = self.c2 * (self.n_mels // 4)  # 32 * 20 = 640

        self.conv1 = nn.Conv2d(1, self.c1, kernel_size=3, stride=(2, 1), padding=1)
        self.gn1 = nn.GroupNorm(4, self.c1)
        self.conv2 = nn.Conv2d(self.c1, self.c2, kernel_size=3, stride=(2, 1), padding=1)
        self.gn2 = nn.GroupNorm(8, self.c2)

        self.proj = nn.Linear(self.flat_2d_dim + self.n_phys, self.out_dim)
        self.norm = nn.LayerNorm(self.out_dim)

    def forward(self, mel: torch.Tensor, phys: torch.Tensor) -> torch.Tensor:
        # mel: [B, 80, T], phys: [B, 6, T]
        h = F.silu(self.gn1(self.conv1(mel.unsqueeze(1))))  # [B, 16, 40, T]
        h = F.silu(self.gn2(self.conv2(h)))  # [B, 32, 20, T]
        bsz = h.shape[0]
        h_1d = h.reshape(bsz, self.flat_2d_dim, -1)  # [B, 640, T]
        fused = torch.cat([h_1d, phys], dim=1).transpose(1, 2)  # [B, T, 646]
        return F.silu(self.norm(self.proj(fused)))  # [B, T, 224]


class CAMBlock1D(nn.Module):
    """Context-Aware Masking (CAM++) 1D block with depthwise dilated Conv1d + Linear MLP (0 ConvInteger)."""

    def __init__(
        self,
        dim: int = 224,
        mlp_dim: int = 384,
        kernel_size: int = 5,
        dilation: int = 1,
        local_pool_kernel: int = 5,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.mlp_dim = int(mlp_dim)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.local_pool_kernel = int(local_pool_kernel)
        padding = (self.kernel_size - 1) * self.dilation // 2

        self.dwconv = nn.Conv1d(
            self.dim,
            self.dim,
            kernel_size=self.kernel_size,
            padding=padding,
            dilation=self.dilation,
            groups=self.dim,
        )
        self.norm = nn.LayerNorm(self.dim)
        self.pw1 = nn.Linear(self.dim, self.mlp_dim)
        self.pw2 = nn.Linear(self.mlp_dim, self.dim)
        self.cam_gate = nn.Linear(self.dim, self.dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.pw2(F.silu(self.pw1(self.norm(h))))

        global_ctx = h.mean(dim=1, keepdim=True)  # [B, 1, C]
        local_ctx = F.avg_pool1d(
            h.transpose(1, 2),
            kernel_size=self.local_pool_kernel,
            stride=1,
            padding=self.local_pool_kernel // 2,
        ).transpose(1, 2)  # [B, T, C]
        gate = torch.sigmoid(self.cam_gate(global_ctx + local_ctx))
        return x + h * gate


class VADGatedASP(nn.Module):
    """Multi-head Attentive Statistics Pooling with additive learned VAD (voicing + energy) bias."""

    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 4,
        attn_hidden: int = 128,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads

        self.attn = nn.Sequential(
            nn.Linear(self.dim, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, self.num_heads),
        )
        self.vad_bias = nn.Linear(2, self.num_heads)

    def forward(self, x: torch.Tensor, voicing_energy: torch.Tensor) -> torch.Tensor:
        # x: [B, T, dim], voicing_energy: [B, 2, T]
        bsz, t_len, _ = x.shape
        logits = self.attn(x) + self.vad_bias(voicing_energy.transpose(1, 2))  # [B, T, H]
        weights = F.softmax(logits, dim=1).unsqueeze(-1)  # [B, T, H, 1]

        x_heads = x.reshape(bsz, t_len, self.num_heads, self.head_dim)
        mean = (weights * x_heads).sum(dim=1)  # [B, H, D]
        var = (weights * (x_heads - mean.unsqueeze(1)).pow(2)).sum(dim=1)
        std = torch.sqrt(torch.clamp(var, min=1e-6))
        return torch.cat([mean.reshape(bsz, self.dim), std.reshape(bsz, self.dim)], dim=-1)  # [B, 2*dim]


class ReDimCAMCloner(nn.Module):
    """2D-to-1D ReDimNet + CAM++ + VAD-Gated ASP Voice Cloner (~1.96M params).

    Takes `[B, 86, T]` features from `PhysicsFrontEnd86CMVN` and outputs exact
    drop-in `ClonerOutput(film_pack [B, 2786], style_tokens [B, 8, 192],
    prosody_stats [B, 16], spk_id [B, 192])`.
    """

    def __init__(
        self,
        n_mels: int = 80,
        n_phys: int = 6,
        stem_c1: int = 16,
        stem_c2: int = 32,
        backbone_dim: int = 224,
        backbone_mlp_dim: int = 384,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        mfa_dim: int = 256,
        num_heads: int = 4,
        attn_hidden: int = 128,
        spk_head_hidden: int = 384,
        film_rest_rank: int = 32,
        ws_dim: int = 256,
    ) -> None:
        super().__init__()
        self.n_mels = int(n_mels)
        self.n_phys = int(n_phys)
        self.stem_c1 = int(stem_c1)
        self.stem_c2 = int(stem_c2)
        self.backbone_dim = int(backbone_dim)
        self.backbone_mlp_dim = int(backbone_mlp_dim)
        self.dilations = tuple(int(d) for d in dilations)
        self.mfa_dim = int(mfa_dim)
        self.num_heads = int(num_heads)
        self.attn_hidden = int(attn_hidden)
        self.spk_head_hidden = int(spk_head_hidden)
        self.film_rest_rank = int(film_rest_rank)
        self.ws_dim = int(ws_dim)

        self.stem = ReDim2DStem(
            n_mels=self.n_mels,
            n_phys=self.n_phys,
            c1=self.stem_c1,
            c2=self.stem_c2,
            out_dim=self.backbone_dim,
        )
        self.blocks = nn.ModuleList(
            [
                CAMBlock1D(
                    dim=self.backbone_dim,
                    mlp_dim=self.backbone_mlp_dim,
                    kernel_size=5,
                    dilation=d,
                )
                for d in self.dilations
            ]
        )
        self.mfa_proj = nn.Linear(len(self.dilations) * self.backbone_dim, self.mfa_dim)
        self.mfa_norm = nn.LayerNorm(self.mfa_dim)

        self.asp = VADGatedASP(
            dim=self.mfa_dim,
            num_heads=self.num_heads,
            attn_hidden=self.attn_hidden,
        )
        pooled_dim = 2 * self.mfa_dim  # 512

        # Surgical drop-in heads:
        # 1) Heavy dedicated head -> enc_spk[96] + dec_spk[192] = 288
        self.spk_film_head = nn.Sequential(
            nn.Linear(pooled_dim, self.spk_head_hidden),
            nn.SiLU(),
            nn.Linear(self.spk_head_hidden, _SPK_FILM_DIM),
        )
        # 2) Tiny rank-32 head -> dec_film[1536] + voc_film[960] + f0_dur[2] = 2498
        self.rest_film_head = nn.Sequential(
            nn.Linear(pooled_dim, self.film_rest_rank),
            nn.SiLU(),
            nn.Linear(self.film_rest_rank, _REST_FILM_DIM),
        )
        # 3) Prosody stats [16]
        self.prosody_head = nn.Linear(pooled_dim, PROSODY_DIM)
        # 4) Speaker ID [192] (L2-normalized Alkove target)
        self.spk_head = nn.Linear(pooled_dim, SPK_ID_DIM)
        # 5) Training-only WeSpeaker projection [256] (L2-normalized, omitted from ONNX forward)
        self.ws_proj = nn.Linear(pooled_dim, self.ws_dim)

    def get_config(self) -> dict[str, object]:
        return {
            "cloner_arch": "redim_cam",
            "n_mels": self.n_mels,
            "n_phys": self.n_phys,
            "stem_c1": self.stem_c1,
            "stem_c2": self.stem_c2,
            "backbone_dim": self.backbone_dim,
            "backbone_mlp_dim": self.backbone_mlp_dim,
            "dilations": list(self.dilations),
            "mfa_dim": self.mfa_dim,
            "num_heads": self.num_heads,
            "attn_hidden": self.attn_hidden,
            "spk_head_hidden": self.spk_head_hidden,
            "film_rest_rank": self.film_rest_rank,
            "ws_dim": self.ws_dim,
        }

    def _encode_pooled(self, feats: torch.Tensor) -> torch.Tensor:
        # feats: [B, 86, T]
        mel = feats[:, : self.n_mels, :]
        phys = feats[:, self.n_mels : self.n_mels + self.n_phys, :]
        voicing_energy = phys[:, 2:4, :]  # [voicing_proxy, rms_feat]

        x = self.stem(mel, phys)  # [B, T, 224]
        block_outs: list[torch.Tensor] = []
        for blk in self.blocks:
            x = blk(x)
            block_outs.append(x)

        mfa = self.mfa_norm(F.silu(self.mfa_proj(torch.cat(block_outs, dim=-1))))  # [B, T, 256]
        return self.asp(mfa, voicing_energy)  # [B, 512]

    def _heads_from_pooled(self, pooled: torch.Tensor) -> ClonerOutput:
        bsz = pooled.shape[0]
        spk_part = self.spk_film_head(pooled)  # [B, 288]
        rest_part = self.rest_film_head(pooled)  # [B, 2498]
        film_pack = torch.cat([spk_part, rest_part], dim=-1)  # [B, 2786]

        style_tokens = pooled.new_zeros((bsz, STYLE_TOKENS_SHAPE[0], STYLE_TOKENS_SHAPE[1]))  # [B, 8, 192]
        prosody_stats = self.prosody_head(pooled)  # [B, 16]
        spk_id = F.normalize(self.spk_head(pooled), dim=-1, eps=1e-6)  # [B, 192]
        return ClonerOutput(
            film_pack=film_pack,
            style_tokens=style_tokens,
            prosody_stats=prosody_stats,
            spk_id=spk_id,
        )

    def forward(self, feats: torch.Tensor) -> ClonerOutput:
        pooled = self._encode_pooled(feats)
        return self._heads_from_pooled(pooled)

    def forward_with_ws(self, feats: torch.Tensor) -> tuple[ClonerOutput, torch.Tensor]:
        """Training forward returning `(ClonerOutput, ws_emb [B, 256])`."""
        pooled = self._encode_pooled(feats)
        out = self._heads_from_pooled(pooled)
        ws_emb = F.normalize(self.ws_proj(pooled), dim=-1, eps=1e-6)
        return out, ws_emb


class EndToEndReDimCAMCloner(nn.Module):
    """End-to-end ONNX opset-17 ReDimCAM cloner: raw 16 kHz audio `[B, samples]` -> `ClonerOutput`."""

    INPUT_NAMES: tuple[str, ...] = ("audio",)
    OUTPUT_NAMES: tuple[str, ...] = ("film_pack", "style_tokens", "prosody_stats", "spk_id")

    def __init__(
        self,
        cloner: ReDimCAMCloner | None = None,
        frontend: PhysicsFrontEnd86CMVN | None = None,
    ) -> None:
        super().__init__()
        self.frontend = frontend if frontend is not None else PhysicsFrontEnd86CMVN()
        self.cloner = cloner if cloner is not None else ReDimCAMCloner()

    def get_config(self) -> dict[str, object]:
        return self.cloner.get_config()

    def forward(self, audio: torch.Tensor) -> ClonerOutput:
        feats, _raw_prosody = self.frontend(audio)
        return self.cloner(feats)

    def forward_with_ws(self, audio: torch.Tensor) -> tuple[ClonerOutput, torch.Tensor]:
        """Training forward returning `(ClonerOutput, ws_emb [B, 256])`."""
        feats, _raw_prosody = self.frontend(audio)
        return self.cloner.forward_with_ws(feats)


__all__ = [
    "PhysicsFrontEnd86CMVN",
    "ReDim2DStem",
    "CAMBlock1D",
    "VADGatedASP",
    "ReDimCAMCloner",
    "EndToEndReDimCAMCloner",
]
