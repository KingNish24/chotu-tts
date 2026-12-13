"""Chotu TTS v0.8-LR Architecture: 1-Step Latent GAN Refiner over v0.8 acoustics.

Adds a lightweight non-causal 1-step acoustic refiner (`ChotuLatentRefiner`, ~465K params)
between `ChotuV08Predictor` and `ChotuV07Vocoder`:
  - Operates on the 54-dim normalized acoustic latent `[mcep (48), bap (5), log_f0 (1)]`.
  - Conditioned on decoder hidden states `h_dec [B, T, 192]`, voicing probability `v_prob [B, T, 1]`,
    and speaker embedding `dec_spk [B, 192]` via rank-32 zero-init AdaLN inside 4 symmetric
    `k=5` `AdaLNConvNeXt1dBlock` layers.
  - Zero-initialized `out_proj` ensures exact step-0 identity with base `ChotuV08Model`
    when warm-started from `v08_joint_best.pt`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from chotu_tts.models.v07 import _extract_v06_pred_voc_dicts
from chotu_tts.models.v08 import ChotuV08Config, ChotuV08Model

LR_LATENT_DIM: int = 54  # 48 MCEP + 5 BAP + 1 log_F0
LR_STD_MIN: float = 0.05
LR_BAP_MIN: float = 0.0
LR_BAP_MAX: float = 1.0
LR_LF0_MIN: float = 3.85
LR_LF0_MAX: float = 6.2


@dataclass
class ChotuV08LRConfig(ChotuV08Config):
    """Configuration for Chotu TTS v0.8-LR (v0.8 base + 1-Step Latent GAN Refiner)."""

    lr_dim: int = 144
    lr_mid_dim: int = 288
    lr_num_blocks: int = 4
    lr_kernel_size: int = 5
    lr_adaln_rank: int = 32


class AdaLNConvNeXt1dBlock(nn.Module):
    """Symmetric ConvNeXt-1D block with parameter-free LayerNorm and rank-32 zero-init AdaLN."""

    def __init__(
        self,
        dim: int,
        mid_dim: int,
        kernel_size: int = 5,
        adaln_rank: int = 32,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.mid_dim = int(mid_dim)
        self.kernel_size = int(kernel_size)
        self.adaln_rank = int(adaln_rank)

        self.dwconv = nn.Conv1d(
            self.dim,
            self.dim,
            kernel_size=self.kernel_size,
            padding=self.kernel_size // 2,
            groups=self.dim,
        )
        self.norm = nn.LayerNorm(self.dim, elementwise_affine=False)
        self.adaln_down = nn.Linear(self.dim, self.adaln_rank, bias=False)
        self.adaln_up = nn.Linear(self.adaln_rank, 2 * self.dim)
        nn.init.zeros_(self.adaln_up.weight)
        nn.init.zeros_(self.adaln_up.bias)

        self.pw1 = nn.Linear(self.dim, self.mid_dim)
        self.pw2 = nn.Linear(self.mid_dim, self.dim)

    def forward(
        self,
        x: torch.Tensor,
        spk_cond: torch.Tensor,
        f_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mask_3d: torch.Tensor | None = None
        if f_mask is not None:
            mask_3d = f_mask.to(dtype=x.dtype).unsqueeze(-1)
            h_in = x * mask_3d
        else:
            h_in = x

        h = self.dwconv(h_in.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)

        scale, shift = self.adaln_up(F.silu(self.adaln_down(spk_cond))).chunk(2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        delta = self.pw2(F.gelu(self.pw1(h)))
        if mask_3d is not None:
            delta = delta * mask_3d
        return x + delta


class ChotuLatentRefiner(nn.Module):
    """1-step residual acoustic latent refiner over `[mcep (48), bap (5), log_f0 (1)]`."""

    latent_mean: torch.Tensor
    latent_std: torch.Tensor

    def __init__(
        self,
        latent_dim: int = LR_LATENT_DIM,
        dec_dim: int = 192,
        dim: int = 144,
        mid_dim: int = 288,
        num_blocks: int = 4,
        kernel_size: int = 5,
        adaln_rank: int = 32,
        n_mcep: int = 48,
        n_bap: int = 5,
    ) -> None:
        super().__init__()
        if n_mcep + n_bap + 1 != latent_dim:
            raise ValueError(
                f"n_mcep ({n_mcep}) + n_bap ({n_bap}) + 1 must equal latent_dim ({latent_dim})"
            )

        self.latent_dim = int(latent_dim)
        self.dec_dim = int(dec_dim)
        self.dim = int(dim)
        self.mid_dim = int(mid_dim)
        self.num_blocks = int(num_blocks)
        self.kernel_size = int(kernel_size)
        self.adaln_rank = int(adaln_rank)
        self.n_mcep = int(n_mcep)
        self.n_bap = int(n_bap)

        self.register_buffer("latent_mean", torch.zeros(self.latent_dim, dtype=torch.float32))
        self.register_buffer("latent_std", torch.ones(self.latent_dim, dtype=torch.float32))

        self.in_proj = nn.Linear(self.latent_dim + self.dec_dim + 1, self.dim)
        self.spk_proj = nn.Linear(self.dec_dim, self.dim)
        self.blocks = nn.ModuleList(
            [
                AdaLNConvNeXt1dBlock(
                    dim=self.dim,
                    mid_dim=self.mid_dim,
                    kernel_size=self.kernel_size,
                    adaln_rank=self.adaln_rank,
                )
                for _ in range(self.num_blocks)
            ]
        )
        self.out_norm = nn.LayerNorm(self.dim)
        self.out_proj = nn.Linear(self.dim, self.latent_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @torch.no_grad()
    def set_norm_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Set persistent normalization statistics, clamping `std >= 0.05`."""
        mean_1d = mean.detach().reshape(-1).to(device=self.latent_mean.device, dtype=self.latent_mean.dtype)
        std_1d = std.detach().reshape(-1).to(device=self.latent_std.device, dtype=self.latent_std.dtype)
        if mean_1d.shape != (self.latent_dim,) or std_1d.shape != (self.latent_dim,):
            raise ValueError(
                f"Expected mean/std of shape ({self.latent_dim},), got {tuple(mean_1d.shape)} and {tuple(std_1d.shape)}"
            )
        self.latent_mean.copy_(mean_1d)
        self.latent_std.copy_(std_1d.clamp(min=LR_STD_MIN))

    def pack_latent(
        self,
        mcep: torch.Tensor,
        bap: torch.Tensor,
        log_f0: torch.Tensor,
    ) -> torch.Tensor:
        """Pack `(mcep [B,T,48], bap [B,T,5], log_f0 [B,T] or [B,T,1])` -> `[B,T,54]`."""
        lf0_3d = log_f0.unsqueeze(-1) if log_f0.ndim == 2 else log_f0
        return torch.cat([mcep, bap, lf0_3d], dim=-1)

    def unpack_latent(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unpack `[B,T,54]` -> `(mcep [B,T,48], bap [B,T,5], log_f0 [B,T])`."""
        mcep = x[:, :, : self.n_mcep]
        bap = x[:, :, self.n_mcep : self.n_mcep + self.n_bap]
        log_f0 = x[:, :, -1]
        return mcep, bap, log_f0

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        mean = self.latent_mean.to(device=x.device, dtype=x.dtype)
        std = self.latent_std.to(device=x.device, dtype=x.dtype)
        return (x - mean) / std

    def denormalize(self, x_norm: torch.Tensor) -> torch.Tensor:
        mean = self.latent_mean.to(device=x_norm.device, dtype=x_norm.dtype)
        std = self.latent_std.to(device=x_norm.device, dtype=x_norm.dtype)
        return x_norm * std + mean

    def forward_norm(
        self,
        x_pred_norm: torch.Tensor,
        h_dec: torch.Tensor,
        dec_spk: torch.Tensor,
        v_prob: torch.Tensor,
        f_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Refine normalized latent `[B, T, 54]` with a single residual pass."""
        v_3d = v_prob.unsqueeze(-1) if v_prob.ndim == 2 else v_prob
        h = self.in_proj(torch.cat([x_pred_norm, h_dec, v_3d], dim=-1))
        spk_cond = F.silu(self.spk_proj(dec_spk))
        for blk in self.blocks:
            h = blk(h, spk_cond, f_mask=f_mask)
        delta = self.out_proj(self.out_norm(h))
        if f_mask is not None:
            delta = delta * f_mask.to(dtype=delta.dtype).unsqueeze(-1)
        return x_pred_norm + delta

    def forward(
        self,
        mcep_p: torch.Tensor,
        bap_p: torch.Tensor,
        lf0_p: torch.Tensor,
        v_prob_p: torch.Tensor,
        h_dec: torch.Tensor,
        dec_spk: torch.Tensor,
        f_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Refine acoustic predictions and return clamped `(mcep_out, bap_out, lf0_out)`."""
        x_pred = self.pack_latent(mcep_p, bap_p, lf0_p)
        x_pred_norm = self.normalize(x_pred)
        x_out_norm = self.forward_norm(x_pred_norm, h_dec, dec_spk, v_prob_p, f_mask=f_mask)
        x_out = self.denormalize(x_out_norm)
        mcep_out, bap_out, lf0_out = self.unpack_latent(x_out)
        bap_out = torch.clamp(bap_out, LR_BAP_MIN, LR_BAP_MAX)
        lf0_out = torch.clamp(lf0_out, LR_LF0_MIN, LR_LF0_MAX)
        return mcep_out, bap_out, lf0_out


class ChotuV08LRModel(ChotuV08Model):
    """Chotu TTS v0.8-LR model: `ChotuV08Predictor` + `ChotuLatentRefiner` + `ChotuV07Vocoder`."""

    config: ChotuV08LRConfig

    def __init__(self, config: ChotuV08LRConfig | None = None) -> None:
        cfg = config or ChotuV08LRConfig()
        super().__init__(cfg)
        self.refiner = ChotuLatentRefiner(
            latent_dim=LR_LATENT_DIM,
            dec_dim=self.config.dec_dim,
            dim=self.config.lr_dim,
            mid_dim=self.config.lr_mid_dim,
            num_blocks=self.config.lr_num_blocks,
            kernel_size=self.config.lr_kernel_size,
            adaln_rank=self.config.lr_adaln_rank,
            n_mcep=self.config.n_mcep,
            n_bap=self.config.n_bap,
        )

    def onnx_param_count(self) -> int:
        return super().onnx_param_count() + sum(p.numel() for p in self.refiner.parameters())

    def load_v08_checkpoint(
        self,
        ckpt_path: str | Path,
        strict_base: bool = True,
    ) -> dict[str, Any]:
        """Load `predictor` and `vocoder` weights from a v0.8 checkpoint, keeping fresh `refiner`."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        pred_sd, voc_sd = _extract_v06_pred_voc_dicts(ckpt)
        pred_res = self.predictor.load_state_dict(pred_sd, strict=strict_base)
        voc_res = self.vocoder.load_state_dict(voc_sd, strict=strict_base)
        return {
            "pred_missing": list(pred_res.missing_keys),
            "pred_unexpected": list(pred_res.unexpected_keys),
            "voc_missing": list(voc_res.missing_keys),
            "voc_unexpected": list(voc_res.unexpected_keys),
            "step": ckpt.get("step"),
            "version": ckpt.get("version"),
        }

    def synthesize_lr(
        self,
        ids: torch.Tensor,
        film_pack: torch.Tensor,
        style_tokens: torch.Tensor | None = None,
        prosody_stats: torch.Tensor | None = None,
        lang_id: torch.Tensor | int | None = None,
        dur_scale: float = 1.0,
        center_z: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run `predictor -> refiner (1 pass) -> vocoder` and return `(wav, acoustics_dict)`."""
        ids_1 = ids.unsqueeze(0) if ids.ndim == 1 else ids[:1]
        film_pack_1 = film_pack.unsqueeze(0) if film_pack.ndim == 1 else film_pack[:1]
        style_1 = (
            None
            if style_tokens is None
            else (style_tokens.unsqueeze(0) if style_tokens.ndim == 2 else style_tokens[:1])
        )
        prosody_1 = (
            None
            if prosody_stats is None
            else (prosody_stats.unsqueeze(0) if prosody_stats.ndim == 1 else prosody_stats[:1])
        )

        enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = self.predictor.unpack_conditioning(
            film_pack_1, prosody_stats=prosody_1
        )
        enc, log_dur_pred = self.predictor.encode_phonemes(
            ids_1,
            enc_spk,
            lang_id=lang_id,
            p_mask=None,
            dur_bias=dur_bias,
        )
        durs = torch.clamp(
            torch.round(torch.exp(torch.clamp(log_dur_pred[0], 0.0, 4.0)) * float(dur_scale)),
            min=1.0,
        ).long()
        exp_enc, pos_feats = self.predictor.build_expansion_single(enc, durs, frame_offset=0)
        log_f0_p, v_logit, mcep_p, bap_p, latent, h_dec = self.predictor.decode_frames(
            exp_enc,
            pos_feats,
            dec_spk,
            dec_film,
            style_tokens=style_1,
            lf0_bias=lf0_bias,
            f_mask=None,
            style_dropout_p=0.0,
            prosody_stats=prosody_1,
            center_z=center_z,
        )
        v_prob = torch.sigmoid(v_logit)
        log_f0_p = torch.clamp(log_f0_p, LR_LF0_MIN, LR_LF0_MAX)

        mcep_out, bap_out, lf0_out = self.refiner(
            mcep_p,
            bap_p,
            log_f0_p,
            v_prob,
            h_dec,
            dec_spk,
            f_mask=None,
        )
        wav = self.vocoder(lf0_out, v_prob, mcep_out, bap_out, latent, voc_film=voc_film)
        return wav, {
            "mcep": mcep_out,
            "bap": bap_out,
            "log_f0": lf0_out,
            "voicing": v_prob,
        }


__all__ = [
    "LR_LATENT_DIM",
    "LR_STD_MIN",
    "LR_BAP_MIN",
    "LR_BAP_MAX",
    "LR_LF0_MIN",
    "LR_LF0_MAX",
    "ChotuV08LRConfig",
    "AdaLNConvNeXt1dBlock",
    "ChotuLatentRefiner",
    "ChotuV08LRModel",
]
