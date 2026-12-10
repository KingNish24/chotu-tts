"""Chotu TTS v0.7 Voice Cloner: ReDimCAM + StyleExtractor + Sharp WK-F0 CMVN Frontend.

Upgrades v0.6's `EndToEndReDimCAMCloner` while preserving 100% `.chotuvp` VoicePack layout
and ONNX opset-17 compatibility (0 `rfft`, 0 `ConvInteger`):

  1. `PhysicsFrontEnd86CMVNv07`: sharpens Wiener-Khinchin F0 softmax temperature from `18.0 -> 40.0`
     so low-F0 voices no longer drift +20 Hz toward the lag grid center, while preserving per-clip
     80-ch log-mel CMVN and 16-d `raw_prosody`.
  2. `StyleExtractor`: 8 learnable queries cross-attending over multi-scale `mfa [B, T, 256]` to
     emit real `style_tokens [B, 8, 192]` (replacing v0.6's detached zeros).
  3. `ReDimCAMClonerV07` & `EndToEndReDimCAMClonerV07`: combines explicit `raw_prosody` from the
     physics frontend with a learned residual (`raw_prosody + 0.1 * prosody_head(pooled)`) so
     `DirectPitchHead` receives anchored speaker F0 mean/std/voicing/tilt/breathiness.
  4. `load_v06_cloner_into_v07`: surgical warmstart from v0.6 ReDimCAM cloner checkpoints.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from chotu_tts.v06.cloner import ClonerOutput
from chotu_tts.v06.redim_cloner import PhysicsFrontEnd86CMVN, ReDimCAMCloner
from chotu_tts.v06.voicepack import STYLE_TOKENS_SHAPE


class PhysicsFrontEnd86CMVNv07(PhysicsFrontEnd86CMVN):
    """ONNX opset-17 fixed-DFT 86-ch CMVN frontend with sharper WK-F0 softmax temperature (`40.0`)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        f_min: float = 40.0,
        f_max: float = 7600.0,
        n_f0_bins: int = 64,
        f0_min: float = 75.0,
        f0_max: float = 500.0,
        wk_f0_temp: float = 40.0,
    ) -> None:
        super().__init__(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            n_f0_bins=n_f0_bins,
            f0_min=f0_min,
            f0_max=f0_max,
        )
        self.wk_f0_temp = float(wk_f0_temp)

        # Exact Hann-window autocorrelation at the WK-F0 lag grid (clamped >= 0.25) with a
        # Praat-style octave cost (1 + 0.12 * log2(lag / lag_min)) to remove the window-taper
        # bias that causes octave-up errors on deep male voices without pulling female voices
        # down to subharmonics (2*T0). persistent=False keeps strict=True checkpoint loading
        # backward compatible while ONNX export still bakes win_ac as a constant initializer.
        win = torch.hann_window(self.n_fft, periodic=False, dtype=torch.float64)
        win_energy = float((win * win).sum().item())
        lags = float(self.sample_rate) / torch.exp(self.log_f0_grid.view(-1).to(torch.float64))
        win_ac_vals = [
            max(
                float((win[: self.n_fft - lag_i] * win[lag_i:]).sum().item()) / win_energy
                if lag_i < self.n_fft
                else 0.0,
                0.25,
            )
            for lag_i in (int(round(lag_f)) for lag_f in lags.tolist())
        ]
        log2_lag_ratio = torch.log2(lags / lags.min()).to(torch.float32)
        octave_cost = 1.0 + 0.12 * log2_lag_ratio
        win_ac = (torch.tensor(win_ac_vals, dtype=torch.float32) * octave_cost).view(1, 1, self.n_f0_bins)
        self.register_buffer("win_ac", win_ac, persistent=False)

    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # audio: [B, samples] float32 at 16 kHz (0 rfft, fixed DFT Conv1d)
        x = audio.unsqueeze(1)  # [B, 1, N]
        spec = F.conv1d(x, self.dft_weight, stride=self.hop_length, padding=self.n_fft // 2)
        real = spec[:, : self.n_bins, :]
        imag = spec[:, self.n_bins :, :]
        power = real * real + imag * imag  # [B, 201, T]

        # 1) 80 Log-Mel channels (utterance-normalized + per-clip CMVN)
        mel = torch.matmul(power.transpose(1, 2), self.mel_fb).transpose(1, 2)
        log_mel = torch.log(torch.clamp(mel, min=1e-5))
        mel_mean = log_mel.mean(dim=(1, 2), keepdim=True)
        mel_std = torch.sqrt(((log_mel - mel_mean) ** 2).mean(dim=(1, 2), keepdim=True) + 1e-6)
        norm_mel = (log_mel - mel_mean) / mel_std
        norm_mel = norm_mel - norm_mel.mean(dim=-1, keepdim=True)

        # 2) RMS energy channel
        tot_power = (power * self.ac0_weights).sum(dim=1, keepdim=True)
        rms = torch.sqrt(tot_power / float(self.n_fft * self.n_fft) + 1e-8)
        log_rms = torch.log(rms + 1e-5)
        rms_mean = log_rms.mean(dim=-1, keepdim=True)
        rms_std = torch.sqrt(((log_rms - rms_mean) ** 2).mean(dim=-1, keepdim=True) + 1e-6)
        rms_feat = (log_rms - rms_mean) / rms_std

        # 3) Wiener-Khinchin autocorrelation -> octave-safe sharp WK-F0 proxy + Voicing proxy
        ac_lags = torch.matmul(power.transpose(1, 2), self.ac_basis)
        norm_ac = (ac_lags / torch.clamp(tot_power.transpose(1, 2), min=1e-6)) / self.win_ac
        peak_ac = norm_ac.max(dim=-1).values.unsqueeze(1)
        ac_prob = F.softmax(norm_ac * self.wk_f0_temp, dim=-1)
        log_f0 = (ac_prob * self.log_f0_grid).sum(dim=-1).unsqueeze(1)

        voicing_proxy = torch.sigmoid((peak_ac - 0.25) * 10.0) * torch.sigmoid((log_rms - (rms_mean - 0.5)) * 4.0)
        lf0_norm = (log_f0 - 4.95303) / 0.32925
        lf0_feat = lf0_norm * voicing_proxy

        # 4) Delta Log-F0
        delta_lf0 = F.pad(lf0_feat[:, :, 1:] - lf0_feat[:, :, :-1], (1, 0))

        # 5) Spectral Tilt (high mel - low mel)
        tilt = log_mel[:, 50:, :].mean(dim=1, keepdim=True) - log_mel[:, :20, :].mean(dim=1, keepdim=True)
        tilt_mean = tilt.mean(dim=-1, keepdim=True)
        tilt_std = torch.sqrt(((tilt - tilt_mean) ** 2).mean(dim=-1, keepdim=True) + 1e-6)
        tilt_feat = (tilt - tilt_mean) / tilt_std

        # 6) High-Frequency Breathiness (> 3.5 kHz log energy ratio)
        hf_power = (power * self.hf_mask).sum(dim=1, keepdim=True)
        breath = torch.log(hf_power + 1e-6) - torch.log(tot_power + 1e-6)
        breath_mean = breath.mean(dim=-1, keepdim=True)
        breath_std = torch.sqrt(((breath - breath_mean) ** 2).mean(dim=-1, keepdim=True) + 1e-6)
        breath_feat = (breath - breath_mean) / breath_std

        feats = torch.cat(
            [norm_mel, lf0_feat, delta_lf0, voicing_proxy, rms_feat, tilt_feat, breath_feat],
            dim=1,
        )  # [B, 86, T]

        # Utterance-level 16-d raw_prosody statistics (100% vectorized, ONNX opset-17 safe)
        v_w = voicing_proxy / (voicing_proxy.sum(dim=-1, keepdim=True) + 1e-5)
        f0_m = (lf0_norm * v_w).sum(dim=-1)
        f0_s = torch.sqrt((((lf0_norm - f0_m.unsqueeze(-1)) ** 2) * v_w).sum(dim=-1) + 1e-6)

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

        e_m = rms_mean.squeeze(-1)
        e_s = rms_std.squeeze(-1)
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


class StyleExtractor(nn.Module):
    """8-query multi-head cross-attention over MFA features `[B, T, 256]` -> `style_tokens [B, 8, 192]`.

    100% Linear/MatMul (ONNX opset-17 clean, 0 ConvInteger).
    """

    def __init__(
        self,
        mfa_dim: int = 256,
        num_tokens: int = STYLE_TOKENS_SHAPE[0],
        style_dim: int = STYLE_TOKENS_SHAPE[1],
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if style_dim % num_heads != 0:
            raise ValueError(f"style_dim ({style_dim}) must be divisible by num_heads ({num_heads})")
        self.mfa_dim = int(mfa_dim)
        self.num_tokens = int(num_tokens)
        self.style_dim = int(style_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.style_dim // self.num_heads
        self.scale = self.head_dim**-0.5

        self.queries = nn.Parameter(torch.randn(1, self.num_tokens, self.style_dim) * 0.02)
        self.q_norm = nn.LayerNorm(self.style_dim)
        self.kv_norm = nn.LayerNorm(self.mfa_dim)
        self.q_proj = nn.Linear(self.style_dim, self.style_dim)
        self.k_proj = nn.Linear(self.mfa_dim, self.style_dim)
        self.v_proj = nn.Linear(self.mfa_dim, self.style_dim)
        self.out_proj = nn.Linear(self.style_dim, self.style_dim)
        self.out_norm = nn.LayerNorm(self.style_dim)

    def forward(self, mfa: torch.Tensor) -> torch.Tensor:
        # mfa: [B, T, mfa_dim]
        bsz, t_len, _ = mfa.shape
        q_in = self.q_norm(self.queries.expand(bsz, -1, -1))
        kv_in = self.kv_norm(mfa)

        q = self.q_proj(q_in).reshape(bsz, self.num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).reshape(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).reshape(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)

        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, self.num_tokens, self.style_dim)
        return self.out_norm(self.queries + self.out_proj(out))


class ReDimCAMClonerV07(ReDimCAMCloner):
    """Chotu v0.7 ReDimCAM cloner emitting live `style_tokens [B, 8, 192]` and physics-anchored `prosody_stats [B, 16]`."""

    def __init__(
        self,
        num_style_tokens: int = STYLE_TOKENS_SHAPE[0],
        style_dim: int = STYLE_TOKENS_SHAPE[1],
        style_heads: int = 4,
        prosody_residual_scale: float = 0.1,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.num_style_tokens = int(num_style_tokens)
        self.style_dim = int(style_dim)
        self.style_heads = int(style_heads)
        self.prosody_residual_scale = float(prosody_residual_scale)
        self.style_extractor = StyleExtractor(
            mfa_dim=self.mfa_dim,
            num_tokens=self.num_style_tokens,
            style_dim=self.style_dim,
            num_heads=self.style_heads,
        )

    def get_config(self) -> dict[str, object]:
        cfg = super().get_config()
        cfg["cloner_arch"] = "redim_cam_v07"
        cfg["num_style_tokens"] = self.num_style_tokens
        cfg["style_dim"] = self.style_dim
        cfg["style_heads"] = self.style_heads
        cfg["prosody_residual_scale"] = self.prosody_residual_scale
        return cfg

    def _encode_mfa_and_pooled(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mel = feats[:, : self.n_mels, :]
        phys = feats[:, self.n_mels : self.n_mels + self.n_phys, :]
        voicing_energy = phys[:, 2:4, :]

        x = self.stem(mel, phys)
        block_outs: list[torch.Tensor] = []
        for blk in self.blocks:
            x = blk(x)
            block_outs.append(x)

        mfa = self.mfa_norm(F.silu(self.mfa_proj(torch.cat(block_outs, dim=-1))))
        pooled = self.asp(mfa, voicing_energy)
        return mfa, pooled

    def _heads_from_mfa_and_pooled(
        self,
        mfa: torch.Tensor,
        pooled: torch.Tensor,
        raw_prosody: torch.Tensor | None = None,
    ) -> ClonerOutput:
        spk_part = self.spk_film_head(pooled)
        rest_part = self.rest_film_head(pooled)
        film_pack = torch.cat([spk_part, rest_part], dim=-1)

        style_tokens = self.style_extractor(mfa)
        if raw_prosody is not None:
            prosody_stats = raw_prosody + self.prosody_residual_scale * self.prosody_head(pooled)
        else:
            prosody_stats = self.prosody_head(pooled)

        spk_id = F.normalize(self.spk_head(pooled), dim=-1, eps=1e-6)
        return ClonerOutput(
            film_pack=film_pack,
            style_tokens=style_tokens,
            prosody_stats=prosody_stats,
            spk_id=spk_id,
        )

    def forward(self, feats: torch.Tensor, raw_prosody: torch.Tensor | None = None) -> ClonerOutput:
        mfa, pooled = self._encode_mfa_and_pooled(feats)
        return self._heads_from_mfa_and_pooled(mfa, pooled, raw_prosody=raw_prosody)

    def forward_with_ws(
        self, feats: torch.Tensor, raw_prosody: torch.Tensor | None = None
    ) -> tuple[ClonerOutput, torch.Tensor]:
        """Training forward returning `(ClonerOutput, ws_emb [B, 256])`."""
        mfa, pooled = self._encode_mfa_and_pooled(feats)
        out = self._heads_from_mfa_and_pooled(mfa, pooled, raw_prosody=raw_prosody)
        ws_emb = F.normalize(self.ws_proj(pooled), dim=-1, eps=1e-6)
        return out, ws_emb


class EndToEndReDimCAMClonerV07(nn.Module):
    """End-to-end ONNX opset-17 Chotu v0.7 Cloner: raw 16 kHz audio `[B, samples]` -> `ClonerOutput`."""

    INPUT_NAMES: tuple[str, ...] = ("audio",)
    OUTPUT_NAMES: tuple[str, ...] = ("film_pack", "style_tokens", "prosody_stats", "spk_id")

    def __init__(
        self,
        cloner: ReDimCAMClonerV07 | None = None,
        frontend: PhysicsFrontEnd86CMVNv07 | None = None,
    ) -> None:
        super().__init__()
        self.frontend = frontend if frontend is not None else PhysicsFrontEnd86CMVNv07()
        self.cloner = cloner if cloner is not None else ReDimCAMClonerV07()

    def get_config(self) -> dict[str, object]:
        cfg = self.cloner.get_config()
        cfg["wk_f0_temp"] = self.frontend.wk_f0_temp
        return cfg

    def forward(self, audio: torch.Tensor) -> ClonerOutput:
        feats, raw_prosody = self.frontend(audio)
        return self.cloner(feats, raw_prosody=raw_prosody)

    def forward_with_ws(self, audio: torch.Tensor) -> tuple[ClonerOutput, torch.Tensor]:
        """Training forward returning `(ClonerOutput, ws_emb [B, 256])`."""
        feats, raw_prosody = self.frontend(audio)
        return self.cloner.forward_with_ws(feats, raw_prosody=raw_prosody)


def load_v06_cloner_into_v07(
    cloner_v07: ReDimCAMClonerV07 | EndToEndReDimCAMClonerV07,
    v06_cloner_state: dict[str, Any],
) -> dict[str, Any]:
    """Surgical warmstart loading all matching v0.6 ReDimCAM cloner weights into v0.7.

    Supports raw `state_dict` or checkpoint dicts (`cloner_state_dict`, `state_dict`, `model_state_dict`),
    and automatically aligns `cloner.` prefixes between `ReDimCAMCloner` and `EndToEndReDimCAMCloner`.
    """
    if "cloner_state_dict" in v06_cloner_state:
        raw_sd: dict[str, torch.Tensor] = dict(v06_cloner_state["cloner_state_dict"])
    else:
        raw_sd = dict(v06_cloner_state.get("state_dict", v06_cloner_state.get("model_state_dict", v06_cloner_state)))

    own_sd = cloner_v07.state_dict()
    is_e2e = isinstance(cloner_v07, EndToEndReDimCAMClonerV07)
    has_cloner_prefix = any(k.startswith("cloner.") for k in raw_sd)

    loaded: list[str] = []
    skipped: list[str] = []
    touched_own: set[str] = set()

    with torch.no_grad():
        for k, v in raw_sd.items():
            target_k = k
            if is_e2e and not has_cloner_prefix and f"cloner.{k}" in own_sd:
                target_k = f"cloner.{k}"
            elif (not is_e2e) and k.startswith("cloner.") and k[len("cloner.") :] in own_sd:
                target_k = k[len("cloner.") :]

            if target_k in own_sd and own_sd[target_k].shape == v.shape:
                own_sd[target_k].copy_(v)
                loaded.append(target_k)
                touched_own.add(target_k)
            else:
                skipped.append(k)

    new_keys = sorted(set(own_sd.keys()) - touched_own)
    return {
        "loaded": loaded,
        "new": new_keys,
        "skipped": skipped,
    }


__all__ = [
    "PhysicsFrontEnd86CMVNv07",
    "StyleExtractor",
    "ReDimCAMClonerV07",
    "EndToEndReDimCAMClonerV07",
    "load_v06_cloner_into_v07",
]
