"""Chotu TTS v0.7 Architecture: True AdaLN, DirectPitchHead, Active StyleCrossAttention & 48-MCEP AdaIN Vocoder.

Upgrades v0.6 while preserving 100% binary compatibility with the 8.9 KiB `.chotuvp` VoicePack
(`film_pack [B, 2786]`, `style_tokens [B, 8, 192]`, `prosody_stats [B, 16]`, `spk_id [B, 192]`):

  1. DirectPitchHead: anchors `log_f0` directly to explicit speaker F0 mean & scale from
     `prosody_stats` (`f0_mean`, `f0_std`, `voicing`, `tilt`, `breathiness`) + learned residual,
     and predicts `v_logit` alongside it.
  2. True AdaLN Decoder (`LoopedXSASWABlockAdaLN`): removes fallback `LayerNorm` affine weights
     (`elementwise_affine=False`) on both `norm1` and `norm2` so `dec_film [B, 4, 2, 192]` owns
     100% of decoder scale/shift modulation.
  3. Active StyleCrossAttention: non-zero `out_proj` initialization (`std=0.01`) so gradients flow
     immediately from step 0 into `style_tokens [B, 8, 192]` with `style_dropout_p` support.
  4. 48-MCEP + True AdaIN Vocoder (`ChotuV07Vocoder`): upgrades 36 -> 48 MCEP for sharper 4-12 kHz
     formants and replaces affine `ChannelNorm1d` in the 4 `CausalConvNeXt1dBlock` layers with
     parameter-free `AdaChannelNorm1d` driven by `voc_film [B, 4, 2, 120]`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from chotu_tts.core.aligner import MASAligner
from chotu_tts.core.dsp import (
    FS,
    LATENT_DIM,
    N_BAP,
    N_BINS_512,
    N_FFT_512,
    N_MCEP,
    DSPNeuralVocoder,
    make_mel_basis,
    make_phi_min_36,
)
from chotu_tts.core.xsa import ChannelNorm1d, LoopedXSASWABlock, exclusive_self_attention_proj
from chotu_tts.models.v06 import (
    V06_STREAMING_INPUT_NAMES,
    V06_STREAMING_OUTPUT_NAMES,
    ChotuV06Config,
    ChotuV06Predictor,
)

N_MCEP_V07: int = 48

V07_STREAMING_INPUT_NAMES: tuple[str, ...] = V06_STREAMING_INPUT_NAMES
V07_STREAMING_OUTPUT_NAMES: tuple[str, ...] = V06_STREAMING_OUTPUT_NAMES


@dataclass
class ChotuV07Config(ChotuV06Config):
    """Configuration for Chotu TTS v0.7 (inherits v0.6 dims + 48-MCEP, True AdaLN, DirectPitchHead, AdaIN)."""

    n_mcep: int = N_MCEP_V07
    use_true_adaln: bool = True
    use_direct_pitch_head: bool = True
    use_voc_adain: bool = True


class AdaChannelNorm1d(nn.Module):
    """Parameter-free channels-first Instance/Channel Norm for Vocoder AdaIN (`elementwise_affine=False`)."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.channels = int(channels)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps)


class LoopedXSASWABlockAdaLN(LoopedXSASWABlock):
    """LoopedXSASWABlock with True AdaLN (`elementwise_affine=False`) driven by `dec_film` on `norm1` & `norm2`."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.norm1 = nn.LayerNorm(self.dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(self.dim, elementwise_affine=False)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        film: torch.Tensor | None = None,
    ) -> torch.Tensor:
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
            sc = film[:, loop_idx, 0].unsqueeze(1) if film is not None else None
            sh = film[:, loop_idx, 1].unsqueeze(1) if film is not None else None
            if sc is not None and sh is not None:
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

            h_ffn = self.norm2(h)
            if sc is not None and sh is not None:
                h_ffn = h_ffn * (1.0 + sc) + sh
            h = h + self.ffn(h_ffn)

        return h

    def forward_step(
        self,
        x_chunk: torch.Tensor,
        kv_cache: torch.Tensor | None,
        pos_offset: torch.Tensor | int,
        commit_len: torch.Tensor | int | None = None,
        film: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        chunk_valid = (k_chunk_pos >= (q_pos - self.window + 1)) & (k_chunk_pos <= (q_pos + self.lookahead))
        valid = torch.cat((sink_valid, cache_valid, chunk_valid), dim=1).unsqueeze(0).unsqueeze(0)

        neg_inf = torch.tensor(-1e9, device=device, dtype=x_chunk.dtype)
        zero = torch.tensor(0.0, device=device, dtype=x_chunk.dtype)
        attn_bias = torch.where(valid, zero, neg_inf)

        c_end = c_len_t[0]
        h = x_chunk
        new_cache_layers: list[torch.Tensor] = []

        for loop_idx in range(self.num_loops):
            h_in = self.norm1(h + self.loop_emb[loop_idx])
            sc = film[:, loop_idx, 0].unsqueeze(1) if film is not None else None
            sh = film[:, loop_idx, 1].unsqueeze(1) if film is not None else None
            if sc is not None and sh is not None:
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

            h_ffn = self.norm2(h)
            if sc is not None and sh is not None:
                h_ffn = h_ffn * (1.0 + sc) + sh
            h = h + self.ffn(h_ffn)

            k_new = torch.cat((k_cache, k[:, :, :c_end, :]), dim=2)[:, :, -self.window :, :]
            v_new = torch.cat((v_cache, v[:, :, :c_end, :]), dim=2)[:, :, -self.window :, :]
            new_cache_layers.append(torch.stack((k_new, v_new), dim=0))

        return h, torch.stack(new_cache_layers, dim=0), pos_off_t + c_len_t

    forward_stream = forward_step


class DirectPitchHead(nn.Module):
    """Explicit speaker-anchored pitch & voicing head driven by `prosody_stats [B, 16]`.

    Extracts 5 explicit normalized prosody channels from `prosody_stats`:
      - index 0: `f0_mean` (speaker normalized log-F0 mean)
      - index 1: `f0_std`  (speaker normalized log-F0 std)
      - index 7: `voicing` (voiced frame ratio)
      - index 13: `tilt`   (spectral tilt)
      - index 14: `breathiness` (HF energy ratio)

    Anchors `log_f0` directly to the speaker's F0 mean & scale + learned residual from `(h, prosody_5)`.
    """

    N_PROSODY_FEATS: int = 5

    def __init__(self, dec_dim: int = 192, hidden_dim: int = 32) -> None:
        super().__init__()
        self.dec_dim = int(dec_dim)
        self.hidden_dim = int(hidden_dim)
        self.f0_net = nn.Sequential(
            nn.Linear(self.dec_dim + self.N_PROSODY_FEATS, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 1),
        )
        self.v_head = nn.Linear(self.dec_dim, 1)

    def forward(
        self,
        h: torch.Tensor,
        prosody_stats: torch.Tensor | None,
        lf0_mean: torch.Tensor,
        lf0_std: torch.Tensor,
        lf0_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, t_len, _ = h.shape
        if prosody_stats is None:
            p_sel = h.new_zeros((bsz, self.N_PROSODY_FEATS))
        else:
            # ONNX opset-17 friendly Slice + Concat: [f0_m, f0_s, v_ratio, tilt_m, breath_m]
            p_sel = torch.cat(
                [prosody_stats[:, 0:2], prosody_stats[:, 7:8], prosody_stats[:, 13:15]],
                dim=-1,
            )

        p_exp = p_sel.unsqueeze(1).expand(-1, t_len, -1)
        z_f0 = self.f0_net(torch.cat([h, p_exp], dim=-1)).squeeze(-1)

        spk_lf0_mean = p_sel[:, 0:1] * lf0_std + lf0_mean
        spk_lf0_std = torch.clamp(torch.abs(p_sel[:, 1:2]) * lf0_std, min=0.05, max=0.60)
        log_f0 = z_f0 * spk_lf0_std + spk_lf0_mean
        if lf0_bias is not None:
            log_f0 = log_f0 + lf0_bias

        v_logit = self.v_head(h).squeeze(-1)
        return log_f0, v_logit


class ChotuV07Vocoder(DSPNeuralVocoder):
    """Chotu v0.7 48-MCEP DSP Neural Vocoder with True AdaIN driven by `voc_film [B, 4, 2, 120]`.

    Supports both full-utterance `forward(...)` and streaming `forward_stream(...)`
    (512-pt radix-16x32 harmonic+noise COLA OLA, hop=300, 0 ConvInteger).
    """

    def __init__(
        self,
        n_mcep: int = N_MCEP_V07,
        use_adain: bool = True,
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
        super().__init__(
            dim=dim,
            mid_dim=mid_dim,
            head_mid=head_mid,
            latent_dim=latent_dim,
            lookahead=lookahead,
            noise_bank_len=noise_bank_len,
            seed=seed,
            silence_gate_thresh=silence_gate_thresh,
            silence_gate_slope=silence_gate_slope,
        )
        self.n_mcep = int(n_mcep)
        self.use_adain = bool(use_adain)
        if self.n_mcep != N_MCEP:
            self.in_ch = 1 + 1 + self.n_mcep + N_BAP + self.latent_dim
            self.stem = nn.Sequential(
                nn.Conv1d(self.in_ch, self.dim, kernel_size=5, padding=0),
                ChannelNorm1d(self.dim),
            )
            phi_syn, _ = make_mel_basis(N_BINS_512, self.n_mcep, FS)
            phi_min = make_phi_min_36(phi_syn, N_FFT_512)
            self.register_buffer("phi_syn", torch.from_numpy(phi_syn))
            self.register_buffer("phi_min_36", torch.from_numpy(phi_min))

        if self.use_adain:
            for blk in self.blocks:
                blk.norm = AdaChannelNorm1d(self.dim)

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg["n_mcep"] = self.n_mcep
        cfg["use_adain"] = self.use_adain
        return cfg


class ChotuV07Predictor(ChotuV06Predictor):
    """Chotu TTS v0.7 Predictor: True AdaLN decoder + DirectPitchHead + active StyleCrossAttention + 48-MCEP."""

    def __init__(self, cfg: dict | ChotuV07Config | None = None) -> None:
        if cfg is None:
            cfg_obj = ChotuV07Config()
            cfg_dict = asdict(cfg_obj)
        elif isinstance(cfg, ChotuV07Config):
            cfg_dict = asdict(cfg)
        else:
            cfg_dict = dict(cfg)
            cfg_dict.setdefault("n_mcep", N_MCEP_V07)
            cfg_dict.setdefault("use_true_adaln", True)
            cfg_dict.setdefault("use_direct_pitch_head", True)

        super().__init__(cfg_dict)
        self.use_true_adaln = bool(cfg_dict.get("use_true_adaln", True))
        self.use_direct_pitch_head = bool(cfg_dict.get("use_direct_pitch_head", True))

        if self.use_true_adaln:
            self.decoder = LoopedXSASWABlockAdaLN(
                dim=self.dec_dim,
                num_heads=int(cfg_dict.get("dec_heads", 4)),
                num_loops=self.dec_loops,
                window=int(cfg_dict.get("dec_window", 40)),
                lookahead=int(cfg_dict.get("dec_lookahead", 2)),
                ffn_mult=2,
                lora_rank=self.lora_rank,
            )

        # Active StyleCrossAttention: non-zero out_proj (std=0.01) so style_tokens receive gradients from step 0
        nn.init.normal_(self.style_xattn.out_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.style_xattn.out_proj.bias)

        if self.use_direct_pitch_head:
            self.direct_pitch_head: DirectPitchHead | None = DirectPitchHead(self.dec_dim, hidden_dim=32)
            # out_head predicts (mcep, bap, latent) — DirectPitchHead owns (log_f0, v_logit)
            self.out_head = nn.Linear(self.dec_dim, self.n_mcep + self.n_bap + self.n_latent)
            with torch.no_grad():
                lat_start = self.n_mcep + self.n_bap
                self.out_head.weight[lat_start:].mul_(0.05)
                self.out_head.bias[lat_start:].zero_()
        else:
            self.direct_pitch_head = None

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg["use_true_adaln"] = self.use_true_adaln
        cfg["use_direct_pitch_head"] = self.use_direct_pitch_head
        return cfg

    def compute_outputs(
        self,
        h: torch.Tensor,
        lf0_bias: torch.Tensor | None = None,
        prosody_stats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.out_head(h)
        if self.use_direct_pitch_head and self.direct_pitch_head is not None:
            log_f0, v_logit = self.direct_pitch_head(
                h,
                prosody_stats=prosody_stats,
                lf0_mean=self.lf0_mean,
                lf0_std=self.lf0_std,
                lf0_bias=lf0_bias,
            )
            mcep = out[:, :, : self.n_mcep] * self.mcep_std + self.mcep_mean
            bap = 0.03 + 0.97 * torch.sigmoid(out[:, :, self.n_mcep : self.n_mcep + self.n_bap])
            latent = out[:, :, self.n_mcep + self.n_bap :]
            return log_f0, v_logit, mcep, bap, latent

        return self._split_outputs(out, lf0_bias=lf0_bias)

    def decode_frames(
        self,
        exp_enc: torch.Tensor,
        pos_feats: torch.Tensor,
        dec_spk: torch.Tensor,
        dec_film: torch.Tensor,
        style_tokens: torch.Tensor | None = None,
        lf0_bias: torch.Tensor | None = None,
        f_mask: torch.Tensor | None = None,
        style_dropout_p: float = 0.0,
        prosody_stats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.dec_in(torch.cat([exp_enc, pos_feats], dim=-1)) + dec_spk.unsqueeze(1)
        h = self.decoder(h, mask=f_mask, film=dec_film)
        if style_tokens is not None:
            st = self.apply_style_dropout(style_tokens, style_dropout_p=style_dropout_p)
            h = h + self.style_xattn(self.style_norm(h), st)
        lf0, v_log, mcep, bap, lat = self.compute_outputs(h, lf0_bias=lf0_bias, prosody_stats=prosody_stats)
        return lf0, v_log, mcep, bap, lat, h

    def infer_single(
        self,
        phoneme_ids_1: torch.Tensor,
        film_pack_1: torch.Tensor,
        style_tokens_1: torch.Tensor,
        prosody_stats_1: torch.Tensor,
        gt_durs_1: torch.Tensor | None = None,
        style_dropout_p: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = self.unpack_conditioning(
            film_pack_1, prosody_stats=prosody_stats_1
        )
        enc, log_dur_pred = self.encode_phonemes(phoneme_ids_1, enc_spk, p_mask=None, dur_bias=dur_bias)
        if gt_durs_1 is None:
            durs = torch.clamp(torch.round(torch.exp(torch.clamp(log_dur_pred[0], 0.0, 4.0))), min=1.0).long()
        else:
            durs = gt_durs_1.long()
        exp_enc, pos_feats = self.build_expansion_single(enc, durs, frame_offset=0)
        log_f0, v_logit, mcep, bap, latent, _ = self.decode_frames(
            exp_enc,
            pos_feats,
            dec_spk,
            dec_film,
            style_tokens=style_tokens_1,
            lf0_bias=lf0_bias,
            f_mask=None,
            style_dropout_p=style_dropout_p,
            prosody_stats=prosody_stats_1,
        )
        return durs, torch.clamp(log_f0, 3.85, 6.2), torch.sigmoid(v_logit), mcep, bap, latent, voc_film


class ChotuV07StreamingWrapper(nn.Module):
    """Unified 100% Streaming Chotu TTS v0.7 module for ONNX opset-17 export.

    Exact `.chotuvp` VoicePack & streaming KV-cache IO parity with `StreamingChotuV06TTS`.
    """

    INPUT_NAMES: tuple[str, ...] = V07_STREAMING_INPUT_NAMES
    OUTPUT_NAMES: tuple[str, ...] = V07_STREAMING_OUTPUT_NAMES

    def __init__(
        self,
        pred_cfg: dict[str, Any],
        pred_sd: dict[str, torch.Tensor] | None,
        voc_cfg: dict[str, Any],
        voc_sd: dict[str, torch.Tensor] | None,
    ) -> None:
        super().__init__()
        self.pred = ChotuV07Predictor(pred_cfg)
        if pred_sd is not None:
            self.pred.load_state_dict(pred_sd, strict=True)
        self.vocoder = ChotuV07Vocoder(**voc_cfg)
        if voc_sd is not None:
            self.vocoder.load_state_dict(voc_sd, strict=True)
        self.pad_id = self.pred.pad_id

    def init_states(self, batch_size: int = 1):
        enc_kv = self.pred.encoder.init_kv_cache(batch_size=batch_size)
        dec_kv = self.pred.decoder.init_kv_cache(batch_size=batch_size)
        enc_pos = torch.zeros(1, dtype=torch.int64)
        dec_pos = torch.zeros(1, dtype=torch.int64)
        stem_buf, conv_buf, phase_state, ola_tail, noise_pos = self.vocoder.init_states(batch_size=batch_size)
        return enc_kv, dec_kv, enc_pos, dec_pos, stem_buf, conv_buf, phase_state, ola_tail, noise_pos

    def forward(
        self,
        phoneme_chunk: torch.Tensor,
        film_pack: torch.Tensor,
        style_tokens: torch.Tensor,
        prosody_stats: torch.Tensor,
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
        ids = phoneme_chunk.to(torch.int64).clamp(0, self.pad_id)
        c_len = commit_len.reshape(1).to(torch.int64)

        enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = self.pred.unpack_conditioning(
            film_pack, prosody_stats=prosody_stats
        )

        x_enc = self.pred.emb(ids) + enc_spk.unsqueeze(1)
        enc_chunk, new_enc_kv, new_enc_pos = self.pred.encoder.forward_step(
            x_enc, enc_kv, enc_pos, commit_len=c_len
        )
        log_dur_chunk = self.pred.dur_head(enc_chunk).squeeze(-1) + dur_bias

        durs_all = torch.clamp(torch.round(torch.exp(torch.clamp(log_dur_chunk[0], 0.0, 4.0))), min=1.0).to(
            torch.int64
        )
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
            dur_f > 1.0, j_within / torch.clamp(dur_f - 1.0, min=1.0), torch.full_like(dur_f, 0.5)
        )
        pos_start = torch.clamp(j_within, max=10.0) / 10.0
        pos_end = torch.clamp(dur_f - 1.0 - j_within, max=10.0) / 10.0
        log_dur = torch.log(dur_f)
        t_abs = frame_idx.to(torch.float32) + dec_pos[0].to(torch.float32)
        stream_pos = torch.tanh(t_abs / 150.0)
        pos_feats = torch.stack([frac, frac * frac, pos_start, pos_end, log_dur, stream_pos], dim=-1).unsqueeze(0)

        dec_commit_len = t_commit.reshape(1)
        h_dec = self.pred.dec_in(torch.cat([exp_enc, pos_feats], dim=-1)) + dec_spk.unsqueeze(1)
        h_dec, new_dec_kv, new_dec_pos = self.pred.decoder.forward_step(
            h_dec, dec_kv, dec_pos, commit_len=dec_commit_len, film=dec_film
        )
        h_dec = h_dec + self.pred.style_xattn(self.pred.style_norm(h_dec), style_tokens)

        log_f0_raw, v_logit, mcep_all, bap_all, latent_all = self.pred.compute_outputs(
            h_dec, lf0_bias=lf0_bias, prosody_stats=prosody_stats
        )
        log_f0_all = torch.clamp(log_f0_raw, 3.85, 6.2)
        voicing_all = torch.sigmoid(v_logit)

        feat_all = torch.cat(
            [
                ((log_f0_all - 5.2) * 2.5).unsqueeze(-1),
                torch.clamp(voicing_all, 0.0, 1.0).unsqueeze(-1),
                mcep_all * 0.25,
                bap_all,
                latent_all,
            ],
            dim=-1,
        ).transpose(1, 2)
        feat_pad = F.pad(feat_all, (0, 1), mode="constant", value=0.0)
        next_x80 = feat_pad[:, :, t_commit : t_commit + 1]

        audio_chunk, new_stem_buf, new_conv_buf, new_phase, new_ola_tail, new_noise_pos = (
            self.vocoder.forward_stream(
                log_f0_all[:, :t_commit],
                voicing_all[:, :t_commit],
                mcep_all[:, :t_commit, :],
                bap_all[:, :t_commit, :],
                latent_all[:, :t_commit, :],
                voc_film,
                stem_buf,
                conv_buf,
                phase_state,
                ola_tail,
                noise_pos,
                next_x80=next_x80,
            )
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


StreamingChotuV07TTS = ChotuV07StreamingWrapper


class ChotuV07Model(nn.Module):
    """Unified Chotu TTS v0.7 model (ChotuV07Predictor + ChotuV07Vocoder + optional MASAligner)."""

    def __init__(self, config: ChotuV07Config | None = None) -> None:
        super().__init__()
        self.config = config or ChotuV07Config()
        self.predictor = ChotuV07Predictor(self.config)
        self.vocoder = ChotuV07Vocoder(
            n_mcep=self.config.n_mcep,
            use_adain=self.config.use_voc_adain,
            dim=self.config.voc_dim,
            mid_dim=self.config.voc_mid_dim,
            head_mid=self.config.head_mid,
            latent_dim=self.config.n_latent,
            lookahead=self.config.lookahead,
            noise_bank_len=self.config.noise_bank_len,
        )
        self.aligner: MASAligner | None = (
            MASAligner(enc_dim=self.config.enc_dim, feat_dim=self.config.n_mcep + 2, align_dim=64)
            if self.config.use_aligner
            else None
        )

    def get_config(self) -> dict[str, Any]:
        return asdict(self.config)

    def onnx_param_count(self) -> int:
        return sum(p.numel() for p in self.predictor.parameters()) + sum(
            p.numel() for p in self.vocoder.parameters()
        )

    def to_streaming(self) -> ChotuV07StreamingWrapper:
        return ChotuV07StreamingWrapper(
            self.predictor.get_config(),
            self.predictor.state_dict(),
            self.vocoder.get_config(),
            self.vocoder.state_dict(),
        )

    def forward(
        self,
        phoneme_ids: torch.Tensor,
        film_pack: torch.Tensor,
        style_tokens: torch.Tensor,
        prosody_stats: torch.Tensor,
        gt_durs: torch.Tensor | None = None,
        style_dropout_p: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        durs, log_f0, voicing, mcep, bap, latent, voc_film = self.predictor.infer_single(
            phoneme_ids[:1],
            film_pack[:1],
            style_tokens[:1],
            prosody_stats[:1],
            gt_durs_1=gt_durs,
            style_dropout_p=style_dropout_p,
        )
        waveform = self.vocoder(log_f0, voicing, mcep, bap, latent, voc_film=voc_film)
        return {
            "waveform": waveform,
            "durs": durs,
            "log_f0": log_f0,
            "voicing": voicing,
            "mcep": mcep,
            "bap": bap,
            "latent": latent,
        }


def _extract_v06_pred_voc_dicts(v06_state: dict[str, Any]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Normalize either a checkpoint dict (`pred_state_dict`/`vocoder_state_dict`) or a full `state_dict`."""
    if "pred_state_dict" in v06_state or "vocoder_state_dict" in v06_state:
        return dict(v06_state.get("pred_state_dict", {})), dict(v06_state.get("vocoder_state_dict", {}))
    raw = v06_state.get("state_dict", v06_state.get("model_state_dict", v06_state))
    pred_sd = {k[len("predictor.") :]: v for k, v in raw.items() if k.startswith("predictor.")}
    voc_sd = {k[len("vocoder.") :]: v for k, v in raw.items() if k.startswith("vocoder.")}
    return pred_sd, voc_sd


def load_v06_into_v07(model_v07: ChotuV07Model, v06_state: dict[str, Any]) -> dict[str, Any]:
    """Surgical warmstart from a Chotu v0.6 checkpoint or `state_dict` into `ChotuV07Model`.

    - Copies all matching encoder/decoder/vocoder weights.
    - Transplants 0..35 MCEP channels into 0..35 of 48-MCEP `out_head`, `vocoder.stem.0`,
      `mcep_mean` (pad 0.0), and `mcep_std` (pad 1.0), zero-initializing MCEP channels 36..47.
    - Leaves True AdaLN (`elementwise_affine=False`) and Vocoder AdaIN cleanly parameter-free.
    - Wakes `style_xattn.out_proj` (`std=0.01`) if it was all zeros in v0.6.
    - Initializes `direct_pitch_head.v_head` from v0.6 `out_head` voicing slice (`idx=1`).
    """
    pred_sd, voc_sd = _extract_v06_pred_voc_dicts(v06_state)
    pred_own = model_v07.predictor.state_dict()
    voc_own = model_v07.vocoder.state_dict()

    loaded: list[str] = []
    transplanted: list[str] = []
    skipped: list[str] = []
    touched_own: set[str] = set()

    n_mcep_v06 = N_MCEP
    n_mcep_v07 = model_v07.predictor.n_mcep
    n_bap = model_v07.predictor.n_bap
    n_lat = model_v07.predictor.n_latent
    n_copy_mcep = min(n_mcep_v06, n_mcep_v07)

    with torch.no_grad():
        # 1) Predictor weights
        for k, v in pred_sd.items():
            full_k = f"predictor.{k}"
            if k in pred_own and pred_own[k].shape == v.shape:
                pred_own[k].copy_(v)
                loaded.append(full_k)
                touched_own.add(full_k)
            elif k in ("mcep_mean", "mcep_std") and k in pred_own:
                dst = pred_own[k]
                dst.fill_(0.0 if k == "mcep_mean" else 1.0)
                n_c = min(v.shape[0], dst.shape[0])
                dst[:n_c].copy_(v[:n_c])
                transplanted.append(full_k)
                touched_own.add(full_k)
            elif k in ("out_head.weight", "out_head.bias") and k in pred_own:
                dst = pred_own[k]
                dst.zero_()
                v06_mcep_end = 2 + n_mcep_v06
                v06_tail_end = v06_mcep_end + n_bap + n_lat
                if model_v07.predictor.use_direct_pitch_head and model_v07.predictor.direct_pitch_head is not None:
                    # Copy voicing slice (index 1) into direct_pitch_head.v_head
                    v_param_name = "weight" if k.endswith(".weight") else "bias"
                    v_dst = getattr(model_v07.predictor.direct_pitch_head.v_head, v_param_name)
                    v_dst.copy_(v[1:2])
                    v_key = f"predictor.direct_pitch_head.v_head.{v_param_name}"
                    transplanted.append(v_key)
                    touched_own.add(v_key)

                    # Copy mcep[0..35] -> [0..35], zero [36..47], copy bap+latent -> [48..84]
                    dst[:n_copy_mcep].copy_(v[2 : 2 + n_copy_mcep])
                    dst[n_mcep_v07 : n_mcep_v07 + n_bap + n_lat].copy_(v[v06_mcep_end:v06_tail_end])
                else:
                    dst[:2].copy_(v[:2])
                    dst[2 : 2 + n_copy_mcep].copy_(v[2 : 2 + n_copy_mcep])
                    dst[2 + n_mcep_v07 : 2 + n_mcep_v07 + n_bap + n_lat].copy_(v[v06_mcep_end:v06_tail_end])
                transplanted.append(full_k)
                touched_own.add(full_k)
            else:
                skipped.append(full_k)

        # Wake style_xattn.out_proj if v0.6 had it zero-initialized
        woke_style_xattn = False
        out_w = model_v07.predictor.style_xattn.out_proj.weight
        out_b = model_v07.predictor.style_xattn.out_proj.bias
        if float(out_w.abs().max().item()) == 0.0:
            nn.init.normal_(out_w, mean=0.0, std=0.01)
            nn.init.zeros_(out_b)
            woke_style_xattn = True

        # 2) Vocoder weights
        for k, v in voc_sd.items():
            full_k = f"vocoder.{k}"
            if k in voc_own and voc_own[k].shape == v.shape:
                voc_own[k].copy_(v)
                loaded.append(full_k)
                touched_own.add(full_k)
            elif k == "stem.0.weight" and k in voc_own:
                # [dim, in_ch, 5]: copy [0..1] (lf0, voicing), [2..37] (mcep 0..35), zero [38..49], copy bap+latent
                dst = voc_own[k]
                dst.zero_()
                v06_mcep_end = 2 + n_mcep_v06
                v06_tail_end = v06_mcep_end + n_bap + n_lat
                dst[:, :2, :].copy_(v[:, :2, :])
                dst[:, 2 : 2 + n_copy_mcep, :].copy_(v[:, 2 : 2 + n_copy_mcep, :])
                dst[:, 2 + n_mcep_v07 : 2 + n_mcep_v07 + n_bap + n_lat, :].copy_(
                    v[:, v06_mcep_end:v06_tail_end, :]
                )
                transplanted.append(full_k)
                touched_own.add(full_k)
            else:
                skipped.append(full_k)

    all_own = {f"predictor.{k}" for k in pred_own} | {f"vocoder.{k}" for k in voc_own}
    new_keys = sorted(all_own - touched_own)
    return {
        "loaded": loaded,
        "transplanted": transplanted,
        "new": new_keys,
        "skipped": skipped,
        "woke_style_xattn": woke_style_xattn,
    }


__all__ = [
    "N_MCEP_V07",
    "V07_STREAMING_INPUT_NAMES",
    "V07_STREAMING_OUTPUT_NAMES",
    "ChotuV07Config",
    "AdaChannelNorm1d",
    "LoopedXSASWABlockAdaLN",
    "DirectPitchHead",
    "ChotuV07Vocoder",
    "ChotuV07Predictor",
    "ChotuV07StreamingWrapper",
    "StreamingChotuV07TTS",
    "ChotuV07Model",
    "load_v06_into_v07",
]
