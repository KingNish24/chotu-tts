"""Chotu TTS v0.6 Architecture: VoicePack-Conditioned Streaming TTS with Style Cross-Attention.

Phase 2 model replacing v0.5's `SharedSpeakerFiLM` (-195K params freed) with direct VoicePack
conditioning:
  - `film_pack [B, 2786]`     -> enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias
  - `style_tokens [B, 8, 192]` -> zero-init `StyleCrossAttention(192, heads=4)` on decoder states
  - `prosody_stats [B, 16]`   -> zero-init `prosody_head` residual on `(lf0_bias, dur_bias)`

Because both `style_xattn.out_proj` and `prosody_head` are zero-initialized, step-0 warmstart
from `v05r_best.pt` is bit-exact with `ChotuV05Model` when fed v0.5's `film_pack`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from chotu_tts.core.aligner import MASAligner
from chotu_tts.core.dsp import (
    BLK_DILATIONS,
    LATENT_DIM,
    N_BAP,
    N_MCEP,
    N_POS_FEAT,
)
from chotu_tts.core.xsa import LoopedXSASWABlock
from chotu_tts.models.v04 import ChotuV04Vocoder
from chotu_tts.v06.voicepack import (
    FILM_PACK_DIM,
    PROSODY_DIM,
    STYLE_TOKENS_SHAPE,
    split_film_pack,
)

V06_STREAMING_INPUT_NAMES: tuple[str, ...] = (
    "phoneme_chunk",
    "film_pack",
    "style_tokens",
    "prosody_stats",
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
)

V06_STREAMING_OUTPUT_NAMES: tuple[str, ...] = (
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
)


@dataclass
class ChotuV06Config:
    """Configuration for Chotu TTS v0.6 (inherits v0.5 dims + StyleCrossAttention + prosody_head)."""

    vocab_size: int = 179
    pad_id: int = 178
    enc_dim: int = 96
    enc_heads: int = 4
    enc_loops: int = 4
    enc_window: int = 24
    enc_lookahead: int = 2
    dec_dim: int = 192
    dec_heads: int = 4
    dec_loops: int = 4
    dec_window: int = 40
    dec_lookahead: int = 2
    lora_rank: int = 16
    voc_blocks: int = len(BLK_DILATIONS)
    voc_dim: int = 120
    voc_mid_dim: int = 240
    head_mid: int = 48
    lookahead: int = 1
    noise_bank_len: int = 8192
    n_mcep: int = N_MCEP
    n_bap: int = N_BAP
    n_latent: int = LATENT_DIM
    num_style_tokens: int = STYLE_TOKENS_SHAPE[0]
    style_dim: int = STYLE_TOKENS_SHAPE[1]
    style_heads: int = 4
    prosody_dim: int = PROSODY_DIM
    film_pack_dim: int = FILM_PACK_DIM
    use_aligner: bool = True


class StyleCrossAttention(nn.Module):
    """Lightweight ONNX opset-17 cross-attention from decoder states [B, T, D] to style_tokens [B, S, D].

    `out_proj` is zero-initialized so warmstart from Chotu v0.5 is exact at step 0.
    """

    def __init__(self, dim: int = 192, num_heads: int = 4, kv_dim: int | None = None) -> None:
        super().__init__()
        kv_dim = dim if kv_dim is None else int(kv_dim)
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = int(dim)
        self.kv_dim = int(kv_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(self.dim, self.dim)
        self.k_proj = nn.Linear(self.kv_dim, self.dim)
        self.v_proj = nn.Linear(self.kv_dim, self.dim)
        self.out_proj = nn.Linear(self.dim, self.dim)

        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, dec_h: torch.Tensor, style_tokens: torch.Tensor) -> torch.Tensor:
        # dec_h: [B, T, dim], style_tokens: [B, S, kv_dim]
        bsz, t_len, _ = dec_h.shape
        s_len = style_tokens.shape[1]

        q = self.q_proj(dec_h).reshape(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(style_tokens).reshape(bsz, s_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(style_tokens).reshape(bsz, s_len, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, t_len, self.dim)
        return self.out_proj(out)


class ChotuV06Predictor(nn.Module):
    """Chotu TTS v0.6 Predictor: direct VoicePack FiLM + StyleCrossAttention + prosody_head (no SharedSpeakerFiLM)."""

    def __init__(self, cfg: dict | ChotuV06Config | None = None) -> None:
        super().__init__()
        if isinstance(cfg, ChotuV06Config):
            cfg_dict = asdict(cfg)
        else:
            cfg_dict = dict(cfg or {})

        self.vocab_size = int(cfg_dict.get("vocab_size", 179))
        self.pad_id = int(cfg_dict.get("pad_id", self.vocab_size - 1))
        self.enc_dim = int(cfg_dict.get("enc_dim", 96))
        self.dec_dim = int(cfg_dict.get("dec_dim", 192))
        self.dec_loops = int(cfg_dict.get("dec_loops", 4))
        self.voc_blocks = int(cfg_dict.get("voc_blocks", len(BLK_DILATIONS)))
        self.voc_dim = int(cfg_dict.get("voc_dim", 120))
        self.lora_rank = int(cfg_dict.get("lora_rank", 16))
        self.n_mcep = int(cfg_dict.get("n_mcep", N_MCEP))
        self.n_bap = int(cfg_dict.get("n_bap", N_BAP))
        self.n_latent = int(cfg_dict.get("n_latent", LATENT_DIM))
        self.num_style_tokens = int(cfg_dict.get("num_style_tokens", STYLE_TOKENS_SHAPE[0]))
        self.style_dim = int(cfg_dict.get("style_dim", STYLE_TOKENS_SHAPE[1]))
        self.style_heads = int(cfg_dict.get("style_heads", 4))
        self.prosody_dim = int(cfg_dict.get("prosody_dim", PROSODY_DIM))
        self.film_pack_dim = int(cfg_dict.get("film_pack_dim", FILM_PACK_DIM))

        self.emb = nn.Embedding(self.vocab_size, self.enc_dim)
        self.encoder = LoopedXSASWABlock(
            dim=self.enc_dim,
            num_heads=int(cfg_dict.get("enc_heads", 4)),
            num_loops=int(cfg_dict.get("enc_loops", 4)),
            window=int(cfg_dict.get("enc_window", 24)),
            lookahead=int(cfg_dict.get("enc_lookahead", 2)),
            ffn_mult=2,
            lora_rank=0,
        )
        self.dur_head = nn.Sequential(
            nn.Linear(self.enc_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.dec_in = nn.Linear(self.enc_dim + N_POS_FEAT, self.dec_dim)
        self.decoder = LoopedXSASWABlock(
            dim=self.dec_dim,
            num_heads=int(cfg_dict.get("dec_heads", 4)),
            num_loops=self.dec_loops,
            window=int(cfg_dict.get("dec_window", 40)),
            lookahead=int(cfg_dict.get("dec_lookahead", 2)),
            ffn_mult=2,
            lora_rank=self.lora_rank,
        )

        # v0.6 conditioning additions (zero-initialized for exact v0.5 warmstart)
        self.style_norm = nn.LayerNorm(self.dec_dim)
        self.style_xattn = StyleCrossAttention(
            dim=self.dec_dim,
            num_heads=self.style_heads,
            kv_dim=self.style_dim,
        )
        self.prosody_head = nn.Linear(self.prosody_dim, 2)
        nn.init.zeros_(self.prosody_head.weight)
        nn.init.zeros_(self.prosody_head.bias)

        self.out_head = nn.Linear(self.dec_dim, 2 + self.n_mcep + self.n_bap + self.n_latent)
        with torch.no_grad():
            lat_start = 2 + self.n_mcep + self.n_bap
            self.out_head.weight[lat_start:].mul_(0.05)
            self.out_head.bias[lat_start:].zero_()

        self.register_buffer("lf0_mean", torch.tensor(4.95303, dtype=torch.float32))
        self.register_buffer("lf0_std", torch.tensor(0.32925, dtype=torch.float32))
        self.register_buffer("mcep_mean", torch.zeros(self.n_mcep, dtype=torch.float32))
        self.register_buffer("mcep_std", torch.ones(self.n_mcep, dtype=torch.float32))

    def get_config(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "pad_id": self.pad_id,
            "enc_dim": self.enc_dim,
            "enc_heads": self.encoder.num_heads,
            "enc_loops": self.encoder.num_loops,
            "enc_window": self.encoder.window,
            "enc_lookahead": self.encoder.lookahead,
            "dec_dim": self.dec_dim,
            "dec_heads": self.decoder.num_heads,
            "dec_loops": self.decoder.num_loops,
            "dec_window": self.decoder.window,
            "dec_lookahead": self.decoder.lookahead,
            "voc_blocks": self.voc_blocks,
            "voc_dim": self.voc_dim,
            "lora_rank": self.lora_rank,
            "n_mcep": self.n_mcep,
            "n_bap": self.n_bap,
            "n_latent": self.n_latent,
            "num_style_tokens": self.num_style_tokens,
            "style_dim": self.style_dim,
            "style_heads": self.style_heads,
            "prosody_dim": self.prosody_dim,
            "film_pack_dim": self.film_pack_dim,
        }

    def encode_phonemes(
        self,
        phoneme_ids: torch.Tensor,
        enc_spk: torch.Tensor,
        p_mask: torch.Tensor | None = None,
        dur_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.emb(phoneme_ids) + enc_spk.unsqueeze(1)
        enc = self.encoder(x, mask=p_mask)
        log_dur = self.dur_head(enc).squeeze(-1)
        if dur_bias is not None:
            log_dur = log_dur + dur_bias
        return enc, log_dur

    def _split_outputs(
        self, out: torch.Tensor, lf0_bias: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        log_f0 = out[:, :, 0] * self.lf0_std + self.lf0_mean
        if lf0_bias is not None:
            log_f0 = log_f0 + lf0_bias
        v_logit = out[:, :, 1]
        mcep = out[:, :, 2 : 2 + self.n_mcep] * self.mcep_std + self.mcep_mean
        bap = 0.03 + 0.97 * torch.sigmoid(out[:, :, 2 + self.n_mcep : 2 + self.n_mcep + self.n_bap])
        latent = out[:, :, 2 + self.n_mcep + self.n_bap :]
        return log_f0, v_logit, mcep, bap, latent

    def apply_style_dropout(
        self,
        style_tokens: torch.Tensor,
        style_dropout_p: float = 0.0,
    ) -> torch.Tensor:
        if self.training and style_dropout_p > 0.0:
            keep = (
                torch.rand((style_tokens.shape[0], 1, 1), device=style_tokens.device, dtype=style_tokens.dtype)
                >= style_dropout_p
            ).to(style_tokens.dtype)
            return style_tokens * keep
        return style_tokens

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.dec_in(torch.cat([exp_enc, pos_feats], dim=-1)) + dec_spk.unsqueeze(1)
        h = self.decoder(h, mask=f_mask, film=dec_film)
        if style_tokens is not None:
            st = self.apply_style_dropout(style_tokens, style_dropout_p=style_dropout_p)
            h = h + self.style_xattn(self.style_norm(h), st)
        lf0, v_log, mcep, bap, lat = self._split_outputs(self.out_head(h), lf0_bias=lf0_bias)
        return lf0, v_log, mcep, bap, lat, h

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

    def unpack_conditioning(
        self,
        film_pack: torch.Tensor,
        prosody_stats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = split_film_pack(film_pack)
        if prosody_stats is not None:
            p_bias = self.prosody_head(prosody_stats)
            lf0_bias = lf0_bias + p_bias[:, 0:1]
            dur_bias = dur_bias + p_bias[:, 1:2]
        return enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias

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
        )
        return durs, torch.clamp(log_f0, 3.85, 6.2), torch.sigmoid(v_logit), mcep, bap, latent, voc_film


class StreamingChotuV06TTS(nn.Module):
    """Unified 100% Streaming Chotu TTS v0.6 module for ONNX opset-17 export.

    Matches `StreamingChotuV04TTS` / v0.5 streaming chunked IO, replacing `voice_vec [1, 256]`
    with `(film_pack [1, 2786], style_tokens [1, 8, 192], prosody_stats [1, 16])`.
    """

    INPUT_NAMES: tuple[str, ...] = V06_STREAMING_INPUT_NAMES
    OUTPUT_NAMES: tuple[str, ...] = V06_STREAMING_OUTPUT_NAMES

    def __init__(
        self,
        pred_cfg: dict,
        pred_sd: dict | None,
        voc_cfg: dict,
        voc_sd: dict | None,
    ) -> None:
        super().__init__()
        self.pred = ChotuV06Predictor(pred_cfg)
        if pred_sd is not None:
            self.pred.load_state_dict(pred_sd, strict=True)
        self.vocoder = ChotuV04Vocoder(**voc_cfg)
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

        out = self.pred.out_head(h_dec)
        log_f0_all = torch.clamp(out[:, :, 0] * self.pred.lf0_std + self.pred.lf0_mean + lf0_bias, 3.85, 6.2)
        voicing_all = torch.sigmoid(out[:, :, 1])
        mcep_all = out[:, :, 2 : 2 + self.pred.n_mcep] * self.pred.mcep_std + self.pred.mcep_mean
        bap_all = 0.03 + 0.97 * torch.sigmoid(
            out[:, :, 2 + self.pred.n_mcep : 2 + self.pred.n_mcep + self.pred.n_bap]
        )
        latent_all = out[:, :, 2 + self.pred.n_mcep + self.pred.n_bap :]

        feat_40_all = torch.cat(
            [
                ((log_f0_all - 5.2) * 2.5).unsqueeze(-1),
                torch.clamp(voicing_all, 0.0, 1.0).unsqueeze(-1),
                mcep_all * 0.25,
                bap_all,
                latent_all,
            ],
            dim=-1,
        ).transpose(1, 2)
        feat_40_pad = F.pad(feat_40_all, (0, 1), mode="constant", value=0.0)
        next_x80 = feat_40_pad[:, :, t_commit : t_commit + 1]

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


class ChotuV06Model(nn.Module):
    """Unified Chotu TTS v0.6 model (ChotuV06Predictor + ChotuV04Vocoder + optional MASAligner)."""

    def __init__(self, config: ChotuV06Config | None = None) -> None:
        super().__init__()
        self.config = config or ChotuV06Config()
        self.predictor = ChotuV06Predictor(self.config)
        self.vocoder = ChotuV04Vocoder(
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

    def get_config(self) -> dict:
        return asdict(self.config)

    def onnx_param_count(self) -> int:
        return sum(p.numel() for p in self.predictor.parameters()) + sum(
            p.numel() for p in self.vocoder.parameters()
        )

    def to_streaming(self) -> StreamingChotuV06TTS:
        return StreamingChotuV06TTS(
            self.predictor.get_config(),
            self.predictor.state_dict(),
            self.vocoder.get_config(),
            self.vocoder.state_dict(),
        )

    def warmstart_from_v05(self, ckpt_path: str | Path) -> dict:
        """Load all matching predictor + vocoder tensors from a v0.5 checkpoint (e.g. `v05r_best.pt`).

        Skips `shared_film.*` (removed in v0.6) and leaves `style_xattn.out_proj` & `prosody_head`
        zero-initialized for exact step-0 parity with v0.5.
        """
        ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)

        if isinstance(ckpt, dict) and ("pred_state_dict" in ckpt or "vocoder_state_dict" in ckpt):
            pred_sd = ckpt.get("pred_state_dict", {})
            voc_sd = ckpt.get("vocoder_state_dict", {})
        elif isinstance(ckpt, dict):
            raw_sd = ckpt.get("state_dict", ckpt)
            pred_sd = {k[len("predictor.") :]: v for k, v in raw_sd.items() if k.startswith("predictor.")}
            voc_sd = {k[len("vocoder.") :]: v for k, v in raw_sd.items() if k.startswith("vocoder.")}
        else:
            raise ValueError(f"Unsupported checkpoint format at {ckpt_path}")

        pred_own = self.predictor.state_dict()
        pred_loaded = 0
        pred_skipped: list[str] = []
        with torch.no_grad():
            for k, v in pred_sd.items():
                if k in pred_own and pred_own[k].shape == v.shape:
                    pred_own[k].copy_(v)
                    pred_loaded += 1
                else:
                    pred_skipped.append(k)

        voc_own = self.vocoder.state_dict()
        voc_loaded = 0
        voc_skipped: list[str] = []
        with torch.no_grad():
            for k, v in voc_sd.items():
                if k in voc_own and voc_own[k].shape == v.shape:
                    voc_own[k].copy_(v)
                    voc_loaded += 1
                else:
                    voc_skipped.append(k)

        return {
            "pred_loaded": pred_loaded,
            "voc_loaded": voc_loaded,
            "total_loaded": pred_loaded + voc_loaded,
            "pred_skipped": pred_skipped,
            "voc_skipped": voc_skipped,
        }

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


__all__ = [
    "V06_STREAMING_INPUT_NAMES",
    "V06_STREAMING_OUTPUT_NAMES",
    "ChotuV06Config",
    "StyleCrossAttention",
    "ChotuV06Predictor",
    "StreamingChotuV06TTS",
    "ChotuV06Model",
]
