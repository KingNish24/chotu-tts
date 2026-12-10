"""Chotu TTS v0.8 Architecture: Multilingual Universal IPA (vocab=256, 32 langs) + Fixed DirectPitchHeadV08.

Upgrades v0.7 while preserving 100% binary compatibility with the 8.9 KiB `.chotuvp` VoicePack
(`film_pack [B, 2786]`, `style_tokens [B, 8, 192]`, `prosody_stats [B, 16]`, `spk_id [B, 192]`):

  1. Universal IPA Embedding (`vocab_size=256`, `pad_id=255`): preserves v0.7 IDs `0..178` intact
     and appends the 45 eSpeak-NG IPA symbols (`179..223`) covering 100% of all 140 eSpeak-NG voices.
  2. Language Embedding (`lang_emb = Embedding(32, 96)`): row `0` is zero-initialized for universal
     zero-shot IPA transfer (`lang_id=0`) and language-dropout regularization.
  3. Fixed `DirectPitchHeadV08`:
     - `f0_net` takes ONLY decoder hidden state `h [B, T, 192]` (no `p_exp`), with zero-init final layer.
     - `log_f0 = (f0_m * FRONTEND_LF0_STD + FRONTEND_LF0_MEAN) + clamp(1.5 * |f0_s| * FRONTEND_LF0_STD, 0.10, 0.40) * tanh(z_f0)`
       with no double-added `lf0_bias` and optional `center_z` full-utterance zero-mean centering.
  4. Streaming ONNX wrapper (`ChotuV08StreamingWrapper`): exact 15 inputs (`V07_STREAMING_INPUT_NAMES`
     + `("lang_id",)` where `lang_id` is `[1]` int64) and identical 10 streaming outputs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from chotu_tts.models.v07 import (
    N_MCEP_V07,
    V07_STREAMING_INPUT_NAMES,
    V07_STREAMING_OUTPUT_NAMES,
    ChotuV07Config,
    ChotuV07Model,
    ChotuV07Predictor,
    ChotuV07Vocoder,
    _extract_v06_pred_voc_dicts,
)
from chotu_tts.v08.vocab_ipa import NUM_LANGS_V08, PAD_ID_V08, VOCAB_SIZE_V08

V08_STREAMING_INPUT_NAMES: tuple[str, ...] = V07_STREAMING_INPUT_NAMES + ("lang_id",)
V08_STREAMING_OUTPUT_NAMES: tuple[str, ...] = V07_STREAMING_OUTPUT_NAMES

# PhysicsFrontEnd86CMVNv07 log-F0 normalization constants (see chotu_tts/v07/cloner.py:91)
FRONTEND_LF0_MEAN: float = 4.95303
FRONTEND_LF0_STD: float = 0.32925


@dataclass
class ChotuV08Config(ChotuV07Config):
    """Configuration for Chotu TTS v0.8 Multilingual (256-slot IPA + 32 langs + fixed DirectPitchHeadV08)."""

    vocab_size: int = VOCAB_SIZE_V08
    pad_id: int = PAD_ID_V08
    num_langs: int = NUM_LANGS_V08
    n_mcep: int = N_MCEP_V07
    use_true_adaln: bool = True
    use_direct_pitch_head: bool = True
    use_voc_adain: bool = True


class DirectPitchHeadV08(nn.Module):
    """Fixed speaker-anchored pitch & voicing head with zero-drift F0 anchor.

    Fixes v0.7 downward F0 drift:
      1. `f0_net` consumes ONLY decoder hidden state `h [B, T, dec_dim]` (no `p_exp` leakage),
         with zero-initialized final linear layer so step-0 `log_f0 == spk_lf0_mean`.
      2. Bounded `tanh` intonation residual scaled by `clamp(1.5 * |f0_s| * FRONTEND_LF0_STD, 0.10, 0.40)`
         with optional `center_z=True` for full-utterance zero-mean centering.
      3. Ignores additive `lf0_bias` to prevent double-shifting the speaker F0 anchor.
    """

    def __init__(self, dec_dim: int = 192, hidden_dim: int = 32) -> None:
        super().__init__()
        self.dec_dim = int(dec_dim)
        self.hidden_dim = int(hidden_dim)
        self.f0_net = nn.Sequential(
            nn.Linear(self.dec_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 1),
        )
        nn.init.zeros_(self.f0_net[2].weight)
        nn.init.zeros_(self.f0_net[2].bias)
        self.v_head = nn.Linear(self.dec_dim, 1)

    def predict_z_f0(self, h: torch.Tensor) -> torch.Tensor:
        """Predict bounded intonation contour `tanh(f0_net(h))` in `[-1, 1]` for zero-mean regularization."""
        return torch.tanh(self.f0_net(h).squeeze(-1))

    def forward(
        self,
        h: torch.Tensor,
        prosody_stats: torch.Tensor | None,
        lf0_mean: torch.Tensor,
        lf0_std: torch.Tensor,
        lf0_bias: torch.Tensor | None = None,
        center_z: bool = False,
        return_z: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del lf0_mean, lf0_std, lf0_bias  # prosody_stats is normalized by PhysicsFrontEnd86CMVNv07; no double-shift
        bsz = h.shape[0]
        if prosody_stats is None:
            f0_m = h.new_zeros((bsz, 1))
            f0_s = h.new_full((bsz, 1), 0.4)
        else:
            f0_m = prosody_stats[:, 0:1]
            f0_s = prosody_stats[:, 1:2]

        spk_lf0_mean = f0_m * FRONTEND_LF0_STD + FRONTEND_LF0_MEAN
        spk_lf0_std = torch.clamp(torch.abs(f0_s) * FRONTEND_LF0_STD * 1.5, min=0.10, max=0.40)

        z_f0 = self.predict_z_f0(h)
        if center_z:
            z_f0 = z_f0 - z_f0.mean(dim=-1, keepdim=True)

        log_f0 = spk_lf0_mean + z_f0 * spk_lf0_std
        v_logit = self.v_head(h).squeeze(-1)
        if return_z:
            return log_f0, v_logit, z_f0
        return log_f0, v_logit


class ChotuV08Predictor(ChotuV07Predictor):
    """Chotu TTS v0.8 Multilingual Predictor: vocab=256, pad=255, lang_emb(32, 96), DirectPitchHeadV08."""

    def __init__(self, cfg: dict[str, Any] | ChotuV08Config | None = None) -> None:
        if cfg is None:
            cfg_dict = asdict(ChotuV08Config())
        elif isinstance(cfg, ChotuV08Config):
            cfg_dict = asdict(cfg)
        else:
            cfg_dict = dict(cfg)
            cfg_dict.setdefault("vocab_size", VOCAB_SIZE_V08)
            cfg_dict.setdefault("pad_id", PAD_ID_V08)
            cfg_dict.setdefault("num_langs", NUM_LANGS_V08)
            cfg_dict.setdefault("n_mcep", N_MCEP_V07)
            cfg_dict.setdefault("use_true_adaln", True)
            cfg_dict.setdefault("use_direct_pitch_head", True)

        super().__init__(cfg_dict)
        self.num_langs = int(cfg_dict.get("num_langs", NUM_LANGS_V08))
        self.lang_emb = nn.Embedding(self.num_langs, self.enc_dim)
        nn.init.normal_(self.lang_emb.weight, mean=0.0, std=0.01)
        with torch.no_grad():
            self.lang_emb.weight[0].zero_()  # lang_id=0 = universal zero-shot fallback

        if self.use_direct_pitch_head:
            self.direct_pitch_head = DirectPitchHeadV08(self.dec_dim, hidden_dim=32)

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg["num_langs"] = self.num_langs
        return cfg

    def _resolve_lang_ids(self, lang_id: torch.Tensor | int | None, bsz: int, device: torch.device) -> torch.Tensor:
        if lang_id is None:
            return torch.zeros(bsz, dtype=torch.int64, device=device)
        if isinstance(lang_id, int):
            lid = torch.full((bsz,), lang_id, dtype=torch.int64, device=device)
        else:
            lid = lang_id.to(device=device, dtype=torch.int64).reshape(-1)
            if lid.shape[0] == 1 and bsz > 1:
                lid = lid.expand(bsz)
        return lid.clamp(0, self.num_langs - 1)

    def encode_phonemes(
        self,
        phoneme_ids: torch.Tensor,
        enc_spk: torch.Tensor,
        lang_id: torch.Tensor | int | None = None,
        p_mask: torch.Tensor | None = None,
        dur_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lid = self._resolve_lang_ids(lang_id, phoneme_ids.shape[0], phoneme_ids.device)
        x = self.emb(phoneme_ids) + enc_spk.unsqueeze(1) + self.lang_emb(lid).unsqueeze(1)
        enc = self.encoder(x, mask=p_mask)
        log_dur = self.dur_head(enc).squeeze(-1)
        if dur_bias is not None:
            log_dur = log_dur + dur_bias
        return enc, log_dur

    def compute_outputs(
        self,
        h: torch.Tensor,
        lf0_bias: torch.Tensor | None = None,
        prosody_stats: torch.Tensor | None = None,
        center_z: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.out_head(h)
        if self.use_direct_pitch_head and self.direct_pitch_head is not None:
            log_f0, v_logit = self.direct_pitch_head(
                h,
                prosody_stats=prosody_stats,
                lf0_mean=self.lf0_mean,
                lf0_std=self.lf0_std,
                lf0_bias=lf0_bias,
                center_z=center_z,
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
        center_z: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.dec_in(torch.cat([exp_enc, pos_feats], dim=-1)) + dec_spk.unsqueeze(1)
        h = self.decoder(h, mask=f_mask, film=dec_film)
        if style_tokens is not None:
            st = self.apply_style_dropout(style_tokens, style_dropout_p=style_dropout_p)
            h = h + self.style_xattn(self.style_norm(h), st)
        lf0, v_log, mcep, bap, lat = self.compute_outputs(
            h,
            lf0_bias=lf0_bias,
            prosody_stats=prosody_stats,
            center_z=center_z,
        )
        return lf0, v_log, mcep, bap, lat, h

    def infer_single(
        self,
        phoneme_ids_1: torch.Tensor,
        film_pack_1: torch.Tensor,
        style_tokens_1: torch.Tensor,
        prosody_stats_1: torch.Tensor,
        gt_durs_1: torch.Tensor | None = None,
        style_dropout_p: float = 0.0,
        lang_id: torch.Tensor | int | None = None,
        center_z: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = self.unpack_conditioning(
            film_pack_1, prosody_stats=prosody_stats_1
        )
        enc, log_dur_pred = self.encode_phonemes(
            phoneme_ids_1,
            enc_spk,
            lang_id=lang_id,
            p_mask=None,
            dur_bias=dur_bias,
        )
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
            center_z=center_z,
        )
        return durs, torch.clamp(log_f0, 3.85, 6.2), torch.sigmoid(v_logit), mcep, bap, latent, voc_film


class ChotuV08StreamingWrapper(nn.Module):
    """Unified 100% Streaming Chotu TTS v0.8 Multilingual module for ONNX opset-17 export.

    Exact `.chotuvp` 8.9 KiB VoicePack & streaming KV-cache IO parity with `ChotuV07StreamingWrapper`,
    extended with a 15th input `lang_id` (`int64`, shape `[1]`).
    """

    INPUT_NAMES: tuple[str, ...] = V08_STREAMING_INPUT_NAMES
    OUTPUT_NAMES: tuple[str, ...] = V08_STREAMING_OUTPUT_NAMES

    def __init__(
        self,
        pred_cfg: dict[str, Any],
        pred_sd: dict[str, torch.Tensor] | None,
        voc_cfg: dict[str, Any],
        voc_sd: dict[str, torch.Tensor] | None,
    ) -> None:
        super().__init__()
        self.pred = ChotuV08Predictor(pred_cfg)
        if pred_sd is not None:
            self.pred.load_state_dict(pred_sd, strict=True)
        self.vocoder = ChotuV07Vocoder(**voc_cfg)
        if voc_sd is not None:
            self.vocoder.load_state_dict(voc_sd, strict=True)
        self.vocab_size = self.pred.vocab_size
        self.pad_id = self.pred.pad_id
        self.num_langs = self.pred.num_langs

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
        lang_id: torch.Tensor | None = None,
    ):
        ids = phoneme_chunk.to(torch.int64).clamp(0, self.vocab_size - 1)
        c_len = commit_len.reshape(1).to(torch.int64)
        if lang_id is None:
            lid = torch.zeros(1, dtype=torch.int64, device=ids.device)
        else:
            lid = lang_id.reshape(1).to(device=ids.device, dtype=torch.int64).clamp(0, self.num_langs - 1)

        enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = self.pred.unpack_conditioning(
            film_pack, prosody_stats=prosody_stats
        )

        x_enc = self.pred.emb(ids) + enc_spk.unsqueeze(1) + self.pred.lang_emb(lid).unsqueeze(1)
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
            h_dec, lf0_bias=lf0_bias, prosody_stats=prosody_stats, center_z=False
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


StreamingChotuV08TTS = ChotuV08StreamingWrapper


class ChotuV08Model(ChotuV07Model):
    """Unified Chotu TTS v0.8 Multilingual model (ChotuV08Predictor + ChotuV07Vocoder + optional MASAligner)."""

    def __init__(self, config: ChotuV08Config | None = None) -> None:
        cfg = config or ChotuV08Config()
        super().__init__(cfg)
        self.predictor = ChotuV08Predictor(self.config)

    def to_streaming(self) -> ChotuV08StreamingWrapper:
        return ChotuV08StreamingWrapper(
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
        lang_id: torch.Tensor | int | None = None,
        center_z: bool = False,
    ) -> dict[str, torch.Tensor]:
        durs, log_f0, voicing, mcep, bap, latent, voc_film = self.predictor.infer_single(
            phoneme_ids[:1],
            film_pack[:1],
            style_tokens[:1],
            prosody_stats[:1],
            gt_durs_1=gt_durs,
            style_dropout_p=style_dropout_p,
            lang_id=lang_id,
            center_z=center_z,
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


def load_v07_into_v08(model_v08: ChotuV08Model, v07_state: dict[str, Any]) -> dict[str, Any]:
    """Surgical warmstart from a Chotu v0.7 checkpoint or `state_dict` into `ChotuV08Model`.

    - Copies `emb.weight[0:179]` cleanly into `v08.predictor.emb.weight[0:179]` (preserving
      all v0.7 English phoneme embeddings while keeping `pad_id=255` zeroed).
    - Copies all matching encoder, decoder, vocoder, `style_xattn`, `out_head`, and
      `direct_pitch_head.v_head` weights.
    - Leaves `lang_emb` (row 0 = zeros, others `std=0.01`) and `DirectPitchHeadV08.f0_net`
      (zero-init final layer so step-0 F0 = exact speaker `f0_m`) cleanly initialized.
    """
    pred_sd, voc_sd = _extract_v06_pred_voc_dicts(v07_state)
    pred_own = model_v08.predictor.state_dict()
    voc_own = model_v08.vocoder.state_dict()

    loaded: list[str] = []
    transplanted: list[str] = []
    skipped: list[str] = []
    touched_own: set[str] = set()

    with torch.no_grad():
        # 1) Predictor weights
        for k, v in pred_sd.items():
            full_k = f"predictor.{k}"
            # Never overwrite DirectPitchHeadV08.f0_net with v0.7's biased f0_net weights
            if k.startswith("direct_pitch_head.f0_net."):
                skipped.append(full_k)
                continue

            if k == "emb.weight" and k in pred_own:
                dst = pred_own[k]
                n_copy = min(v.shape[0], dst.shape[0])
                if v.shape[1] == dst.shape[1]:
                    dst[:n_copy].copy_(v[:n_copy])
                    if model_v08.predictor.pad_id < dst.shape[0]:
                        dst[model_v08.predictor.pad_id].zero_()
                    if v.shape == dst.shape:
                        loaded.append(full_k)
                    else:
                        transplanted.append(full_k)
                    touched_own.add(full_k)
                else:
                    skipped.append(full_k)
                continue

            if k in pred_own and pred_own[k].shape == v.shape:
                pred_own[k].copy_(v)
                loaded.append(full_k)
                touched_own.add(full_k)
            else:
                skipped.append(full_k)

        # Ensure lang_emb[0] remains exact zero for universal zero-shot fallback
        model_v08.predictor.lang_emb.weight[0].zero_()

        # 2) Vocoder weights
        for k, v in voc_sd.items():
            full_k = f"vocoder.{k}"
            if k in voc_own and voc_own[k].shape == v.shape:
                voc_own[k].copy_(v)
                loaded.append(full_k)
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
    }


__all__ = [
    "FRONTEND_LF0_MEAN",
    "FRONTEND_LF0_STD",
    "V08_STREAMING_INPUT_NAMES",
    "V08_STREAMING_OUTPUT_NAMES",
    "ChotuV08Config",
    "DirectPitchHeadV08",
    "ChotuV08Predictor",
    "ChotuV08StreamingWrapper",
    "StreamingChotuV08TTS",
    "ChotuV08Model",
    "load_v07_into_v08",
]
