"""Chotu TTS v0.3 Architecture: FiLM Speaker Conditioning + d_dec=160 + n_fft=512 Factorized Vocoder.

~792K ONNX params, 0 ConvInteger, 896 B (224 float32) voices, 80 Hz n_fft=512 (ola_tail=212).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chotu_tts.core.dsp import (
    BLK_DILATIONS,
    LATENT_DIM,
    N_BAP,
    N_MCEP,
    N_POS_FEAT,
    DSPNeuralVocoder,
)
from chotu_tts.core.xsa import LoopedXSASWABlock


@dataclass
class ChotuV03Config:
    """Configuration for Chotu TTS v0.3 (0.98 MB INT8, 792K ONNX params, 8 voices)."""

    vocab_size: int = 179
    pad_id: int = 178
    num_speakers: int = 8
    voice_dim: int = 224  # 96d enc + 128d dec (896 B .bin)
    enc_dim: int = 96
    enc_heads: int = 4
    enc_loops: int = 4
    enc_window: int = 24
    enc_lookahead: int = 2
    dec_dim: int = 160
    dec_heads: int = 4
    dec_loops: int = 4
    dec_window: int = 40
    dec_lookahead: int = 2
    film_hidden: int = 16
    voc_dim: int = 120
    voc_mid_dim: int = 240
    head_mid: int = 48
    lookahead: int = 1
    noise_bank_len: int = 8192
    n_mcep: int = N_MCEP
    n_bap: int = N_BAP
    n_latent: int = LATENT_DIM


class ChotuV03Predictor(nn.Module):
    """Chotu v0.3 Predictor: d_enc=96, d_dec=160 (W=40, H=4, head_dim=40) + per-loop Decoder FiLM."""

    def __init__(self, cfg: dict | ChotuV03Config | None = None, voice_init: np.ndarray | None = None) -> None:
        super().__init__()
        if isinstance(cfg, ChotuV03Config):
            cfg_dict = asdict(cfg)
        else:
            cfg_dict = dict(cfg or {})

        self.vocab_size = int(cfg_dict.get("vocab_size", 179))
        self.pad_id = int(cfg_dict.get("pad_id", self.vocab_size - 1))
        self.num_speakers = int(cfg_dict.get("num_speakers", 8))
        self.voice_dim = int(cfg_dict.get("voice_dim", 224))
        self.enc_dim = int(cfg_dict.get("enc_dim", 96))
        self.dec_spk_dim = self.voice_dim - self.enc_dim  # 128
        self.dec_dim = int(cfg_dict.get("dec_dim", 160))
        self.dec_loops = int(cfg_dict.get("dec_loops", 4))
        self.film_hidden = int(cfg_dict.get("film_hidden", 16))
        self.n_mcep = int(cfg_dict.get("n_mcep", N_MCEP))
        self.n_bap = int(cfg_dict.get("n_bap", N_BAP))
        self.n_latent = int(cfg_dict.get("n_latent", LATENT_DIM))

        if voice_init is None:
            v_init = torch.randn(self.num_speakers, self.voice_dim) * 0.05
        else:
            v_init = torch.from_numpy(np.asarray(voice_init, dtype=np.float32).copy())
        self.voice_table = nn.Parameter(v_init)

        self.emb = nn.Embedding(self.vocab_size, self.enc_dim)
        self.encoder = LoopedXSASWABlock(
            dim=self.enc_dim,
            num_heads=int(cfg_dict.get("enc_heads", 4)),
            num_loops=int(cfg_dict.get("enc_loops", 4)),
            window=int(cfg_dict.get("enc_window", 24)),
            lookahead=int(cfg_dict.get("enc_lookahead", 2)),
            ffn_mult=2,
        )
        self.dur_head = nn.Sequential(
            nn.Linear(self.enc_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

        self.dec_in = nn.Linear(self.enc_dim + N_POS_FEAT, self.dec_dim)
        self.dec_spk_proj = nn.Linear(self.dec_spk_dim, self.dec_dim)
        self.dec_film = nn.Sequential(
            nn.Linear(self.dec_spk_dim, self.film_hidden),
            nn.SiLU(),
            nn.Linear(self.film_hidden, self.dec_loops * 2 * self.dec_dim),
        )
        nn.init.zeros_(self.dec_film[2].weight)
        nn.init.zeros_(self.dec_film[2].bias)

        self.decoder = LoopedXSASWABlock(
            dim=self.dec_dim,
            num_heads=int(cfg_dict.get("dec_heads", 4)),
            num_loops=self.dec_loops,
            window=int(cfg_dict.get("dec_window", 40)),
            lookahead=int(cfg_dict.get("dec_lookahead", 2)),
            ffn_mult=2,
        )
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
            "num_speakers": self.num_speakers,
            "voice_dim": self.voice_dim,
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
            "film_hidden": self.film_hidden,
            "n_mcep": self.n_mcep,
            "n_bap": self.n_bap,
            "n_latent": self.n_latent,
        }

    def get_dec_spk(self, speaker_id: torch.Tensor) -> torch.Tensor:
        return self.voice_table[speaker_id.reshape(-1)][:, self.enc_dim :]

    def encode_phonemes(
        self, phoneme_ids: torch.Tensor, speaker_id: torch.Tensor, p_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vv = self.voice_table[speaker_id.reshape(-1)]
        x = self.emb(phoneme_ids) + vv[:, : self.enc_dim].unsqueeze(1)
        enc = self.encoder(x, mask=p_mask)
        return enc, self.dur_head(enc).squeeze(-1)

    def _split_outputs(
        self, out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        log_f0 = out[:, :, 0] * self.lf0_std + self.lf0_mean
        v_logit = out[:, :, 1]
        mcep = out[:, :, 2 : 2 + self.n_mcep] * self.mcep_std + self.mcep_mean
        bap = 0.03 + 0.97 * torch.sigmoid(out[:, :, 2 + self.n_mcep : 2 + self.n_mcep + self.n_bap])
        latent = out[:, :, 2 + self.n_mcep + self.n_bap :]
        return log_f0, v_logit, mcep, bap, latent

    def decode_frames(
        self,
        exp_enc: torch.Tensor,
        pos_feats: torch.Tensor,
        speaker_id: torch.Tensor,
        f_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dec_spk = self.get_dec_spk(speaker_id)
        bsz = dec_spk.shape[0]
        film = self.dec_film(dec_spk).view(bsz, self.dec_loops, 2, self.dec_dim)
        h = self.dec_in(torch.cat([exp_enc, pos_feats], dim=-1)) + self.dec_spk_proj(dec_spk).unsqueeze(1)
        h = self.decoder(h, mask=f_mask, film=film)
        return self._split_outputs(self.out_head(h))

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

    def infer_single(
        self,
        phoneme_ids_1: torch.Tensor,
        speaker_id_1: torch.Tensor,
        gt_durs_1: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        enc, log_dur_pred = self.encode_phonemes(phoneme_ids_1, speaker_id_1, p_mask=None)
        if gt_durs_1 is None:
            durs = torch.clamp(torch.round(torch.exp(torch.clamp(log_dur_pred[0], 0.0, 4.0))), min=1.0).long()
        else:
            durs = gt_durs_1.long()
        exp_enc, pos_feats = self.build_expansion_single(enc, durs, frame_offset=0)
        log_f0, v_logit, mcep, bap, latent = self.decode_frames(exp_enc, pos_feats, speaker_id_1, f_mask=None)
        return durs, torch.clamp(log_f0, 3.85, 6.2), torch.sigmoid(v_logit), mcep, bap, latent


class ChotuV03Vocoder(DSPNeuralVocoder):
    """Chotu v0.3 Vocoder: DSPNeuralVocoder + per-block FiLM MLP from dec_spk [B, 128]."""

    def __init__(
        self,
        dim: int = 120,
        mid_dim: int = 240,
        head_mid: int = 48,
        spk_dim: int = 128,
        film_hidden: int = 16,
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
        self.spk_dim = int(spk_dim)
        self.film_hidden = int(film_hidden)
        self.voc_film = nn.Sequential(
            nn.Linear(self.spk_dim, self.film_hidden),
            nn.SiLU(),
            nn.Linear(self.film_hidden, len(BLK_DILATIONS) * 2 * self.dim),
        )
        nn.init.zeros_(self.voc_film[2].weight)
        nn.init.zeros_(self.voc_film[2].bias)

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg.update({"spk_dim": self.spk_dim, "film_hidden": self.film_hidden})
        return cfg

    def forward(
        self,
        log_f0: torch.Tensor,
        voicing: torch.Tensor,
        mcep: torch.Tensor,
        bap: torch.Tensor,
        latent: torch.Tensor | None = None,
        dec_spk: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = log_f0.shape[0]
        if dec_spk is None:
            dec_spk = torch.zeros((bsz, self.spk_dim), device=log_f0.device, dtype=log_f0.dtype)
        film = self.voc_film(dec_spk).view(bsz, len(self.blocks), 2, self.dim)
        return super().forward(log_f0, voicing, mcep, bap, latent=latent, voc_film=film)

    def forward_stream(
        self,
        log_f0: torch.Tensor,
        voicing: torch.Tensor,
        mcep: torch.Tensor,
        bap: torch.Tensor,
        latent: torch.Tensor | None,
        dec_spk: torch.Tensor,
        stem_buf: torch.Tensor,
        conv_buf: torch.Tensor,
        phase_state: torch.Tensor,
        ola_tail: torch.Tensor,
        noise_pos: torch.Tensor,
        next_x80: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = log_f0.shape[0]
        film = self.voc_film(dec_spk).view(bsz, len(self.blocks), 2, self.dim)
        return super().forward_stream(
            log_f0,
            voicing,
            mcep,
            bap,
            latent,
            film,
            stem_buf,
            conv_buf,
            phase_state,
            ola_tail,
            noise_pos,
            next_x80=next_x80,
        )


class StreamingChotuV03TTS(nn.Module):
    """Unified 100% Streaming Chotu TTS v0.3 module for ONNX opset 17 export (no voice_table)."""

    def __init__(
        self,
        pred_cfg: dict,
        pred_sd: dict | None,
        voc_cfg: dict,
        voc_sd: dict | None,
    ) -> None:
        super().__init__()
        self.vocab_size = int(pred_cfg["vocab_size"])
        self.pad_id = int(pred_cfg.get("pad_id", self.vocab_size - 1))
        self.enc_dim = int(pred_cfg["enc_dim"])
        self.dec_spk_dim = int(pred_cfg["voice_dim"]) - self.enc_dim
        self.dec_dim = int(pred_cfg["dec_dim"])
        self.dec_loops = int(pred_cfg["dec_loops"])
        self.film_hidden = int(pred_cfg["film_hidden"])
        self.n_mcep = int(pred_cfg["n_mcep"])
        self.n_bap = int(pred_cfg["n_bap"])
        self.n_latent = int(pred_cfg["n_latent"])

        self.emb = nn.Embedding(self.vocab_size, self.enc_dim)
        self.encoder = LoopedXSASWABlock(
            dim=self.enc_dim,
            num_heads=int(pred_cfg["enc_heads"]),
            num_loops=int(pred_cfg["enc_loops"]),
            window=int(pred_cfg["enc_window"]),
            lookahead=int(pred_cfg["enc_lookahead"]),
            ffn_mult=2,
        )
        self.dur_head = nn.Sequential(
            nn.Linear(self.enc_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.dec_in = nn.Linear(self.enc_dim + N_POS_FEAT, self.dec_dim)
        self.dec_spk_proj = nn.Linear(self.dec_spk_dim, self.dec_dim)
        self.dec_film = nn.Sequential(
            nn.Linear(self.dec_spk_dim, self.film_hidden),
            nn.SiLU(),
            nn.Linear(self.film_hidden, self.dec_loops * 2 * self.dec_dim),
        )
        self.decoder = LoopedXSASWABlock(
            dim=self.dec_dim,
            num_heads=int(pred_cfg["dec_heads"]),
            num_loops=self.dec_loops,
            window=int(pred_cfg["dec_window"]),
            lookahead=int(pred_cfg["dec_lookahead"]),
            ffn_mult=2,
        )
        self.out_head = nn.Linear(self.dec_dim, 2 + self.n_mcep + self.n_bap + self.n_latent)

        self.register_buffer("lf0_mean", torch.tensor(4.95303, dtype=torch.float32))
        self.register_buffer("lf0_std", torch.tensor(0.32925, dtype=torch.float32))
        self.register_buffer("mcep_mean", torch.zeros(self.n_mcep, dtype=torch.float32))
        self.register_buffer("mcep_std", torch.ones(self.n_mcep, dtype=torch.float32))

        if pred_sd is not None:
            filtered = {k: v for k, v in pred_sd.items() if k != "voice_table"}
            self.load_state_dict(filtered, strict=False)

        self.vocoder = ChotuV03Vocoder(**voc_cfg)
        if voc_sd is not None:
            self.vocoder.load_state_dict(voc_sd)

    def init_states(self, batch_size: int = 1):
        enc_kv = self.encoder.init_kv_cache(batch_size=batch_size)
        dec_kv = self.decoder.init_kv_cache(batch_size=batch_size)
        enc_pos = torch.zeros(1, dtype=torch.int64)
        dec_pos = torch.zeros(1, dtype=torch.int64)
        stem_buf, conv_buf, phase_state, ola_tail, noise_pos = self.vocoder.init_states(batch_size=batch_size)
        return enc_kv, dec_kv, enc_pos, dec_pos, stem_buf, conv_buf, phase_state, ola_tail, noise_pos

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
        ids = phoneme_chunk.to(torch.int64).clamp(0, self.pad_id)
        c_len = commit_len.reshape(1).to(torch.int64)
        enc_spk = voice_vec[:, : self.enc_dim].unsqueeze(1)
        dec_spk = voice_vec[:, self.enc_dim :]

        x_enc = self.emb(ids) + enc_spk
        enc_chunk, new_enc_kv, new_enc_pos = self.encoder.forward_step(x_enc, enc_kv, enc_pos, commit_len=c_len)
        log_dur_chunk = self.dur_head(enc_chunk).squeeze(-1)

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
        dec_film = self.dec_film(dec_spk).view(1, self.dec_loops, 2, self.dec_dim)
        h_dec = self.dec_in(torch.cat([exp_enc, pos_feats], dim=-1)) + self.dec_spk_proj(dec_spk).unsqueeze(1)
        h_dec, new_dec_kv, new_dec_pos = self.decoder.forward_step(
            h_dec, dec_kv, dec_pos, commit_len=dec_commit_len, film=dec_film
        )
        out = self.out_head(h_dec)
        log_f0_all = torch.clamp(out[:, :, 0] * self.lf0_std + self.lf0_mean, 3.85, 6.2)
        voicing_all = torch.sigmoid(out[:, :, 1])
        mcep_all = out[:, :, 2 : 2 + self.n_mcep] * self.mcep_std + self.mcep_mean
        bap_all = 0.03 + 0.97 * torch.sigmoid(out[:, :, 2 + self.n_mcep : 2 + self.n_mcep + self.n_bap])
        latent_all = out[:, :, 2 + self.n_mcep + self.n_bap :]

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
                dec_spk,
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


class ChotuV03Model(nn.Module):
    """Unified Chotu TTS v0.3 model (predictor + vocoder) with streaming export helper."""

    def __init__(self, config: ChotuV03Config | None = None) -> None:
        super().__init__()
        self.config = config or ChotuV03Config()
        self.predictor = ChotuV03Predictor(self.config)
        self.vocoder = ChotuV03Vocoder(
            dim=self.config.voc_dim,
            mid_dim=self.config.voc_mid_dim,
            head_mid=self.config.head_mid,
            spk_dim=self.config.voice_dim - self.config.enc_dim,
            film_hidden=self.config.film_hidden,
            latent_dim=self.config.n_latent,
            lookahead=self.config.lookahead,
            noise_bank_len=self.config.noise_bank_len,
        )

    def get_config(self) -> dict:
        return asdict(self.config)

    def to_streaming(self) -> StreamingChotuV03TTS:
        return StreamingChotuV03TTS(
            self.predictor.get_config(),
            self.predictor.state_dict(),
            self.vocoder.get_config(),
            self.vocoder.state_dict(),
        )

    def forward(
        self,
        phoneme_ids: torch.Tensor,
        speaker_id: torch.Tensor | None = None,
        gt_durs: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if speaker_id is None:
            speaker_id = torch.zeros((phoneme_ids.shape[0],), device=phoneme_ids.device, dtype=torch.long)
        durs, log_f0, voicing, mcep, bap, latent = self.predictor.infer_single(
            phoneme_ids[:1], speaker_id[:1], gt_durs_1=gt_durs
        )
        dec_spk = self.predictor.get_dec_spk(speaker_id[:1])
        waveform = self.vocoder(log_f0, voicing, mcep, bap, latent, dec_spk=dec_spk)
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
    "ChotuV03Config",
    "ChotuV03Predictor",
    "ChotuV03Vocoder",
    "StreamingChotuV03TTS",
    "ChotuV03Model",
]
