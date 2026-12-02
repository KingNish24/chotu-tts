"""Chotu TTS v0.6 Cross-Text 1-Clip-Per-Speaker Similarity Trainer (`GLOBE_V2` + `v04_data`).

50/50 Alternating Training Loop (2-CPU polite `OMP_NUM_THREADS=2`, RSS < 1.55 GB,
ZERO `onnxruntime` inside the training process):
  - Even steps (50% — LibriTTS-R Paired Anchor on `v04_data`):
      Paired mel/STFT/mcep/F0/bap/voicing/dur + 50% GT vocoder anchor + GAN
      (`CombinedDiscriminators`) -> keeps pronunciation & 4.2+ UTMOS rock-solid.
  - Odd steps (50% — GLOBE `val+test` Cross-Text Cloning Loop on `globe_refs`):
      * Sample B=4 unique GLOBE speakers (1 clip `ref_16k` each, 1.5-3.0s crop + aug).
      * Run `cloner(ref_16k)` -> `(film_pack, style_tokens, prosody_stats, spk_id)`.
      * Sample B=4 DIFFERENT phoneme sequences from `v04_data`, expand via predicted
        durations and crop to `crop_f=64` frames -> `ChotuV06Model` -> `wav_pred`.
      * Similarity-First Losses:
          1. WeSpeaker cosine + 0.5 * masked speaker InfoNCE (tau=0.07, w=3.0)
          2. Alkove Cloner distillation cosine + 0.5 * masked InfoNCE (tau=0.07, w=0.6)
          3. Pitch anchor: L1(mean_voiced_lf0_pred, ref_lf0_means) (w=1.0)
          4. UTMOS guard every 2 odd steps: ReLU(4.3 - UTMOS(wav_pred)) (w=0.8)

Evaluates every `--eval-every 1000` steps on BOTH `v04_data` unseen speakers AND
`globe_refs` held-out multi-accent speakers, saving `v06_sim_best.pt` and
`v06_sim_latest.pt` with ZERO mid-training `fork()` export subprocesses.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["MKL_DYNAMIC"] = "FALSE"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
if hasattr(os, "sched_getaffinity"):
    _allowed = sorted(os.sched_getaffinity(0))[:2]
    if _allowed:
        try:
            os.sched_setaffinity(0, set(_allowed))
        except OSError:
            pass

import argparse
import inspect
import io
import json
import math
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from chotu_tts.core.aligner import MASAligner
from chotu_tts.core.dsp import N_POS_FEAT, compute_mcd_and_sc
from chotu_tts.core.wespeaker import WESPEAKER_FILE, WeSpeakerResNet34PT
from chotu_tts.models.v06 import ChotuV06Config, ChotuV06Model
from chotu_tts.train.data import (
    FS,
    HOP,
    N_BAP,
    N_MCEP,
    V04Dataset,
    build_crop_tensors,
    prepare_full_batch,
)
from chotu_tts.train.losses import (
    CombinedDiscriminators,
    OvernightLoss,
    forward_utmos_diff,
    get_rss_mb,
    load_utmos_bf16,
    score_utmos_full_24k,
    trim_memory,
)
from chotu_tts.v06.cloner import EndToEndVoiceCloner
from chotu_tts.v06.redim_cloner import EndToEndReDimCAMCloner, ReDimCAMCloner
from chotu_tts.v06.train_v06_12h import (
    CLONER_SR,
    _augment_ref_audio_16k,
    _build_speaker_clip_index,
    _call_decode_frames,
    _compute_speaker_lf0_means,
    _infer_single_v06,
    _load_alkove_embs,
    _resample_24k_to_16k_torch,
    _run_export_subprocess,
    _sample_same_speaker_ref_audio_16k,
    _save_v06_ckpt,
    masked_speaker_infonce_loss,
)


@dataclass
class V06SimTrainConfig:
    """Configuration for the Chotu v0.6 Cross-Text Similarity Trainer."""

    v04_dir: Path = Path("data/v04_data")
    globe_dir: Path = Path("data/globe_refs")
    ckpt_dir: Path = Path("checkpoints/v06_sim")
    export_dir: Path = Path("exports/chotu_v06_sim")
    resume_ckpt: Path | None = None
    v05_ckpt: Path | None = None
    repo_id: str = "KingNish/Chotu-TTS-v0.6"
    space_dir: str = ""
    space_repo_id: str = "KingNish/Chotu-TTS"
    hours: float = 2.0
    batch_size: int = 4
    crop_frames: int = 64
    min_crop_sec: float = 3.0
    max_crop_sec: float = 6.0
    eval_every: int = 1000
    ws_weight: float = 3.5
    alk_weight: float = 0.6
    f0_weight: float = 2.0
    disp_weight: float = 0.5
    utmos_weight: float = 0.8
    utmos_floor: float = 4.3
    cloner_lr: float = 3.0e-5
    infonce_temp: float = 0.07
    style_dropout: float = 0.30
    threads: int = 2
    seed: int = 42
    use_compile: bool = False
    no_upload: bool = False
    smoke_test: bool = False


def dec_spk_dispersion_loss(
    dec_spk: torch.Tensor,
    spk_ids: torch.Tensor | Sequence[int] | np.ndarray,
) -> torch.Tensor:
    """Prevent speaker-embedding collapse via pairwise repulsion + zero-mean penalty."""
    bsz = dec_spk.shape[0]
    if bsz < 2:
        return dec_spk.sum() * 0.0
    z = F.normalize(dec_spk, p=2, dim=-1)
    cos_mat = z @ z.T
    sids = torch.as_tensor(spk_ids, device=dec_spk.device, dtype=torch.long)
    diff_mask = sids.unsqueeze(1) != sids.unsqueeze(0)
    if bool(diff_mask.any()):
        l_unif = F.relu(cos_mat[diff_mask] - 0.15).pow(2).mean()
    else:
        l_unif = dec_spk.sum() * 0.0
    l_mean = 0.2 * dec_spk.mean(dim=0).pow(2).mean()
    return l_unif + l_mean


class GlobeRefsDataset:
    """Lightweight reader for 1-clip-per-speaker GLOBE_V2 reference bank."""

    def __init__(self, globe_dir: Path) -> None:
        self.globe_dir = Path(globe_dir)
        self.meta = json.loads((self.globe_dir / "meta.json").read_text(encoding="utf-8"))
        self.audio_offsets = np.load(self.globe_dir / "audio_offsets.npy")
        self.audio_lens = np.load(self.globe_dir / "audio_lens.npy")
        self.ws_embs = np.load(self.globe_dir / "ws_embs.npy").astype(np.float32)
        self.alkove_embs = np.load(self.globe_dir / "alkove_embs.npy").astype(np.float32)
        self.lf0_means = np.load(self.globe_dir / "lf0_means.npy").astype(np.float32)
        self.split = np.load(self.globe_dir / "split.npy").astype(np.int32)

        # Ensure L2 normalization
        self.ws_embs = self.ws_embs / (np.linalg.norm(self.ws_embs, axis=-1, keepdims=True) + 1e-12)
        self.alkove_embs = self.alkove_embs / (
            np.linalg.norm(self.alkove_embs, axis=-1, keepdims=True) + 1e-12
        )

        self.train_idx = np.where(self.split == 0)[0]
        self.unseen_idx = np.where(self.split == 2)[0]
        if len(self.train_idx) == 0:
            self.train_idx = np.arange(len(self.split))
        self._ogg_f = open(self.globe_dir / "audio_16k.ogg.bin", "rb")

    def close(self) -> None:
        if getattr(self, "_ogg_f", None) is not None and not self._ogg_f.closed:
            self._ogg_f.close()

    def read_pcm_16k(self, idx: int) -> np.ndarray:
        off = int(self.audio_offsets[idx])
        ln = int(self.audio_lens[idx])
        self._ogg_f.seek(off)
        raw = self._ogg_f.read(ln)
        wav, _sr = sf.read(io.BytesIO(raw), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return np.asarray(wav, dtype=np.float32).ravel()

    def sample_batch(
        self,
        bs: int,
        rng: np.random.Generator,
        min_sec: float = 1.5,
        max_sec: float = 3.0,
        augment: bool = True,
    ) -> dict[str, Any]:
        """Sample B unique GLOBE training speakers with 1.5-3.0s 16 kHz crops."""
        pool = self.train_idx
        n_pick = min(bs, len(pool))
        replace = len(pool) < bs
        spk_idx = rng.choice(pool, size=bs if replace else n_pick, replace=replace)

        crop_16k = int(rng.integers(int(min_sec * CLONER_SR), int(max_sec * CLONER_SR) + 1))
        wavs = torch.zeros((len(spk_idx), crop_16k), dtype=torch.float32)
        for bi, si in enumerate(spk_idx):
            pcm = self.read_pcm_16k(int(si))
            if len(pcm) >= crop_16k:
                st = int(rng.integers(0, len(pcm) - crop_16k + 1))
                seg = pcm[st : st + crop_16k]
            else:
                seg = np.pad(pcm, (0, crop_16k - len(pcm)), mode="constant")
            wavs[bi] = torch.from_numpy(seg)

        if augment:
            wavs = _augment_ref_audio_16k(wavs, rng)

        return {
            "ref_16k": wavs,
            "spk_ids": [int(i) for i in spk_idx],
            "ws_embs": torch.from_numpy(self.ws_embs[spk_idx].copy()),
            "alk_embs": torch.from_numpy(self.alkove_embs[spk_idx].copy()),
            "lf0_means": torch.from_numpy(self.lf0_means[spk_idx].copy()),
        }


def _build_predicted_crop_expansion(
    enc: torch.Tensor,
    log_dur_p: torch.Tensor,
    p_lens: Sequence[int],
    crop_f: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand `enc [B, P, D]` via predicted durations and crop to `crop_f` frames.

    Returns `(exp_enc [B, crop_f, D], pos_feats [B, crop_f, 6], f_mask [B, crop_f])`
    with gradients preserved into `enc`.
    """
    bsz, _p_max, enc_dim = enc.shape
    device = enc.device
    p2f = torch.zeros((bsz, crop_f), dtype=torch.long, device=device)
    pos = torch.zeros((bsz, crop_f, N_POS_FEAT), dtype=torch.float32, device=device)
    f_mask = torch.zeros((bsz, crop_f), dtype=torch.float32, device=device)

    for bi in range(bsz):
        plen = max(1, int(p_lens[bi]))
        durs = (
            torch.clamp(
                torch.round(torch.exp(torch.clamp(log_dur_p[bi, :plen].detach(), 0.0, 3.5))),
                min=1.0,
            )
            .long()
            .cpu()
            .numpy()
        )
        total_f = int(durs.sum())
        p2f_full = np.repeat(np.arange(plen, dtype=np.int64), durs)
        pos_full = np.zeros((total_f, N_POS_FEAT), dtype=np.float32)

        cursor = 0
        for d in durs:
            di = int(d)
            if di == 1:
                rel = np.array([0.5], dtype=np.float32)
            else:
                rel = np.linspace(0.0, 1.0, di, dtype=np.float32)
            inv = 1.0 - rel
            log_d = math.log(float(di) + 1.0)
            pos_full[cursor : cursor + di, 0] = rel
            pos_full[cursor : cursor + di, 1] = inv
            pos_full[cursor : cursor + di, 2] = np.sin(math.pi * rel)
            pos_full[cursor : cursor + di, 3] = np.cos(math.pi * rel)
            pos_full[cursor : cursor + di, 4] = log_d
            pos_full[cursor : cursor + di, 5] = (np.arange(cursor, cursor + di, dtype=np.float32) / max(total_f - 1, 1))
            cursor += di

        if total_f >= crop_f:
            st = int(rng.integers(0, total_f - crop_f + 1))
            ln = crop_f
        else:
            st = 0
            ln = total_f

        p2f[bi, :ln] = torch.from_numpy(p2f_full[st : st + ln]).to(device)
        pos[bi, :ln] = torch.from_numpy(pos_full[st : st + ln]).to(device)
        f_mask[bi, :ln] = 1.0

    b_idx = torch.arange(bsz, device=device).unsqueeze(1)
    exp_enc = enc[b_idx, p2f, :]
    return exp_enc, pos, f_mask


@torch.no_grad()
def _evaluate_v04_unseen(
    cloner: EndToEndVoiceCloner | EndToEndReDimCAMCloner,
    pred: nn.Module,
    voc: nn.Module,
    ds: V04Dataset,
    alkove_embs: np.ndarray | None,
    all_spk_to_clips: dict[int, list[int]],
    ws_pt: WeSpeakerResNet34PT | None,
    utmos: nn.Module | None,
    max_clips: int = 8,
) -> dict[str, float]:
    cloner.eval()
    pred.eval()
    voc.eval()

    utmos_l: list[float] = []
    ws_l: list[float] = []
    alk_l: list[float] = []
    mcd_l: list[float] = []

    eval_list = ds.unseen_eval_idx[:max_clips] if max_clips > 0 else ds.unseen_eval_idx
    for ci in eval_list:
        ci_i = int(ci)
        c = ds.get_clip(ci_i)
        sid = c["speaker_id"]

        cands = all_spk_to_clips.get(sid, [ci_i])
        others = [x for x in cands if x != ci_i]
        ref_ci = others[0] if others else ci_i
        ref_len = min(int(ds.pcm_lens[ref_ci]), 4 * FS)
        ref_24k = ds.read_pcm_slice(int(ds.a_offs[ref_ci]), int(ds.a_lens[ref_ci]), 0, max(ref_len, FS))
        ref_16k = _resample_24k_to_16k_torch(torch.from_numpy(ref_24k).unsqueeze(0))

        cloner_out = cloner(ref_16k)
        if alkove_embs is not None:
            alk_tgt = alkove_embs[ref_ci]
            alk_l.append(float(np.dot(cloner_out.spk_id[0].detach().cpu().numpy(), alk_tgt)))

        ids_t = torch.from_numpy(c["ids"]).long().unsqueeze(0)
        _durs, lf0, voi, mcep, bap, lat, voc_film = _infer_single_v06(
            pred,
            ids_t,
            cloner_out.film_pack,
            cloner_out.style_tokens,
            cloner_out.prosody_stats,
        )
        wav_p = voc(lf0, voi, mcep, bap, lat, voc_film)
        wav_np = wav_p.squeeze(0).cpu().numpy()
        n_s = len(wav_np)

        gt_np = ds.read_pcm_slice(c["a_off"], c["a_len"], 0, min(n_s, c["pcm_len"]))
        n_min = min(len(gt_np), n_s)
        if n_min >= HOP * 4:
            mcd, _ = compute_mcd_and_sc(gt_np[:n_min], wav_np[:n_min])
            if math.isfinite(mcd):
                mcd_l.append(float(mcd))
        if ws_pt is not None and n_s >= 8000:
            emb_p = ws_pt(wav_p)[0].detach().cpu().numpy()
            ws_l.append(float(np.dot(emb_p, c["spk_emb"])))
        if utmos is not None and n_s >= 8000:
            utmos_l.append(float(score_utmos_full_24k(utmos, wav_p)))

    trim_memory()
    return {
        "utmos": round(float(np.mean(utmos_l)) if utmos_l else 0.0, 4),
        "ws_cos": round(float(np.mean(ws_l)) if ws_l else 0.0, 4),
        "alk_cos": round(float(np.mean(alk_l)) if alk_l else 0.0, 4),
        "mcd": round(float(np.mean(mcd_l)) if mcd_l else 0.0, 3),
    }


@torch.no_grad()
def _evaluate_globe_unseen(
    cloner: EndToEndVoiceCloner | EndToEndReDimCAMCloner,
    pred: nn.Module,
    voc: nn.Module,
    globe_ds: GlobeRefsDataset,
    v04_ds: V04Dataset,
    ws_pt: WeSpeakerResNet34PT | None,
    utmos: nn.Module | None,
    max_speakers: int = 30,
) -> dict[str, float]:
    """Cross-text evaluation on held-out multi-accent GLOBE speakers."""
    cloner.eval()
    pred.eval()
    voc.eval()

    utmos_l: list[float] = []
    ws_l: list[float] = []
    alk_l: list[float] = []

    eval_spks = globe_ds.unseen_idx[:max_speakers] if max_speakers > 0 else globe_ds.unseen_idx
    if len(eval_spks) == 0:
        return {"utmos": 0.0, "ws_cos": 0.0, "alk_cos": 0.0, "n_spks": 0}

    text_pool = v04_ds.unseen_eval_idx if len(v04_ds.unseen_eval_idx) > 0 else v04_ds.train_idx
    for idx_i, si in enumerate(eval_spks):
        si_i = int(si)
        pcm16 = globe_ds.read_pcm_16k(si_i)
        max_len = 4 * CLONER_SR
        if len(pcm16) > max_len:
            pcm16 = pcm16[:max_len]
        elif len(pcm16) < CLONER_SR:
            pcm16 = np.pad(pcm16, (0, CLONER_SR - len(pcm16)), mode="constant")
        ref_16k = torch.from_numpy(pcm16).unsqueeze(0)

        cloner_out = cloner(ref_16k)
        alk_l.append(float(np.dot(cloner_out.spk_id[0].detach().cpu().numpy(), globe_ds.alkove_embs[si_i])))

        text_ci = int(text_pool[idx_i % len(text_pool)])
        c = v04_ds.get_clip(text_ci)
        ids_t = torch.from_numpy(c["ids"]).long().unsqueeze(0)
        _durs, lf0, voi, mcep, bap, lat, voc_film = _infer_single_v06(
            pred,
            ids_t,
            cloner_out.film_pack,
            cloner_out.style_tokens,
            cloner_out.prosody_stats,
        )
        wav_p = voc(lf0, voi, mcep, bap, lat, voc_film)
        n_s = int(wav_p.shape[-1])

        if ws_pt is not None and n_s >= 8000:
            emb_p = ws_pt(wav_p)[0].detach().cpu().numpy()
            ws_l.append(float(np.dot(emb_p, globe_ds.ws_embs[si_i])))
        if utmos is not None and n_s >= 8000:
            utmos_l.append(float(score_utmos_full_24k(utmos, wav_p)))

    trim_memory()
    return {
        "utmos": round(float(np.mean(utmos_l)) if utmos_l else 0.0, 4),
        "ws_cos": round(float(np.mean(ws_l)) if ws_l else 0.0, 4),
        "alk_cos": round(float(np.mean(alk_l)) if alk_l else 0.0, 4),
        "n_spks": len(eval_spks),
    }


def train_v06_sim(cfg: V06SimTrainConfig) -> dict[str, Any]:
    """Run the 50/50 alternating LibriTTS-R + GLOBE cross-text similarity trainer."""
    stop_requested = False

    def _on_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(f"[signal] Received {signum}; finishing current step cleanly.", flush=True)

    try:
        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)
    except ValueError:
        pass

    torch.set_num_threads(max(1, cfg.threads))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    t_global = time.perf_counter()

    cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)

    v04_ds = V04Dataset(cfg.v04_dir)
    globe_ds = GlobeRefsDataset(cfg.globe_dir)
    alkove_v04 = _load_alkove_embs(cfg.v04_dir)

    gstats = v04_ds.meta["global_stats"]
    lf0_mean = float(gstats["log_f0_mean"])
    lf0_std = float(gstats["log_f0_std"])
    mcep_mean = np.asarray(gstats["mcep_mean"], dtype=np.float32)
    mcep_std = np.asarray(gstats["mcep_std"], dtype=np.float32)
    pad_id = int(v04_ds.meta.get("pad_id", 178))

    train_spk_to_clips = _build_speaker_clip_index(v04_ds, v04_ds.train_idx)
    all_spk_to_clips = _build_speaker_clip_index(v04_ds, np.arange(len(v04_ds.speaker_id)))

    is_redim = False
    cloner: EndToEndVoiceCloner | EndToEndReDimCAMCloner = EndToEndVoiceCloner()
    model = ChotuV06Model(ChotuV06Config())
    pred = model.predictor
    voc = model.vocoder
    mas = MASAligner(enc_dim=96, feat_dim=N_MCEP + 2, align_dim=64, prior_scaling=1.0)
    disc = CombinedDiscriminators()

    has_mas = False
    has_disc = False
    if cfg.resume_ckpt is not None:
        if not cfg.resume_ckpt.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {cfg.resume_ckpt}")
        ck = torch.load(cfg.resume_ckpt, map_location="cpu", weights_only=False)
        cloner_cfg = ck.get("cloner_config", {})
        if isinstance(cloner_cfg, dict) and cloner_cfg.get("cloner_arch") == "redim_cam":
            is_redim = True
            inner_sig = inspect.signature(ReDimCAMCloner.__init__)
            valid_cfg = {k: v for k, v in cloner_cfg.items() if k in inner_sig.parameters}
            cloner = EndToEndReDimCAMCloner(cloner=ReDimCAMCloner(**valid_cfg))
        if "cloner_state_dict" in ck:
            cloner.load_state_dict(ck["cloner_state_dict"], strict=False)
        if "pred_state_dict" in ck:
            pred.load_state_dict(ck["pred_state_dict"], strict=False)
        elif cfg.v05_ckpt is not None and cfg.v05_ckpt.is_file():
            model.warmstart_from_v05(cfg.v05_ckpt)
            print(f"[v0.6 sim] Warm-started predictor/vocoder from v05 fallback: {cfg.v05_ckpt}", flush=True)
        if "vocoder_state_dict" in ck:
            voc.load_state_dict(ck["vocoder_state_dict"], strict=False)
        if "mas_state_dict" in ck:
            mas.load_state_dict(ck["mas_state_dict"], strict=False)
            has_mas = True
        if "disc_state_dict" in ck:
            disc.load_state_dict(ck["disc_state_dict"], strict=False)
            has_disc = True
        # Fallback to --v05-ckpt for mas/disc if missing from --resume
        if (not has_mas or not has_disc) and cfg.v05_ckpt is not None and cfg.v05_ckpt.is_file():
            ck_v05 = torch.load(cfg.v05_ckpt, map_location="cpu", weights_only=False)
            loaded_fb: list[str] = []
            if not has_mas and "mas_state_dict" in ck_v05:
                mas.load_state_dict(ck_v05["mas_state_dict"], strict=False)
                has_mas = True
                loaded_fb.append("mas")
            if not has_disc and "disc_state_dict" in ck_v05:
                disc.load_state_dict(ck_v05["disc_state_dict"], strict=False)
                has_disc = True
                loaded_fb.append("disc")
            if loaded_fb:
                print(
                    f"[v0.6 sim] Loaded fallback {'/'.join(loaded_fb)} from {cfg.v05_ckpt}",
                    flush=True,
                )
            del ck_v05
        # Preserve pred.lf0_mean / lf0_std / mcep_mean / mcep_std from resumed checkpoint
        if hasattr(pred, "lf0_mean"):
            lf0_mean = float(pred.lf0_mean.item())
        if hasattr(pred, "lf0_std"):
            lf0_std = float(pred.lf0_std.item())
        if hasattr(pred, "mcep_mean"):
            mcep_mean = pred.mcep_mean.detach().cpu().numpy().astype(np.float32)
        if hasattr(pred, "mcep_std"):
            mcep_std = pred.mcep_std.detach().cpu().numpy().astype(np.float32)
        print(
            f"[v0.6 sim] Resumed cloner({'redim_cam' if is_redim else 'convnext'})/pred/voc "
            f"(mas={'OK' if has_mas else 'init'}, disc={'OK' if has_disc else 'init'}) from {cfg.resume_ckpt} "
            f"(preserved lf0_mean={lf0_mean:.4f}, lf0_std={lf0_std:.4f})",
            flush=True,
        )
        del ck
        trim_memory()
    else:
        with torch.no_grad():
            if hasattr(pred, "lf0_mean"):
                pred.lf0_mean.fill_(lf0_mean)
            if hasattr(pred, "lf0_std"):
                pred.lf0_std.fill_(lf0_std)
            if hasattr(pred, "mcep_mean"):
                pred.mcep_mean.copy_(torch.from_numpy(mcep_mean))
            if hasattr(pred, "mcep_std"):
                pred.mcep_std.copy_(torch.from_numpy(mcep_std))

    ckpt_prefix = "v06_redim_joint" if is_redim else "v06_sim"
    best_ckpt = cfg.ckpt_dir / f"{ckpt_prefix}_best.pt"
    latest_ckpt = cfg.ckpt_dir / f"{ckpt_prefix}_latest.pt"

    spk_lf0_means = _compute_speaker_lf0_means(v04_ds, lf0_mean)

    for p in mas.parameters():
        p.requires_grad_(False)
    mas.eval()

    # Pure-PyTorch WeSpeaker (ZERO onnxruntime!) and bf16 UTMOS22Strong
    ws_pt: WeSpeakerResNet34PT | None = None
    ws_onnx_path = cfg.v04_dir / WESPEAKER_FILE
    if not ws_onnx_path.is_file():
        ws_onnx_path = cfg.globe_dir / WESPEAKER_FILE
    load_eval_models = (not cfg.smoke_test) or (len(v04_ds.train_idx) >= 50)
    if ws_onnx_path.is_file() and load_eval_models:
        ws_pt = WeSpeakerResNet34PT(onnx_path=ws_onnx_path, orig_sr=FS, freeze=True)
    utmos = load_utmos_bf16() if load_eval_models else None

    criterion = OvernightLoss(sr=FS)

    cloner_params = [p for p in cloner.cloner.parameters() if p.requires_grad]
    pred_params = list(pred.parameters())
    voc_params = list(voc.parameters())
    for p in cloner_params + pred_params + voc_params:
        p.requires_grad_(True)

    cloner_min_lr = min(1.0e-5, 0.15 * cfg.cloner_lr)
    opt_g = torch.optim.AdamW(
        [
            {"params": voc_params, "lr": 6.0e-5},
            {"params": pred_params, "lr": 4.0e-5},
            {"params": cloner_params, "lr": cfg.cloner_lr},
        ],
        betas=(0.8, 0.99),
        weight_decay=1e-4,
        foreach=True,
    )
    opt_d = torch.optim.AdamW(
        disc.parameters(),
        lr=1.2e-4,
        betas=(0.8, 0.99),
        weight_decay=1e-4,
        foreach=True,
    )

    if cfg.use_compile and not cfg.smoke_test and hasattr(torch, "compile"):
        try:
            voc.forward = torch.compile(voc.forward, dynamic=True)  # type: ignore[method-assign]
            disc.forward = torch.compile(disc.forward, dynamic=True)  # type: ignore[method-assign]
            cloner.cloner.forward = torch.compile(cloner.cloner.forward, dynamic=True)  # type: ignore[method-assign]
            print("[v0.6 sim] Enabled torch.compile(dynamic=True) on cloner/vocoder/disc (CPU Inductor)", flush=True)
        except Exception as exc:
            print(f"[v0.6 sim] torch.compile skipped ({exc}); continuing in eager mode.", flush=True)

    bs = 2 if cfg.smoke_test else cfg.batch_size
    crop_f = 32 if cfg.smoke_test else cfg.crop_frames
    budget_s = max(0.0, cfg.hours) * 3600.0
    max_steps = 4 if cfg.smoke_test else 10_000_000
    eval_every = 4 if cfg.smoke_test else cfg.eval_every
    eval_v04_clips = 2 if cfg.smoke_test else 8
    eval_globe_spks = 2 if cfg.smoke_test else 30

    best_metrics: dict[str, Any] = {}
    best_score = -1e9

    cloner.train()
    pred.train()
    voc.train()
    disc.train()

    t_train = time.perf_counter()
    t_log = t_train
    step = 0
    odd_count = 0

    log_steps = 0
    log_g_sum = 0.0
    log_ws_cos_sum = 0.0
    log_ws_cnt = 0
    log_nce_sum = 0.0
    log_nce_cnt = 0
    log_alk_cos_sum = 0.0
    log_alk_cnt = 0
    log_disp_sum = 0.0
    log_disp_cnt = 0
    log_mos_sum = 0.0
    log_mos_cnt = 0

    print(
        f"[v0.6 sim] Starting 50/50 Cross-Text Similarity Training | budget={cfg.hours:.2f}h | "
        f"v04_train={len(v04_ds.train_idx)} | globe_train={len(globe_ds.train_idx)} "
        f"globe_unseen={len(globe_ds.unseen_idx)} (accents={globe_ds.meta.get('num_unique_accents', '?')}) | "
        f"ws_pt={'YES' if ws_pt is not None else 'NO'} | utmos={'YES' if utmos is not None else 'NO'} | "
        f"RSS={get_rss_mb():.1f}MB",
        flush=True,
    )

    try:
        while step < max_steps and not stop_requested:
            if not cfg.smoke_test and (time.perf_counter() - t_train) >= budget_s:
                break
            step += 1
            prog = (
                (step / max_steps)
                if cfg.smoke_test
                else min(1.0, (time.perf_counter() - t_train) / max(budget_s, 1.0))
            )
            cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_g.param_groups[0]["lr"] = 8.0e-6 + (6.0e-5 - 8.0e-6) * cos_f
            opt_g.param_groups[1]["lr"] = 5.0e-6 + (4.0e-5 - 5.0e-6) * cos_f
            opt_g.param_groups[2]["lr"] = cloner_min_lr + (cfg.cloner_lr - cloner_min_lr) * cos_f
            opt_d.param_groups[0]["lr"] = 2.0e-5 + (1.2e-4 - 2.0e-5) * cos_f

            if step % 2 == 0:
                # =============================================================
                # EVEN STEP (50%): LibriTTS-R Paired Anchor on v04_data
                # =============================================================
                cids = rng.choice(
                    v04_ds.train_idx,
                    size=min(bs, len(v04_ds.train_idx)),
                    replace=len(v04_ds.train_idx) < bs,
                    p=v04_ds.balanced_probs,
                )
                bs_cur = len(cids)
                fb = prepare_full_batch(
                    v04_ds, cids, pad_id, lf0_mean, lf0_std, mcep_mean, mcep_std, rng, noise_std=0.02
                )
                batch_spk_ids = [int(c["speaker_id"]) for c in fb["clips"]]
                lf0_spk_tgt = torch.tensor([spk_lf0_means[sid] for sid in batch_spk_ids], dtype=torch.float32)

                ref_16k, _ = _sample_same_speaker_ref_audio_16k(
                    v04_ds,
                    cids,
                    train_spk_to_clips,
                    rng,
                    min_sec=cfg.min_crop_sec,
                    max_sec=cfg.max_crop_sec,
                    augment=True,
                )
                with torch.no_grad():
                    feats, raw_prosody = cloner.frontend(ref_16k)
                cloner_out = cloner.cloner(feats)

                enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = pred.unpack_conditioning(
                    cloner_out.film_pack, prosody_stats=cloner_out.prosody_stats
                )
                st_mask = (
                    torch.rand((bs_cur, 1, 1), device=cloner_out.style_tokens.device) > cfg.style_dropout
                ).float()
                style_used = cloner_out.style_tokens * st_mask

                enc, log_dur_p = pred.encode_phonemes(
                    fb["ids"], enc_spk, p_mask=fb["p_mask"], dur_bias=dur_bias
                )
                with torch.no_grad():
                    log_p = mas.log_prob_matrix(
                        enc, fb["ac_feats"], p_lens=fb["p_lens"], f_lens=fb["f_lens"], prior_weight=1.0
                    )
                    durs_list = mas.viterbi_mas(log_p, fb["p_lens"], fb["f_lens"])

                pm = fb["p_mask"]
                d_gt = torch.ones_like(log_dur_p)
                for bi, d_arr in enumerate(durs_list):
                    d_gt[bi, : len(d_arr)] = torch.from_numpy(d_arr.astype(np.float32))
                l_dur = (((log_dur_p - torch.log(d_gt.clamp(min=1.0))) ** 2) * pm).sum() / pm.sum().clamp(min=1.0)

                cb = build_crop_tensors(v04_ds, fb["clips"], durs_list, crop_f=crop_f, lf0_mean=lf0_mean, rng=rng)
                b_idx = torch.arange(bs_cur).unsqueeze(1)
                exp_enc = enc[b_idx, cb["p2f"], :]
                lf0_p, v_log_p, mcep_p, bap_p, lat_p, _h_dec = _call_decode_frames(
                    pred,
                    exp_enc,
                    cb["pos"],
                    dec_spk,
                    dec_film,
                    lf0_bias=lf0_bias,
                    f_mask=cb["f_mask"],
                    style_tokens=style_used,
                )

                fm = cb["f_mask"]
                fm3 = fm.unsqueeze(-1)
                fm_sum = fm.sum().clamp(min=1.0)
                vm = (cb["v"] > 0.5).float() * fm

                lat_mask = (torch.rand((bs_cur, 1, 1), device=lat_p.device) > 0.5).float()
                lat_used = lat_p * lat_mask
                l_lat_l2 = lat_p.pow(2).mean()

                l_mcep = (torch.abs(mcep_p - cb["mcep"]) * fm3).sum() / (fm_sum * N_MCEP)
                l_c0 = (torch.abs(mcep_p[:, :, 0] - cb["mcep"][:, :, 0]) * fm).sum() / fm_sum
                l_f0 = (torch.abs(lf0_p - cb["lf0"]) * vm).sum() / vm.sum().clamp(min=1.0)
                l_bap = (torch.abs(bap_p - cb["bap"]) * fm3).sum() / (fm_sum * N_BAP)
                l_voi = (F.binary_cross_entropy_with_logits(v_log_p, cb["v"], reduction="none") * fm).sum() / fm_sum
                l_f0_spk = F.l1_loss(pred.lf0_mean + lf0_bias.squeeze(-1), lf0_spk_tgt)
                l_prosody = F.mse_loss(cloner_out.prosody_stats, raw_prosody.detach())

                wav_pred = voc(
                    torch.clamp(lf0_p, 3.85, 6.2).detach(),
                    torch.sigmoid(v_log_p).detach(),
                    mcep_p,
                    bap_p,
                    lat_used,
                    voc_film,
                )
                wav_gt = cb["wav"]
                sc, mag, mel80, band, lm512_p, lm512_t, lm1024_p, lm1024_t = criterion(wav_pred, wav_gt)

                # 50% GT-feature Vocoder anchor
                wav_gt_voc = voc(cb["lf0"], cb["v"], cb["mcep"], cb["bap"], None, voc_film)
                sc_gt, mag_gt, mel80_gt, _, _, _, _, _ = criterion(wav_gt_voc, wav_gt)
                l_gt_anchor = 0.5 * mel80_gt + 0.5 * (sc_gt + mag_gt)

                if step % 4 == 0:
                    opt_d.zero_grad(set_to_none=True)
                    dr_o, _ = disc(wav_gt, lm512_t.detach(), lm1024_t.detach())
                    df_o, _ = disc(wav_pred.detach(), lm512_p.detach(), lm1024_p.detach())
                    d_loss = (
                        0.5
                        * sum(torch.mean((r - 1.0) ** 2) + torch.mean(f**2) for r, f in zip(dr_o, df_o))
                        / len(dr_o)
                    )
                    d_loss.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
                    opt_d.step()

                opt_g.zero_grad(set_to_none=True)
                with torch.no_grad():
                    _, r_feats = disc(wav_gt, lm512_t.detach(), lm1024_t.detach())
                f_outs, f_feats = disc(wav_pred, lm512_p, lm1024_p)
                adv = sum(torch.mean((fo - 1.0) ** 2) for fo in f_outs) / len(f_outs)
                fm_l = sum(F.l1_loss(ff, rf.detach()) for ff, rf in zip(f_feats, r_feats)) / len(f_feats)
                gan_w = min(1.0, step / 100.0)

                g_loss = (
                    sc
                    + mag
                    + 2.0 * mel80
                    + 0.5 * band
                    + 0.5 * F.l1_loss(wav_pred, wav_gt)
                    + l_gt_anchor
                    + 1.5 * l_mcep
                    + 1.0 * l_c0
                    + 1.5 * l_f0
                    + 1.0 * l_f0_spk
                    + 0.3 * l_bap
                    + 0.2 * l_voi
                    + 0.3 * l_dur
                    + 0.2 * l_prosody
                    + 1e-3 * l_lat_l2
                    + gan_w * (0.15 * adv + 0.5 * fm_l)
                )

                if alkove_v04 is not None:
                    alk_np = np.stack([alkove_v04[int(ci)] for ci in cids], axis=0)
                    alk_t = torch.from_numpy(alk_np)
                    alk_cos = (cloner_out.spk_id * alk_t).sum(dim=-1).mean()
                    g_loss = g_loss + 0.4 * (1.0 - alk_cos)

                if cfg.disp_weight > 0.0:
                    l_disp = dec_spk_dispersion_loss(dec_spk, batch_spk_ids)
                    g_loss = g_loss + cfg.disp_weight * l_disp
                    log_disp_sum += float(l_disp.item())
                    log_disp_cnt += 1

                # UTMOS guard on even (v04) steps every 4 steps so LibriTTS-R stays >= 4.0 UTMOS
                if utmos is not None and (step % 4 == 0):
                    bi = int(rng.integers(0, bs_cur))
                    mos = forward_utmos_diff(utmos, wav_pred[bi : bi + 1], 16000)
                    g_loss = g_loss + cfg.utmos_weight * F.relu(cfg.utmos_floor - mos)
                    log_mos_sum += float(mos.item())
                    log_mos_cnt += 1

                g_loss.backward()
                torch.nn.utils.clip_grad_norm_(voc_params + pred_params + cloner_params, 2.0)
                opt_g.step()
            else:
                # =============================================================
                # ODD STEP (50%): GLOBE val+test Cross-Text Cloning Loop
                # =============================================================
                odd_count += 1
                gb = globe_ds.sample_batch(
                    bs, rng, min_sec=cfg.min_crop_sec, max_sec=cfg.max_crop_sec, augment=True
                )
                bs_cur = len(gb["spk_ids"])

                # Pick B DIFFERENT phoneme sequences from v04_data
                text_cids = rng.choice(
                    v04_ds.train_idx,
                    size=bs_cur,
                    replace=len(v04_ds.train_idx) < bs_cur,
                )
                fb = prepare_full_batch(
                    v04_ds, text_cids, pad_id, lf0_mean, lf0_std, mcep_mean, mcep_std, rng, noise_std=0.0
                )

                with torch.no_grad():
                    feats, raw_prosody = cloner.frontend(gb["ref_16k"])
                cloner_out = cloner.cloner(feats)

                enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = pred.unpack_conditioning(
                    cloner_out.film_pack, prosody_stats=cloner_out.prosody_stats
                )
                st_mask = (
                    torch.rand((bs_cur, 1, 1), device=cloner_out.style_tokens.device) > cfg.style_dropout
                ).float()
                style_used = cloner_out.style_tokens * st_mask

                enc, log_dur_p = pred.encode_phonemes(
                    fb["ids"], enc_spk, p_mask=fb["p_mask"], dur_bias=dur_bias
                )
                exp_enc, pos_feats, f_mask = _build_predicted_crop_expansion(
                    enc, log_dur_p, fb["p_lens"], crop_f=crop_f, rng=rng
                )
                lf0_p, v_log_p, mcep_p, bap_p, lat_p, _h_dec = _call_decode_frames(
                    pred,
                    exp_enc,
                    pos_feats,
                    dec_spk,
                    dec_film,
                    lf0_bias=lf0_bias,
                    f_mask=f_mask,
                    style_tokens=style_used,
                )

                wav_pred = voc(
                    torch.clamp(lf0_p, 3.85, 6.2).detach(),
                    torch.sigmoid(v_log_p).detach(),
                    mcep_p,
                    bap_p,
                    lat_p,
                    voc_film,
                )

                opt_g.zero_grad(set_to_none=True)

                # 1) Alkove Cloner distillation (cosine + 0.5 * masked speaker InfoNCE)
                alk_cos = (cloner_out.spk_id * gb["alk_embs"]).sum(dim=-1).mean()
                l_alk_cos = 1.0 - alk_cos
                l_alk_nce = masked_speaker_infonce_loss(
                    cloner_out.spk_id, gb["alk_embs"], gb["spk_ids"], temperature=cfg.infonce_temp
                )
                l_alk = l_alk_cos + 0.5 * l_alk_nce
                log_alk_cos_sum += float(alk_cos.item())
                log_alk_cnt += 1

                # 2) Pitch anchor: L1(mean_voiced_lf0_pred, ref_lf0_means)
                voi_w = torch.sigmoid(v_log_p).detach() * f_mask
                mean_voiced_lf0_pred = (lf0_p * voi_w).sum(dim=1) / voi_w.sum(dim=1).clamp(min=1.0)
                l_pitch = F.l1_loss(mean_voiced_lf0_pred, gb["lf0_means"])

                l_prosody = F.mse_loss(cloner_out.prosody_stats, raw_prosody.detach())
                l_lat_l2 = lat_p.pow(2).mean()

                g_loss = (
                    cfg.alk_weight * l_alk
                    + cfg.f0_weight * l_pitch
                    + 0.2 * l_prosody
                    + 1e-3 * l_lat_l2
                )

                if cfg.disp_weight > 0.0:
                    l_disp = dec_spk_dispersion_loss(dec_spk, gb["spk_ids"])
                    g_loss = g_loss + cfg.disp_weight * l_disp
                    log_disp_sum += float(l_disp.item())
                    log_disp_cnt += 1

                # 3) WeSpeaker cosine + 0.5 * masked speaker InfoNCE (w = 3.0)
                if ws_pt is not None:
                    emb_pred = ws_pt(wav_pred)
                    ws_cos = F.cosine_similarity(emb_pred, gb["ws_embs"], dim=-1).mean()
                    l_ws_cos = 1.0 - ws_cos
                    l_ws_nce = masked_speaker_infonce_loss(
                        emb_pred, gb["ws_embs"], gb["spk_ids"], temperature=cfg.infonce_temp
                    )
                    g_loss = g_loss + cfg.ws_weight * (l_ws_cos + 0.5 * l_ws_nce)
                    log_ws_cos_sum += float(ws_cos.item())
                    log_ws_cnt += 1
                    log_nce_sum += float(l_ws_nce.item())
                    log_nce_cnt += 1
                else:
                    log_nce_sum += float(l_alk_nce.item())
                    log_nce_cnt += 1

                # 4) UTMOS guard every 2 odd steps (w = 0.8)
                if utmos is not None and (odd_count % 2 == 0):
                    bi = int(rng.integers(0, bs_cur))
                    mos = forward_utmos_diff(utmos, wav_pred[bi : bi + 1], 16000)
                    g_loss = g_loss + cfg.utmos_weight * F.relu(cfg.utmos_floor - mos)
                    log_mos_sum += float(mos.item())
                    log_mos_cnt += 1

                g_loss.backward()
                torch.nn.utils.clip_grad_norm_(voc_params + pred_params + cloner_params, 2.0)
                opt_g.step()

            log_steps += 1
            log_g_sum += float(g_loss.item())

            if step % 100 == 0 or (cfg.smoke_test and step == max_steps):
                now = time.perf_counter()
                elapsed_m = (now - t_train) / 60.0
                sps = log_steps / max(now - t_log, 1e-6)
                avg_g = log_g_sum / max(log_steps, 1)
                avg_ws = log_ws_cos_sum / log_ws_cnt if log_ws_cnt > 0 else 0.0
                avg_nce = log_nce_sum / log_nce_cnt if log_nce_cnt > 0 else 0.0
                avg_alk = log_alk_cos_sum / log_alk_cnt if log_alk_cnt > 0 else 0.0
                avg_disp = log_disp_sum / log_disp_cnt if log_disp_cnt > 0 else 0.0
                avg_mos = log_mos_sum / log_mos_cnt if log_mos_cnt > 0 else 0.0
                print(
                    f"[v0.6 sim step {step:05d} | {elapsed_m:5.1f}m] {sps:.2f} step/s | "
                    f"g={avg_g:.3f} globe_ws_cos={avg_ws:.3f} globe_infonce={avg_nce:.3f} "
                    f"alk_cos={avg_alk:.3f} disp={avg_disp:.4f} utmos={avg_mos:.2f} RSS={get_rss_mb():.1f}MB",
                    flush=True,
                )
                t_log = now
                log_steps = 0
                log_g_sum = 0.0
                log_ws_cos_sum = 0.0
                log_ws_cnt = 0
                log_nce_sum = 0.0
                log_nce_cnt = 0
                log_alk_cos_sum = 0.0
                log_alk_cnt = 0
                log_disp_sum = 0.0
                log_disp_cnt = 0
                log_mos_sum = 0.0
                log_mos_cnt = 0

            if step % 200 == 0:
                trim_memory()

            if step % eval_every == 0 or step == max_steps or stop_requested:
                ev_v04 = _evaluate_v04_unseen(
                    cloner, pred, voc, v04_ds, alkove_v04, all_spk_to_clips, ws_pt, utmos, max_clips=eval_v04_clips
                )
                ev_globe = _evaluate_globe_unseen(
                    cloner, pred, voc, globe_ds, v04_ds, ws_pt, utmos, max_speakers=eval_globe_spks
                )
                ev = {
                    "v04_unseen_utmos": ev_v04["utmos"],
                    "v04_unseen_ws_cos": ev_v04["ws_cos"],
                    "v04_unseen_alk_cos": ev_v04["alk_cos"],
                    "v04_unseen_mcd": ev_v04["mcd"],
                    "globe_unseen_utmos": ev_globe["utmos"],
                    "globe_unseen_ws_cos": ev_globe["ws_cos"],
                    "globe_unseen_alk_cos": ev_globe["alk_cos"],
                    "globe_unseen_n": ev_globe["n_spks"],
                    "rss_mb": round(get_rss_mb(), 1),
                }
                score = (
                    0.35 * ev["v04_unseen_utmos"]
                    + 0.35 * ev["globe_unseen_utmos"]
                    + 0.60 * ev["v04_unseen_ws_cos"]
                    + 0.80 * ev["globe_unseen_ws_cos"]
                )
                elapsed = time.perf_counter() - t_global
                _save_v06_ckpt(latest_ckpt, cloner, pred, voc, mas, disc, ev, "sim", step, elapsed)
                if score > best_score or not best_ckpt.is_file():
                    best_score = score
                    best_metrics = ev
                    _save_v06_ckpt(best_ckpt, cloner, pred, voc, mas, disc, ev, "sim", step, elapsed)

                print(
                    f"[v0.6 sim EVAL step {step:05d}] "
                    f"v04_unseen(ws={ev['v04_unseen_ws_cos']:.3f} alk={ev['v04_unseen_alk_cos']:.3f} "
                    f"utmos={ev['v04_unseen_utmos']:.3f} mcd={ev['v04_unseen_mcd']:.2f}) | "
                    f"globe_unseen[{ev['globe_unseen_n']}](ws={ev['globe_unseen_ws_cos']:.3f} "
                    f"alk={ev['globe_unseen_alk_cos']:.3f} utmos={ev['globe_unseen_utmos']:.3f}) | "
                    f"score={score:.3f} RSS={ev['rss_mb']:.1f}MB",
                    flush=True,
                )

                cloner.train()
                pred.train()
                voc.train()
                disc.train()
    finally:
        v04_ds.close()
        globe_ds.close()

    trim_memory()
    if best_ckpt.is_file() and not cfg.smoke_test and not cfg.no_upload:
        _run_export_subprocess(
            ckpt_path=best_ckpt,
            data_dir=cfg.v04_dir,
            export_dir=cfg.export_dir,
            repo_id=cfg.repo_id,
            space_dir=cfg.space_dir,
            space_repo_id=cfg.space_repo_id,
            upload=True,
        )

    return {
        "best_ckpt": str(best_ckpt),
        "latest_ckpt": str(latest_ckpt),
        "best_metrics": best_metrics,
        "steps": step,
        "elapsed_s": round(time.perf_counter() - t_global, 2),
    }


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Chotu TTS v0.6 50/50 Cross-Text Similarity Trainer.")
    ap.add_argument("--v04-dir", type=Path, default=Path("data/v04_data"))
    ap.add_argument("--globe-dir", type=Path, default=Path("data/globe_refs"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/v06_sim"))
    ap.add_argument("--export-dir", type=Path, default=Path("exports/chotu_v06_sim"))
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--v05-ckpt", type=Path, default=None)
    ap.add_argument("--repo-id", type=str, default="KingNish/Chotu-TTS-v0.6")
    ap.add_argument("--space-dir", type=str, default="")
    ap.add_argument("--space-repo-id", type=str, default="KingNish/Chotu-TTS")
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--crop-frames", type=int, default=64)
    ap.add_argument("--min-crop-sec", type=float, default=3.0)
    ap.add_argument("--max-crop-sec", type=float, default=6.0)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--ws-weight", "--wav-spk-weight", dest="ws_weight", type=float, default=3.5)
    ap.add_argument("--alk-weight", type=float, default=0.6)
    ap.add_argument("--f0-weight", "--pitch-weight", dest="f0_weight", type=float, default=2.0)
    ap.add_argument("--disp-weight", type=float, default=0.5)
    ap.add_argument("--utmos-weight", type=float, default=0.8)
    ap.add_argument("--utmos-floor", type=float, default=4.3)
    ap.add_argument("--cloner-lr", type=float, default=3.0e-5)
    ap.add_argument("--infonce-temp", type=float, default=0.07)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True) on CPU")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args(argv)

    train_v06_sim(
        V06SimTrainConfig(
            v04_dir=args.v04_dir,
            globe_dir=args.globe_dir,
            ckpt_dir=args.ckpt_dir,
            export_dir=args.export_dir,
            resume_ckpt=args.resume,
            v05_ckpt=args.v05_ckpt,
            repo_id=args.repo_id,
            space_dir=args.space_dir,
            space_repo_id=args.space_repo_id,
            hours=args.hours,
            batch_size=args.batch_size,
            crop_frames=args.crop_frames,
            min_crop_sec=args.min_crop_sec,
            max_crop_sec=args.max_crop_sec,
            eval_every=args.eval_every,
            ws_weight=args.ws_weight,
            alk_weight=args.alk_weight,
            f0_weight=args.f0_weight,
            disp_weight=args.disp_weight,
            utmos_weight=args.utmos_weight,
            utmos_floor=args.utmos_floor,
            cloner_lr=args.cloner_lr,
            infonce_temp=args.infonce_temp,
            threads=args.threads,
            seed=args.seed,
            use_compile=args.compile,
            no_upload=args.no_upload,
            smoke_test=args.smoke_test,
        )
    )


if __name__ == "__main__":
    main()


__all__ = [
    "V06SimTrainConfig",
    "GlobeRefsDataset",
    "dec_spk_dispersion_loss",
    "train_v06_sim",
    "main",
]
