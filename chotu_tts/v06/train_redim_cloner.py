"""8-Hour 2,167-Speaker `ReDimCAMCloner` Trainer (`v04_data` + `globe_refs`).

Trains ONLY `EndToEndReDimCAMCloner` against:
  1. FROZEN `v06_best.pt` (`ChotuV06Model` in `eval()`, `requires_grad=False`,
     locking 4.309 UTMOS forever!).
  2. FROZEN `v05r_best.pt` `SharedSpeakerFiLM` (5x weighted Teacher FiLM distillation
     on active `dec_spk + enc_spk` and 1x on `dec_film + voc_film + f0/dur`).
  3. Dual-Teacher Masked InfoNCE + Cosine against WeSpeaker (`ws_proj`) and Alkove (`spk_id`).
  4. Direct Frozen-TTS `wav_spk` loss every 4 steps (4 batch speakers paired with
     DIFFERENT `v04_data` phoneme sequences -> frozen `v06_best.pt` -> `WeSpeakerResNet34PT`).
  5. 16-d prosody MSE against `raw_prosody`.

CPU/RAM polite: `OMP_NUM_THREADS=2`, RSS < 1.3 GB, `trim_memory()` every 500 steps,
ZERO `onnxruntime` inside the training process, ZERO mid-training `fork()` exports.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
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
import math
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chotu_tts.core.wespeaker import WESPEAKER_FILE, WeSpeakerResNet34PT
from chotu_tts.models.v06 import ChotuV06Config, ChotuV06Model
from chotu_tts.train.data import FS, V04Dataset, prepare_full_batch
from chotu_tts.train.losses import (
    get_rss_mb,
    load_utmos_bf16,
    score_utmos_full_24k,
    trim_memory,
)
from chotu_tts.v06.redim_cloner import EndToEndReDimCAMCloner
from chotu_tts.v06.train_v06_12h import (
    CLONER_SR,
    _augment_ref_audio_16k,
    _build_speaker_clip_index,
    _call_decode_frames,
    _infer_single_v06,
    _load_alkove_embs,
    _load_frozen_v05_teacher,
    _resample_24k_to_16k_torch,
    _run_export_subprocess,
    _save_v06_ckpt,
    masked_speaker_infonce_loss,
)
from chotu_tts.v06.train_v06_sim import (
    GlobeRefsDataset,
    _build_predicted_crop_expansion,
)
from chotu_tts.v06.voicepack import split_film_pack

GLOBE_SPK_ID_OFFSET: int = 100_000


@dataclass
class ReDimClonerTrainConfig:
    """Configuration for the 8-hour 2,167-speaker `ReDimCAMCloner` trainer."""

    v04_dir: Path = Path("data/v04_data")
    globe_dir: Path = Path("data/globe_refs")
    v06_ckpt: Path = Path("checkpoints/v06/v06_best.pt")
    v05_ckpt: Path = Path("checkpoints/v05r/v05r_best.pt")
    ckpt_dir: Path = Path("checkpoints/v06_redim")
    export_dir: Path = Path("exports/chotu_v06_redim")
    resume_ckpt: Path | None = None
    repo_id: str = "KingNish/Chotu-TTS-v0.6"
    space_dir: str = ""
    space_repo_id: str = "KingNish/Chotu-TTS"
    hours: float = 8.0
    batch_size: int = 8
    crop_frames: int = 64
    min_crop_sec: float = 3.0
    max_crop_sec: float = 9.0
    eval_every: int = 2000
    wav_spk_every: int = 4
    lr: float = 3.0e-4
    min_lr: float = 1.0e-5
    warmup_steps: int = 200
    infonce_temp: float = 0.07
    threads: int = 2
    seed: int = 42
    no_upload: bool = False
    smoke_test: bool = False


def _l2_normalize_np(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True) + 1e-12
    return (arr / norms).astype(np.float32)


def _forward_redim_train(
    cloner: EndToEndReDimCAMCloner,
    ref_16k: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Run training forward returning dict of `film_pack, style_tokens, prosody_stats, spk_id, ws_proj, raw_prosody`."""
    with torch.no_grad():
        feats, raw_prosody = cloner.frontend(ref_16k)
    res = cloner.cloner.forward_with_ws(feats)
    if isinstance(res, dict):
        res.setdefault("raw_prosody", raw_prosody)
        return res
    cloner_out, ws_proj = res
    film_pack, style_tokens, prosody_stats, spk_id = cloner_out
    return {
        "film_pack": film_pack,
        "style_tokens": style_tokens,
        "prosody_stats": prosody_stats,
        "spk_id": spk_id,
        "ws_proj": ws_proj,
        "raw_prosody": raw_prosody,
    }


def _sample_balanced_speaker_batch(
    v04_ds: V04Dataset,
    v04_clip_ws_norm: np.ndarray,
    v04_alkove: np.ndarray | None,
    v04_train_spks: np.ndarray,
    v04_spk_to_clips: dict[int, list[int]],
    globe_ds: GlobeRefsDataset,
    batch_size: int,
    min_crop_sec: float,
    max_crop_sec: float,
    rng: np.random.Generator,
    augment: bool = True,
) -> dict[str, Any]:
    """Sample balanced batch (half LibriTTS-R + half GLOBE) with shared 16 kHz crop length."""
    n_v04 = max(1, batch_size // 2)
    n_globe = max(1, batch_size - n_v04)

    min_s = max(0.5, float(min_crop_sec))
    max_s = max(min_s, float(max_crop_sec))
    min_16k = int(round(min_s * CLONER_SR))
    max_16k = int(round(max_s * CLONER_SR))
    crop_16k = int(rng.integers(min_16k, max_16k + 1)) if max_16k > min_16k else min_16k
    crop_24k = max(1, int(round(crop_16k * FS / float(CLONER_SR))))

    # 1) LibriTTS-R speakers (v04_data)
    v04_sids = rng.choice(v04_train_spks, size=n_v04, replace=len(v04_train_spks) < n_v04)
    wavs_24k = torch.zeros((n_v04, crop_24k), dtype=torch.float32)
    v04_ws_list: list[np.ndarray] = []
    v04_alk_list: list[np.ndarray] = []
    v04_has_alk: list[bool] = []
    v04_spk_ids: list[int] = []

    for bi, sid in enumerate(v04_sids):
        sid_i = int(sid)
        clips = v04_spk_to_clips[sid_i]
        ci = int(clips[int(rng.integers(0, len(clips)))])
        pcm_len = int(v04_ds.pcm_lens[ci])
        start_s = int(rng.integers(0, pcm_len - crop_24k + 1)) if pcm_len > crop_24k else 0
        pcm = v04_ds.read_pcm_slice(int(v04_ds.a_offs[ci]), int(v04_ds.a_lens[ci]), start_s, crop_24k)
        wavs_24k[bi] = torch.from_numpy(pcm)

        v04_ws_list.append(v04_clip_ws_norm[ci])
        if v04_alkove is not None:
            v04_alk_list.append(v04_alkove[ci])
            v04_has_alk.append(True)
        else:
            v04_alk_list.append(np.zeros((192,), dtype=np.float32))
            v04_has_alk.append(False)
        v04_spk_ids.append(sid_i)

    v04_wavs_16k = _resample_24k_to_16k_torch(wavs_24k)
    if v04_wavs_16k.shape[-1] > crop_16k:
        v04_wavs_16k = v04_wavs_16k[:, :crop_16k]
    elif v04_wavs_16k.shape[-1] < crop_16k:
        v04_wavs_16k = F.pad(v04_wavs_16k, (0, crop_16k - v04_wavs_16k.shape[-1]))

    # 2) GLOBE speakers (globe_refs)
    pool = globe_ds.train_idx
    globe_sids = rng.choice(pool, size=n_globe, replace=len(pool) < n_globe)
    globe_wavs_16k = torch.zeros((n_globe, crop_16k), dtype=torch.float32)
    globe_spk_ids: list[int] = []

    for bi, si in enumerate(globe_sids):
        si_i = int(si)
        pcm = globe_ds.read_pcm_16k(si_i)
        if len(pcm) >= crop_16k:
            st = int(rng.integers(0, len(pcm) - crop_16k + 1))
            seg = pcm[st : st + crop_16k]
        else:
            seg = np.pad(pcm, (0, crop_16k - len(pcm)), mode="constant")
        globe_wavs_16k[bi] = torch.from_numpy(seg)
        globe_spk_ids.append(GLOBE_SPK_ID_OFFSET + si_i)

    ref_16k = torch.cat([v04_wavs_16k, globe_wavs_16k], dim=0)
    if augment:
        ref_16k = _augment_ref_audio_16k(ref_16k, rng)

    ref_ws = torch.from_numpy(
        np.concatenate([np.stack(v04_ws_list, axis=0), globe_ds.ws_embs[globe_sids]], axis=0).astype(np.float32)
    )
    ref_alk = torch.from_numpy(
        np.concatenate([np.stack(v04_alk_list, axis=0), globe_ds.alkove_embs[globe_sids]], axis=0).astype(np.float32)
    )
    has_alk = torch.tensor(v04_has_alk + [True] * n_globe, dtype=torch.bool)
    spk_ids = v04_spk_ids + globe_spk_ids

    return {
        "ref_16k": ref_16k,
        "ref_ws": ref_ws,
        "ref_alk": ref_alk,
        "has_alk": has_alk,
        "spk_ids": spk_ids,
        "n_v04": n_v04,
        "n_globe": n_globe,
    }


def _weighted_film_distill_loss(
    pred_film_pack: torch.Tensor,
    teacher_film_mod: nn.Module,
    ref_ws: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """5x weighted FiLM distillation on active (dec_spk+enc_spk), 1x on remaining FiLM tensors."""
    with torch.no_grad():
        t_enc, t_dec, t_dec_film, t_voc_film, t_f0, t_dur = teacher_film_mod(ref_ws)

    p_enc, p_dec, p_dec_film, p_voc_film, p_f0, p_dur = split_film_pack(pred_film_pack)
    bsz = pred_film_pack.shape[0]

    p_active = torch.cat([p_enc, p_dec], dim=-1)
    t_active = torch.cat([t_enc, t_dec], dim=-1)
    active_cos = F.cosine_similarity(p_active, t_active, dim=-1).mean()
    l_active = F.l1_loss(p_active, t_active) + (1.0 - active_cos)

    p_rest = torch.cat(
        [
            p_dec_film.reshape(bsz, -1),
            p_voc_film.reshape(bsz, -1),
            p_f0.reshape(bsz, 1),
            p_dur.reshape(bsz, 1),
        ],
        dim=-1,
    )
    t_rest = torch.cat(
        [
            t_dec_film.reshape(bsz, -1),
            t_voc_film.reshape(bsz, -1),
            t_f0.reshape(bsz, 1),
            t_dur.reshape(bsz, 1),
        ],
        dim=-1,
    )
    rest_cos = F.cosine_similarity(p_rest, t_rest, dim=-1).mean()
    l_rest = F.l1_loss(p_rest, t_rest) + (1.0 - rest_cos)

    return 5.0 * l_active + 1.0 * l_rest, float(active_cos.item())


def _active_film_cosine(
    pred_film_pack: torch.Tensor,
    teacher_film_mod: nn.Module | None,
    ref_ws: torch.Tensor,
) -> float | None:
    if teacher_film_mod is None:
        return None
    t_enc, t_dec, _tdf, _tvf, _tf0, _tdur = teacher_film_mod(ref_ws)
    p_enc, p_dec, _pdf, _pvf, _pf0, _pdur = split_film_pack(pred_film_pack)
    p_active = torch.cat([p_enc, p_dec], dim=-1)
    t_active = torch.cat([t_enc, t_dec], dim=-1)
    return float(F.cosine_similarity(p_active, t_active, dim=-1).mean().item())


def _sample_cross_text_cids(
    v04_ds: V04Dataset,
    exclude_spk_ids: Sequence[int],
    n_needed: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample `n_needed` LibriTTS-R clips whose speakers differ from `exclude_spk_ids`."""
    excl = set(int(s) for s in exclude_spk_ids)
    pool = v04_ds.train_idx
    chosen: list[int] = []
    for _ in range(n_needed):
        pick = int(pool[int(rng.integers(0, len(pool)))])
        for _attempt in range(12):
            cand = int(pool[int(rng.integers(0, len(pool)))])
            if int(v04_ds.speaker_id[cand]) not in excl:
                pick = cand
                break
        chosen.append(pick)
    return np.asarray(chosen, dtype=np.int64)


@torch.no_grad()
def _evaluate_redim_cloner(
    cloner: EndToEndReDimCAMCloner,
    pred: nn.Module,
    voc: nn.Module,
    teacher_film_mod: nn.Module | None,
    v04_ds: V04Dataset,
    v04_alkove: np.ndarray | None,
    all_spk_to_clips: dict[int, list[int]],
    globe_ds: GlobeRefsDataset,
    ws_pt: WeSpeakerResNet34PT | None,
    utmos: nn.Module | None,
    max_v04_clips: int = 8,
    max_globe_spks: int = 30,
) -> dict[str, float]:
    """Evaluate `ReDimCAMCloner` + frozen `v06_best.pt` on `v04_unseen` and `globe_unseen[30]`."""
    cloner.eval()
    pred.eval()
    voc.eval()

    active_cos_l: list[float] = []
    v04_ws_l: list[float] = []
    v04_alk_l: list[float] = []
    v04_utmos_l: list[float] = []

    eval_v04 = v04_ds.unseen_eval_idx[:max_v04_clips] if max_v04_clips > 0 else v04_ds.unseen_eval_idx
    for ci in eval_v04:
        ci_i = int(ci)
        c = v04_ds.get_clip(ci_i)
        sid = int(c["speaker_id"])

        cands = all_spk_to_clips.get(sid, [ci_i])
        others = [x for x in cands if x != ci_i]
        ref_ci = others[0] if others else ci_i
        ref_len = min(int(v04_ds.pcm_lens[ref_ci]), 6 * FS)
        ref_24k = v04_ds.read_pcm_slice(int(v04_ds.a_offs[ref_ci]), int(v04_ds.a_lens[ref_ci]), 0, max(ref_len, FS))
        ref_16k = _resample_24k_to_16k_torch(torch.from_numpy(ref_24k).unsqueeze(0))

        film_pack, style_tokens, prosody_stats, spk_id = cloner(ref_16k)
        ref_ws_np = _l2_normalize_np(v04_ds.clip_embs[ref_ci : ref_ci + 1])
        ac = _active_film_cosine(film_pack, teacher_film_mod, torch.from_numpy(ref_ws_np))
        if ac is not None:
            active_cos_l.append(ac)
        if v04_alkove is not None:
            v04_alk_l.append(float(np.dot(spk_id[0].detach().cpu().numpy(), v04_alkove[ref_ci])))

        ids_t = torch.from_numpy(c["ids"]).long().unsqueeze(0)
        _durs, lf0, voi, mcep, bap, lat, voc_film = _infer_single_v06(
            pred, ids_t, film_pack, style_tokens, prosody_stats
        )
        wav_p = voc(lf0, voi, mcep, bap, lat, voc_film)
        n_s = int(wav_p.shape[-1])
        if ws_pt is not None and n_s >= 8000:
            emb_p = ws_pt(wav_p)[0].detach().cpu().numpy()
            v04_ws_l.append(float(np.dot(emb_p, c["spk_emb"])))
        if utmos is not None and n_s >= 8000:
            v04_utmos_l.append(float(score_utmos_full_24k(utmos, wav_p)))

    globe_ws_l: list[float] = []
    globe_alk_l: list[float] = []
    globe_utmos_l: list[float] = []

    eval_globe = globe_ds.unseen_idx[:max_globe_spks] if max_globe_spks > 0 else globe_ds.unseen_idx
    text_pool = v04_ds.unseen_eval_idx if len(v04_ds.unseen_eval_idx) > 0 else v04_ds.train_idx
    for idx_i, si in enumerate(eval_globe):
        si_i = int(si)
        pcm16 = globe_ds.read_pcm_16k(si_i)
        max_len = 6 * CLONER_SR
        if len(pcm16) > max_len:
            pcm16 = pcm16[:max_len]
        elif len(pcm16) < CLONER_SR:
            pcm16 = np.pad(pcm16, (0, CLONER_SR - len(pcm16)), mode="constant")
        ref_16k = torch.from_numpy(pcm16).unsqueeze(0)

        film_pack, style_tokens, prosody_stats, spk_id = cloner(ref_16k)
        ac = _active_film_cosine(
            film_pack, teacher_film_mod, torch.from_numpy(globe_ds.ws_embs[si_i : si_i + 1].copy())
        )
        if ac is not None:
            active_cos_l.append(ac)
        globe_alk_l.append(float(np.dot(spk_id[0].detach().cpu().numpy(), globe_ds.alkove_embs[si_i])))

        text_ci = int(text_pool[idx_i % len(text_pool)])
        c = v04_ds.get_clip(text_ci)
        ids_t = torch.from_numpy(c["ids"]).long().unsqueeze(0)
        _durs, lf0, voi, mcep, bap, lat, voc_film = _infer_single_v06(
            pred, ids_t, film_pack, style_tokens, prosody_stats
        )
        wav_p = voc(lf0, voi, mcep, bap, lat, voc_film)
        n_s = int(wav_p.shape[-1])
        if ws_pt is not None and n_s >= 8000:
            emb_p = ws_pt(wav_p)[0].detach().cpu().numpy()
            globe_ws_l.append(float(np.dot(emb_p, globe_ds.ws_embs[si_i])))
        if utmos is not None and n_s >= 8000:
            globe_utmos_l.append(float(score_utmos_full_24k(utmos, wav_p)))

    trim_memory()
    all_utmos = v04_utmos_l + globe_utmos_l
    mean_v04_ws = float(np.mean(v04_ws_l)) if v04_ws_l else 0.0
    mean_globe_ws = float(np.mean(globe_ws_l)) if globe_ws_l else 0.0
    mean_utmos = float(np.mean(all_utmos)) if all_utmos else 0.0
    return {
        "active_film_cos": round(float(np.mean(active_cos_l)) if active_cos_l else 0.0, 4),
        "v04_ws": round(mean_v04_ws, 4),
        "v04_alk": round(float(np.mean(v04_alk_l)) if v04_alk_l else 0.0, 4),
        "v04_utmos": round(float(np.mean(v04_utmos_l)) if v04_utmos_l else 0.0, 4),
        "globe_ws": round(mean_globe_ws, 4),
        "globe_alk": round(float(np.mean(globe_alk_l)) if globe_alk_l else 0.0, 4),
        "globe_utmos": round(float(np.mean(globe_utmos_l)) if globe_utmos_l else 0.0, 4),
        "globe_n": len(eval_globe),
        "utmos": round(mean_utmos, 4),
        "utmos_unseen": round(mean_utmos, 4),
        "spk_cos_unseen": round(0.5 * (mean_v04_ws + mean_globe_ws), 4),
        "rss_mb": round(get_rss_mb(), 1),
    }


def _load_frozen_v06_tts(
    v06_ckpt: Path,
    v04_ds: V04Dataset,
    smoke_test: bool,
) -> tuple[nn.Module, nn.Module, float, float, np.ndarray, np.ndarray]:
    """Load and 100% freeze `ChotuV06Model` from `v06_best.pt`."""
    gstats = v04_ds.meta["global_stats"]
    lf0_mean = float(gstats["log_f0_mean"])
    lf0_std = float(gstats["log_f0_std"])
    mcep_mean = np.asarray(gstats["mcep_mean"], dtype=np.float32)
    mcep_std = np.asarray(gstats["mcep_std"], dtype=np.float32)

    if v06_ckpt.is_file():
        ck = torch.load(v06_ckpt, map_location="cpu", weights_only=False)
        pred_cfg = dict(ck.get("predictor_config", {}))
        voc_cfg = dict(ck.get("vocoder_config", {}))
        cfg_fields = {k: v for k, v in pred_cfg.items() if hasattr(ChotuV06Config, k)}
        if "voc_mid_dim" not in cfg_fields and "mid_dim" in voc_cfg:
            cfg_fields["voc_mid_dim"] = voc_cfg["mid_dim"]
        if "noise_bank_len" not in cfg_fields and "noise_bank_len" in voc_cfg:
            cfg_fields["noise_bank_len"] = voc_cfg["noise_bank_len"]
        model = ChotuV06Model(ChotuV06Config(**cfg_fields))
        if "pred_state_dict" in ck:
            model.predictor.load_state_dict(ck["pred_state_dict"], strict=False)
        if "vocoder_state_dict" in ck:
            model.vocoder.load_state_dict(ck["vocoder_state_dict"], strict=False)
        if hasattr(model.predictor, "lf0_mean"):
            lf0_mean = float(model.predictor.lf0_mean.item())
        if hasattr(model.predictor, "lf0_std"):
            lf0_std = float(model.predictor.lf0_std.item())
        if hasattr(model.predictor, "mcep_mean"):
            mcep_mean = model.predictor.mcep_mean.detach().cpu().numpy().astype(np.float32)
        if hasattr(model.predictor, "mcep_std"):
            mcep_std = model.predictor.mcep_std.detach().cpu().numpy().astype(np.float32)
        del ck
        trim_memory()
    elif smoke_test:
        model = ChotuV06Model(ChotuV06Config())
        with torch.no_grad():
            if hasattr(model.predictor, "lf0_mean"):
                model.predictor.lf0_mean.fill_(lf0_mean)
            if hasattr(model.predictor, "lf0_std"):
                model.predictor.lf0_std.fill_(lf0_std)
            if hasattr(model.predictor, "mcep_mean"):
                model.predictor.mcep_mean.copy_(torch.from_numpy(mcep_mean))
            if hasattr(model.predictor, "mcep_std"):
                model.predictor.mcep_std.copy_(torch.from_numpy(mcep_std))
    else:
        raise FileNotFoundError(f"Frozen v06 TTS checkpoint not found: {v06_ckpt}")

    pred = model.predictor.eval()
    voc = model.vocoder.eval()
    for p in pred.parameters():
        p.requires_grad_(False)
    for p in voc.parameters():
        p.requires_grad_(False)
    return pred, voc, lf0_mean, lf0_std, mcep_mean, mcep_std


def train_redim_cloner(cfg: ReDimClonerTrainConfig) -> dict[str, Any]:
    """Run the 8-hour 2,167-speaker `ReDimCAMCloner` training loop."""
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
    best_ckpt = cfg.ckpt_dir / "v06_redim_best.pt"
    latest_ckpt = cfg.ckpt_dir / "v06_redim_latest.pt"

    v04_ds = V04Dataset(cfg.v04_dir)
    globe_ds = GlobeRefsDataset(cfg.globe_dir)
    v04_alkove = _load_alkove_embs(cfg.v04_dir)
    v04_clip_ws_norm = _l2_normalize_np(v04_ds.clip_embs)
    pad_id = int(v04_ds.meta.get("pad_id", 178))

    v04_spk_to_clips = _build_speaker_clip_index(v04_ds, v04_ds.train_idx)
    all_spk_to_clips = _build_speaker_clip_index(v04_ds, np.arange(len(v04_ds.speaker_id)))
    v04_train_spks = np.array(sorted(v04_spk_to_clips.keys()), dtype=np.int64)

    # 1) Frozen v06_best.pt TTS + Frozen v05r_best.pt Teacher FiLM
    pred, voc, lf0_mean, lf0_std, mcep_mean, mcep_std = _load_frozen_v06_tts(
        cfg.v06_ckpt, v04_ds, smoke_test=cfg.smoke_test
    )
    teacher_film_mod = _load_frozen_v05_teacher(cfg.v05_ckpt)
    if teacher_film_mod is None and not cfg.smoke_test:
        raise FileNotFoundError(f"Frozen v05 Teacher FiLM checkpoint not found: {cfg.v05_ckpt}")

    # 2) Trainable ReDimCAMCloner
    cloner = EndToEndReDimCAMCloner()
    if cfg.resume_ckpt is not None:
        if not cfg.resume_ckpt.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {cfg.resume_ckpt}")
        ck = torch.load(cfg.resume_ckpt, map_location="cpu", weights_only=False)
        if "cloner_state_dict" in ck:
            cloner.load_state_dict(ck["cloner_state_dict"], strict=False)
        print(f"[redim] Resumed ReDimCAMCloner weights from {cfg.resume_ckpt}", flush=True)
        del ck
        trim_memory()

    # 3) Pure-PyTorch WeSpeaker (ZERO onnxruntime!) & bf16 UTMOS
    ws_pt: WeSpeakerResNet34PT | None = None
    ws_onnx_path = cfg.v04_dir / WESPEAKER_FILE
    if not ws_onnx_path.is_file():
        ws_onnx_path = cfg.globe_dir / WESPEAKER_FILE
    if ws_onnx_path.is_file() and not cfg.smoke_test:
        ws_pt = WeSpeakerResNet34PT(onnx_path=ws_onnx_path, orig_sr=FS, freeze=True)
    utmos = None if cfg.smoke_test else load_utmos_bf16()

    trainable_params = [p for p in cloner.parameters() if p.requires_grad]
    n_cloner_params = int(sum(p.numel() for p in trainable_params))
    opt = torch.optim.AdamW(trainable_params, lr=cfg.lr, betas=(0.9, 0.98), weight_decay=1e-4)

    bs = 4 if cfg.smoke_test else cfg.batch_size
    crop_f = 32 if cfg.smoke_test else cfg.crop_frames
    min_crop_sec = 2.0 if cfg.smoke_test else cfg.min_crop_sec
    max_crop_sec = 2.0 if cfg.smoke_test else cfg.max_crop_sec
    budget_s = max(0.0, cfg.hours) * 3600.0
    max_steps = 4 if cfg.smoke_test else 10_000_000
    eval_every = 4 if cfg.smoke_test else cfg.eval_every
    eval_v04_clips = 2 if cfg.smoke_test else 8
    eval_globe_spks = 2 if cfg.smoke_test else 30

    n_total_spks = len(v04_train_spks) + len(globe_ds.train_idx)
    print(
        f"[redim] Starting ReDimCAMCloner Training ({n_cloner_params:,} params) | "
        f"budget={cfg.hours:.2f}h | B={bs} | crop={min_crop_sec:.1f}-{max_crop_sec:.1f}s | "
        f"speakers={n_total_spks} (v04={len(v04_train_spks)} + globe={len(globe_ds.train_idx)}) | "
        f"teacher_v05={'YES' if teacher_film_mod is not None else 'NO'} | "
        f"ws_pt={'YES' if ws_pt is not None else 'NO'} | utmos={'YES' if utmos is not None else 'NO'} | "
        f"RSS={get_rss_mb():.1f}MB",
        flush=True,
    )

    best_metrics: dict[str, Any] = {}
    best_score = -1e9

    cloner.train()
    pred.eval()
    voc.eval()

    t_train = time.perf_counter()
    t_log = t_train
    step = 0

    log_steps = 0
    log_loss_sum = 0.0
    log_film_cos_sum = 0.0
    log_film_cnt = 0
    log_ws_cos_sum = 0.0
    log_alk_cos_sum = 0.0
    log_alk_cnt = 0
    log_wav_cos_sum = 0.0
    log_wav_cnt = 0

    try:
        while step < max_steps and not stop_requested:
            if not cfg.smoke_test and (time.perf_counter() - t_train) >= budget_s:
                break
            step += 1

            # Linear warmup + cosine decay
            if step <= cfg.warmup_steps and not cfg.smoke_test:
                cur_lr = cfg.lr * (step / float(max(1, cfg.warmup_steps)))
            else:
                prog = (
                    (step / float(max_steps))
                    if cfg.smoke_test
                    else min(1.0, (time.perf_counter() - t_train) / max(budget_s, 1.0))
                )
                cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
                cur_lr = cfg.min_lr + (cfg.lr - cfg.min_lr) * cos_f
            opt.param_groups[0]["lr"] = cur_lr

            batch = _sample_balanced_speaker_batch(
                v04_ds=v04_ds,
                v04_clip_ws_norm=v04_clip_ws_norm,
                v04_alkove=v04_alkove,
                v04_train_spks=v04_train_spks,
                v04_spk_to_clips=v04_spk_to_clips,
                globe_ds=globe_ds,
                batch_size=bs,
                min_crop_sec=min_crop_sec,
                max_crop_sec=max_crop_sec,
                rng=rng,
                augment=True,
            )

            out = _forward_redim_train(cloner, batch["ref_16k"])
            film_pack: torch.Tensor = out["film_pack"]
            style_tokens: torch.Tensor = out["style_tokens"]
            prosody_stats: torch.Tensor = out["prosody_stats"]
            spk_id: torch.Tensor = out["spk_id"]
            ws_proj: torch.Tensor = out["ws_proj"]
            raw_prosody: torch.Tensor = out["raw_prosody"]

            # 1) 5x Weighted FiLM Distillation vs frozen v05 Teacher FiLM
            loss = film_pack.sum() * 0.0
            if teacher_film_mod is not None:
                l_film, active_cos = _weighted_film_distill_loss(film_pack, teacher_film_mod, batch["ref_ws"])
                loss = loss + l_film
                log_film_cos_sum += active_cos
                log_film_cnt += 1

            # 2) Dual-Teacher Masked InfoNCE + Cosine
            # 2a) WeSpeaker (w = 1.5)
            ws_cos = F.cosine_similarity(ws_proj, batch["ref_ws"], dim=-1).mean()
            l_ws_nce = masked_speaker_infonce_loss(
                ws_proj, batch["ref_ws"], batch["spk_ids"], temperature=cfg.infonce_temp
            )
            loss = loss + 1.5 * ((1.0 - ws_cos) + 0.5 * l_ws_nce)
            log_ws_cos_sum += float(ws_cos.item())

            # 2b) Alkove (w = 1.0)
            has_alk: torch.Tensor = batch["has_alk"]
            if bool(has_alk.any()):
                spk_sel = spk_id[has_alk]
                alk_sel = batch["ref_alk"][has_alk]
                alk_sids = [sid for sid, ok in zip(batch["spk_ids"], has_alk.tolist()) if ok]
                alk_cos = F.cosine_similarity(spk_sel, alk_sel, dim=-1).mean()
                l_alk_nce = masked_speaker_infonce_loss(
                    spk_sel, alk_sel, alk_sids, temperature=cfg.infonce_temp
                )
                loss = loss + 1.0 * ((1.0 - alk_cos) + 0.5 * l_alk_nce)
                log_alk_cos_sum += float(alk_cos.item())
                log_alk_cnt += 1

            # 3) Direct Frozen-TTS wav_spk Loss every 4 steps (w = 2.5)
            if ws_pt is not None and (step % cfg.wav_spk_every == 0):
                n_v04 = int(batch["n_v04"])
                n_globe = int(batch["n_globe"])
                n_sub_v04 = min(2, n_v04)
                n_sub_globe = min(2, n_globe)
                sub_idx = list(range(n_sub_v04)) + list(range(n_v04, n_v04 + n_sub_globe))

                sub_film = film_pack[sub_idx]
                sub_style = style_tokens[sub_idx]
                sub_prosody = prosody_stats[sub_idx]
                sub_ws = batch["ref_ws"][sub_idx]
                sub_sids = [batch["spk_ids"][i] for i in sub_idx]

                text_cids = _sample_cross_text_cids(v04_ds, sub_sids, len(sub_idx), rng)
                fb = prepare_full_batch(
                    v04_ds, text_cids, pad_id, lf0_mean, lf0_std, mcep_mean, mcep_std, rng, noise_std=0.0
                )

                enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = pred.unpack_conditioning(
                    sub_film, prosody_stats=sub_prosody
                )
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
                    style_tokens=sub_style,
                )
                wav_pred = voc(
                    torch.clamp(lf0_p, 3.85, 6.2).detach(),
                    torch.sigmoid(v_log_p).detach(),
                    mcep_p,
                    bap_p,
                    lat_p,
                    voc_film,
                )
                emb_wav = ws_pt(wav_pred)
                wav_spk_cos = F.cosine_similarity(emb_wav, sub_ws, dim=-1).mean()
                l_wav_nce = masked_speaker_infonce_loss(
                    emb_wav, sub_ws, sub_sids, temperature=cfg.infonce_temp
                )
                loss = loss + 2.5 * ((1.0 - wav_spk_cos) + 0.5 * l_wav_nce)
                log_wav_cos_sum += float(wav_spk_cos.item())
                log_wav_cnt += 1

            # 4) Prosody MSE (w = 0.2)
            l_prosody = F.mse_loss(prosody_stats, raw_prosody.detach())
            loss = loss + 0.2 * l_prosody

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
            opt.step()

            log_steps += 1
            log_loss_sum += float(loss.item())

            if step % 100 == 0 or (cfg.smoke_test and step == max_steps):
                now = time.perf_counter()
                elapsed_m = (now - t_train) / 60.0
                sps = log_steps / max(now - t_log, 1e-6)
                avg_loss = log_loss_sum / max(log_steps, 1)
                avg_film = log_film_cos_sum / log_film_cnt if log_film_cnt > 0 else 0.0
                avg_ws = log_ws_cos_sum / max(log_steps, 1)
                avg_alk = log_alk_cos_sum / log_alk_cnt if log_alk_cnt > 0 else 0.0
                avg_wav = log_wav_cos_sum / log_wav_cnt if log_wav_cnt > 0 else 0.0
                print(
                    f"[redim step {step:05d} | {elapsed_m:5.1f}m] {sps:.2f} step/s | "
                    f"loss={avg_loss:.3f} active_film_cos={avg_film:.3f} "
                    f"ws_cos={avg_ws:.3f} alk_cos={avg_alk:.3f} wav_spk_cos={avg_wav:.3f} "
                    f"RSS={get_rss_mb():.1f}MB",
                    flush=True,
                )
                t_log = now
                log_steps = 0
                log_loss_sum = 0.0
                log_film_cos_sum = 0.0
                log_film_cnt = 0
                log_ws_cos_sum = 0.0
                log_alk_cos_sum = 0.0
                log_alk_cnt = 0
                log_wav_cos_sum = 0.0
                log_wav_cnt = 0

            if step % 500 == 0:
                trim_memory()

            if step % eval_every == 0 or step == max_steps or stop_requested:
                ev = _evaluate_redim_cloner(
                    cloner=cloner,
                    pred=pred,
                    voc=voc,
                    teacher_film_mod=teacher_film_mod,
                    v04_ds=v04_ds,
                    v04_alkove=v04_alkove,
                    all_spk_to_clips=all_spk_to_clips,
                    globe_ds=globe_ds,
                    ws_pt=ws_pt,
                    utmos=utmos,
                    max_v04_clips=eval_v04_clips,
                    max_globe_spks=eval_globe_spks,
                )
                score = (
                    1.50 * ev["globe_ws"]
                    + 1.00 * ev["v04_ws"]
                    + 0.75 * ev["active_film_cos"]
                    + 0.25 * ev["globe_alk"]
                    + 0.25 * ev["v04_alk"]
                )
                elapsed = time.perf_counter() - t_global
                _save_v06_ckpt(latest_ckpt, cloner, pred, voc, None, None, ev, "redim_cloner", step, elapsed)
                if score > best_score or not best_ckpt.is_file():
                    best_score = score
                    best_metrics = ev
                    _save_v06_ckpt(best_ckpt, cloner, pred, voc, None, None, ev, "redim_cloner", step, elapsed)

                print(
                    f"[redim EVAL step {step:05d}] "
                    f"active_film_cos={ev['active_film_cos']:.3f} | "
                    f"v04_unseen(ws={ev['v04_ws']:.3f} alk={ev['v04_alk']:.3f}) | "
                    f"globe_unseen[{ev['globe_n']}](ws={ev['globe_ws']:.3f} alk={ev['globe_alk']:.3f}) | "
                    f"utmos={ev['utmos']:.3f} | score={score:.3f} RSS={ev['rss_mb']:.1f}MB",
                    flush=True,
                )
                cloner.train()
    finally:
        v04_ds.close()
        globe_ds.close()

    trim_memory()
    if best_ckpt.is_file() and not cfg.smoke_test:
        _run_export_subprocess(
            ckpt_path=best_ckpt,
            data_dir=cfg.v04_dir,
            export_dir=cfg.export_dir,
            repo_id=cfg.repo_id,
            space_dir=cfg.space_dir,
            space_repo_id=cfg.space_repo_id,
            upload=not cfg.no_upload,
        )

    return {
        "best_ckpt": str(best_ckpt),
        "latest_ckpt": str(latest_ckpt),
        "best_metrics": best_metrics,
        "steps": step,
        "elapsed_s": round(time.perf_counter() - t_global, 2),
    }


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="8-Hour 2,167-Speaker ReDimCAMCloner Trainer.")
    ap.add_argument("--v04-dir", type=Path, default=Path("data/v04_data"))
    ap.add_argument("--globe-dir", type=Path, default=Path("data/globe_refs"))
    ap.add_argument("--v06-ckpt", type=Path, default=Path("checkpoints/v06/v06_best.pt"))
    ap.add_argument("--v05-ckpt", type=Path, default=Path("checkpoints/v05r/v05r_best.pt"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/v06_redim"))
    ap.add_argument("--export-dir", type=Path, default=Path("exports/chotu_v06_redim"))
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--repo-id", type=str, default="KingNish/Chotu-TTS-v0.6")
    ap.add_argument("--space-dir", type=str, default="")
    ap.add_argument("--space-repo-id", type=str, default="KingNish/Chotu-TTS")
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--crop-frames", type=int, default=64)
    ap.add_argument("--min-crop-sec", type=float, default=3.0)
    ap.add_argument("--max-crop-sec", type=float, default=9.0)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--wav-spk-every", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args(argv)

    train_redim_cloner(
        ReDimClonerTrainConfig(
            v04_dir=args.v04_dir,
            globe_dir=args.globe_dir,
            v06_ckpt=args.v06_ckpt,
            v05_ckpt=args.v05_ckpt,
            ckpt_dir=args.ckpt_dir,
            export_dir=args.export_dir,
            resume_ckpt=args.resume,
            repo_id=args.repo_id,
            space_dir=args.space_dir,
            space_repo_id=args.space_repo_id,
            hours=args.hours,
            batch_size=args.batch_size,
            crop_frames=args.crop_frames,
            min_crop_sec=args.min_crop_sec,
            max_crop_sec=args.max_crop_sec,
            eval_every=args.eval_every,
            wav_spk_every=args.wav_spk_every,
            lr=args.lr,
            threads=args.threads,
            seed=args.seed,
            no_upload=args.no_upload,
            smoke_test=args.smoke_test,
        )
    )


if __name__ == "__main__":
    main()


__all__ = ["ReDimClonerTrainConfig", "train_redim_cloner", "main"]
