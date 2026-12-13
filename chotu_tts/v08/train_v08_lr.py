"""Chotu TTS v0.8-LR 40 Hz 1-Step Latent GAN Refiner Trainer (No EMA).

Trains ONLY `model.refiner` (40 Hz 1-step conditional latent refiner) and `LatentMSD`
(3-scale 40 Hz latent multi-scale discriminator: 40 Hz raw, 20 Hz 2x AvgPool, and
temporal derivative Δx) on top of a frozen v0.8 base (`cloner`, `mas`, `predictor`,
`vocoder`).

Hardened for 2-CPU / 2.0 GiB RAM:
- Strictly NO EMA anywhere.
- `OMP/MKL/OPENBLAS/NUMEXPR=2`, `gc.collect()` + `trim_memory()` every 200 steps.
- Fast 40 Hz crop builder that skips unused target OGG decoding (10-12 steps/s).
- Clean SIGTERM/SIGINT checkpointing.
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
import gc
import json
import math
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from chotu_tts.core.aligner import MASAligner
from chotu_tts.core.dsp import compute_mcd_and_sc
from chotu_tts.core.wespeaker import WESPEAKER_FILE, WeSpeakerResNet34PT
from chotu_tts.models.v08 import FRONTEND_LF0_STD
from chotu_tts.models.v08_lr import (
    LR_LATENT_DIM,
    ChotuLatentRefiner,
    ChotuV08LRConfig,
    ChotuV08LRModel,
)
from chotu_tts.train.data import (
    FS,
    HOP,
    N_BAP,
    N_MCEP,
    build_pos_from_durs,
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
from chotu_tts.v06.train_v06_12h import (
    CLONER_SR,
    _build_speaker_clip_index,
    _resample_24k_to_16k_torch,
)
from chotu_tts.v06.train_v06_sim import GlobeRefsDataset, _build_predicted_crop_expansion
from chotu_tts.v07.cloner import EndToEndReDimCAMClonerV07
from chotu_tts.v07.train_v07 import (
    _sample_globe_balanced_batch,
    build_crop_tensors_v07,
    compute_f0_bucket_probs,
    compute_wsd_lr,
    f0_distribution_match_loss,
)
from chotu_tts.v08.train_v08 import (
    LangShardBundle,
    _sample_shard_ref_16k,
    compute_lang_sampling_probs,
    delta_f0_and_std_loss,
    discover_multilingual_shards,
    sample_lang_id_with_dropout,
)
from chotu_tts.v08.vocab_ipa import PAD_ID_V08

N_MCEP_V08 = 48


@dataclass
class V08LRTrainConfig:
    """Configuration for Chotu TTS v0.8-LR 40 Hz Latent GAN Refiner trainer."""

    init_v08: Path | None = None
    resume: Path | None = None
    v04_dir: Path = Path("/root/tiny_dsp_tts/data/v04_data")
    mcep48_dir: Path = Path("/root/tiny_dsp_tts/data/v07_mcep48")
    tier2_dir: Path = Path("/root/tiny_dsp_tts/data/v08_tier2")
    globe_dir: Path = Path("/root/tiny_dsp_tts/data/globe_refs_10k")
    out_dir: Path = Path("/root/tiny_dsp_tts/checkpoints/v08_lr")
    hours: float = 6.0
    steps: int = 0
    batch_size: int = 4
    crop_frames: int = 96
    peak_lr: float = 2e-4
    disc_lr: float = 2e-4
    min_lr: float = 1e-5
    warmup_steps: int = 300
    gan_ramp_steps: int = 500
    full_decay: bool = False
    eval_every: int = 2500
    eval_at_start: bool = False
    log_every: int = 100
    norm_samples: int = 500
    lang_temp_alpha: float = 0.65
    lang_dropout_p: float = 0.35
    ref_aug_prob: float = 0.25
    v04_eval_clips: int = 8
    globe_eval_speakers: int = 30
    threads: int = 2
    seed: int = 42
    e2e: bool = False
    globe_every: int = 5
    disc_every: int = 2


# ---------------------------------------------------------------------------
# 1. 54-dim Dataset Normalization Stats
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_latent_norm_stats(
    shards: Mapping[str, LangShardBundle],
    n_samples: int = 500,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute float64 per-channel mean [54] and std [54] stratified across all shards.

    Channels: `0..47` = 48-MCEP (all frames), `48..52` = 5-BAP (all frames),
    `53` = `log_f0` (voiced frames only, `v > 0.5`).
    """
    rng = np.random.default_rng(seed)
    lang_keys = sorted(shards.keys())
    if not lang_keys:
        raise ValueError("No language shards provided for latent norm stats.")

    per_lang = max(1, int(n_samples) // len(lang_keys))
    rem = max(0, int(n_samples) - per_lang * len(lang_keys))

    mb_sum = np.zeros((N_MCEP_V08 + N_BAP,), dtype=np.float64)
    mb_sq = np.zeros((N_MCEP_V08 + N_BAP,), dtype=np.float64)
    mb_cnt = 0

    f0_sum = 0.0
    f0_sq = 0.0
    f0_cnt = 0

    for idx_l, lg in enumerate(lang_keys):
        bundle = shards[lg]
        ds = bundle.ds
        pool = np.asarray(ds.train_idx if len(ds.train_idx) > 0 else np.arange(len(ds.f_offs)), dtype=np.int64)
        if len(pool) == 0:
            continue
        k = min(len(pool), per_lang + (1 if idx_l < rem else 0))
        chosen = rng.choice(pool, size=k, replace=False)
        for ci in chosen:
            ci_i = int(ci)
            c = ds.get_clip(ci_i)
            t_i = len(c["lf0"])
            if t_i <= 0:
                continue
            f0_off = int(ds.f_offs[ci_i])
            mcep = np.asarray(bundle.mcep48_mm[f0_off : f0_off + t_i], dtype=np.float64)
            bap = np.asarray(c["bap"][:t_i], dtype=np.float64)
            n_t = min(len(mcep), len(bap), t_i)
            if n_t <= 0:
                continue
            mb = np.concatenate([mcep[:n_t], bap[:n_t]], axis=-1)
            mb_sum += mb.sum(axis=0)
            mb_sq += (mb * mb).sum(axis=0)
            mb_cnt += n_t

            v_mask = np.asarray(c["v"][:n_t], dtype=np.float32) > 0.5
            if np.any(v_mask):
                lf0_v = np.asarray(c["lf0"][:n_t], dtype=np.float64)[v_mask]
                f0_sum += float(lf0_v.sum())
                f0_sq += float((lf0_v * lf0_v).sum())
                f0_cnt += int(lf0_v.shape[0])

    if mb_cnt == 0:
        raise RuntimeError("No frames accumulated when computing 54-dim latent norm stats.")

    mb_mean = mb_sum / float(mb_cnt)
    mb_var = np.maximum(mb_sq / float(mb_cnt) - mb_mean * mb_mean, 1e-8)
    mb_std = np.sqrt(mb_var)

    if f0_cnt > 0:
        f0_mean = f0_sum / float(f0_cnt)
        f0_var = max(f0_sq / float(f0_cnt) - f0_mean * f0_mean, 1e-8)
        f0_std = math.sqrt(f0_var)
    else:
        f0_mean = 5.0
        f0_std = 0.25

    mean_np = np.concatenate([mb_mean, np.array([f0_mean], dtype=np.float64)], axis=0)
    std_np = np.concatenate([mb_std, np.array([f0_std], dtype=np.float64)], axis=0)
    std_np = np.clip(std_np, 1e-4, None)

    mean_t = torch.from_numpy(mean_np.astype(np.float32))
    std_t = torch.from_numpy(std_np.astype(np.float32))
    assert mean_t.shape == (LR_LATENT_DIM,) and std_t.shape == (LR_LATENT_DIM,)
    return mean_t, std_t


# ---------------------------------------------------------------------------
# 2. Fast 40 Hz Crop Builder (No Target OGG Decoding)
# ---------------------------------------------------------------------------


def build_crop_tensors_lr(
    ds: Any,
    mcep48_mm: np.ndarray,
    clips: list[dict[str, Any]],
    durs_list: list[np.ndarray],
    crop_f: int,
    lf0_mean: float,
    rng: np.random.Generator,
) -> dict[str, torch.Tensor]:
    """Slice random `crop_f` 40 Hz frames from memmap without decoding target OGG audio."""
    bsz = len(clips)
    p2f = torch.zeros((bsz, crop_f), dtype=torch.long)
    pos = torch.zeros((bsz, crop_f, 6), dtype=torch.float32)
    f_mask = torch.zeros((bsz, crop_f), dtype=torch.float32)
    lf0 = torch.full((bsz, crop_f), float(lf0_mean), dtype=torch.float32)
    voi = torch.zeros((bsz, crop_f), dtype=torch.float32)
    mcep48 = torch.zeros((bsz, crop_f, N_MCEP_V08), dtype=torch.float32)
    bap = torch.ones((bsz, crop_f, N_BAP), dtype=torch.float32)

    for bi, (c, durs) in enumerate(zip(clips, durs_list)):
        ci = int(c["ci"])
        f0_off = int(ds.f_offs[ci])
        t_i = len(c["lf0"])
        s = int(rng.integers(0, t_i - crop_f + 1)) if t_i > crop_f else 0
        avail = min(crop_f, t_i - s)
        p2f_i, pos_i = build_pos_from_durs(durs, s, crop_f)
        p2f[bi] = torch.from_numpy(p2f_i)
        pos[bi] = torch.from_numpy(pos_i)
        f_mask[bi, :avail] = 1.0
        lf0[bi, :avail] = torch.from_numpy(c["lf0"][s : s + avail])
        voi[bi, :avail] = torch.from_numpy(c["v"][s : s + avail])
        mcep48[bi, :avail] = torch.from_numpy(
            np.asarray(mcep48_mm[f0_off + s : f0_off + s + avail], dtype=np.float32)
        )
        bap[bi, :avail] = torch.from_numpy(c["bap"][s : s + avail])

    return {
        "p2f": p2f,
        "pos": pos,
        "f_mask": f_mask,
        "lf0": lf0,
        "v": voi,
        "mcep": mcep48,
        "bap": bap,
    }


# ---------------------------------------------------------------------------
# 3. 3-Scale 40 Hz Latent Multi-Scale Discriminator (~124K params)
# ---------------------------------------------------------------------------


class _LatentSubDisc(nn.Module):
    """Single lightweight spectral-norm Conv1d sub-discriminator (~41.2K params)."""

    def __init__(self, in_ch: int = LR_LATENT_DIM + 1, hidden: int = 48, mid: int = 64) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            [
                spectral_norm(nn.Conv1d(in_ch, hidden, kernel_size=5, stride=1, padding=2)),
                spectral_norm(nn.Conv1d(hidden, mid, kernel_size=5, stride=2, padding=2)),
                spectral_norm(nn.Conv1d(mid, mid, kernel_size=3, stride=2, padding=1)),
            ]
        )
        self.head = spectral_norm(nn.Conv1d(mid, 1, kernel_size=3, stride=1, padding=1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        feats: list[torch.Tensor] = []
        h = x
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.2, inplace=False)
            feats.append(h)
        logits = self.head(h)
        return logits, feats


class LatentMSD(nn.Module):
    """3-scale 40 Hz Latent Multi-Scale Discriminator (~124K params).

    Scales:
      1. Raw 40 Hz (`T`)
      2. 2x AvgPool 20 Hz (`T // 2`)
      3. Temporal derivative `Δx = x[:, 1:] - x[:, :-1]` (`T - 1`)

    Operates on `[x_norm (54), v_prob (1)] -> 55` channels, masked by `f_mask`.
    Caller must replace unvoiced `lf0` (channel 53) with `x_pred_norm[..., 53]` in BOTH
    real and fake inputs so the discriminator never cheats on unvoiced `lf0=0`.
    """

    def __init__(self, in_ch: int = LR_LATENT_DIM + 1, hidden: int = 48, mid: int = 64) -> None:
        super().__init__()
        self.disc_raw = _LatentSubDisc(in_ch=in_ch, hidden=hidden, mid=mid)
        self.disc_pool2 = _LatentSubDisc(in_ch=in_ch, hidden=hidden, mid=mid)
        self.disc_delta = _LatentSubDisc(in_ch=in_ch, hidden=hidden, mid=mid)

    def forward(
        self,
        x_norm: torch.Tensor,
        v_prob: torch.Tensor,
        f_mask: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        x_in = torch.cat([x_norm, v_prob.unsqueeze(-1)], dim=-1)  # [B, T, 55]
        if f_mask is not None:
            x_in = x_in * f_mask.unsqueeze(-1)
        x_c = x_in.transpose(1, 2)  # [B, 55, T]

        logits_list: list[torch.Tensor] = []
        feats_list: list[list[torch.Tensor]] = []

        # Scale 1: Raw 40 Hz
        lg1, ft1 = self.disc_raw(x_c)
        logits_list.append(lg1)
        feats_list.append(ft1)

        # Scale 2: 2x AvgPool 20 Hz
        if x_c.shape[-1] >= 4:
            x_pool = F.avg_pool1d(x_c, kernel_size=2, stride=2)
        else:
            x_pool = x_c
        lg2, ft2 = self.disc_pool2(x_pool)
        logits_list.append(lg2)
        feats_list.append(ft2)

        # Scale 3: Temporal derivative Δx (sharp consonant/formant transitions)
        if x_c.shape[-1] >= 2:
            x_delta = x_c[:, :, 1:] - x_c[:, :, :-1]
            if f_mask is not None:
                pair_m = (f_mask[:, 1:] * f_mask[:, :-1]).unsqueeze(1)
                x_delta = x_delta * pair_m
        else:
            x_delta = torch.zeros_like(x_c)
        lg3, ft3 = self.disc_delta(x_delta)
        logits_list.append(lg3)
        feats_list.append(ft3)

        return logits_list, feats_list


# ---------------------------------------------------------------------------
# 4. Losses (Hinge GAN, Feature Matching, Sharpness, Hi-Band BAP, Masked L1)
# ---------------------------------------------------------------------------


def hinge_disc_loss(real_logits: list[torch.Tensor], fake_logits: list[torch.Tensor]) -> torch.Tensor:
    loss = real_logits[0].new_zeros(())
    for r, f in zip(real_logits, fake_logits):
        loss = loss + F.relu(1.0 - r).mean() + F.relu(1.0 + f).mean()
    return loss / float(max(len(real_logits), 1))


def hinge_gen_loss(fake_logits: list[torch.Tensor]) -> torch.Tensor:
    loss = fake_logits[0].new_zeros(())
    for f in fake_logits:
        loss = loss + (-f).mean()
    return loss / float(max(len(fake_logits), 1))


def feature_matching_loss(
    real_feats: list[list[torch.Tensor]],
    fake_feats: list[list[torch.Tensor]],
) -> torch.Tensor:
    loss = real_feats[0][0].new_zeros(())
    n_terms = 0
    for r_scale, f_scale in zip(real_feats, fake_feats):
        for r_f, f_f in zip(r_scale, f_scale):
            loss = loss + F.l1_loss(f_f, r_f.detach())
            n_terms += 1
    return loss / float(max(n_terms, 1))


def masked_latent_l1_loss(
    x_out_norm: torch.Tensor,
    x_gt_norm: torch.Tensor,
    v_gt: torch.Tensor,
    f_mask: torch.Tensor,
) -> torch.Tensor:
    """Masked L1 in normalized space: all frames for mcep+bap (0..52), voiced only for lf0 (53)."""
    fm_3d = f_mask.unsqueeze(-1)
    vm = (v_gt > 0.5).float() * f_mask
    mb_err = (torch.abs(x_out_norm[..., :53] - x_gt_norm[..., :53]) * fm_3d).sum()
    f0_err = (torch.abs(x_out_norm[..., 53] - x_gt_norm[..., 53]) * vm).sum()
    denom = (f_mask.sum() * 53.0 + vm.sum()).clamp(min=1.0)
    return (mb_err + f0_err) / denom


def _masked_clip_std(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute per-clip channel std `[B, C]` over valid frames `mask [B, T]`."""
    m = mask.unsqueeze(-1)
    w_sum = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean = (x * m).sum(dim=1, keepdim=True) / w_sum
    var = (((x - mean) ** 2) * m).sum(dim=1) / w_sum.squeeze(1)
    return torch.sqrt(var + 1e-6)


def mcep_sharpness_loss(
    mcep_out: torch.Tensor,
    mcep_gt: torch.Tensor,
    f_mask: torch.Tensor,
) -> torch.Tensor:
    """Match channel std + temporal delta std on `c0` and high-order `c13..47`."""
    sel_out = torch.cat([mcep_out[..., :1], mcep_out[..., 13:48]], dim=-1)
    sel_gt = torch.cat([mcep_gt[..., :1], mcep_gt[..., 13:48]], dim=-1)

    std_out = _masked_clip_std(sel_out, f_mask)
    std_gt = _masked_clip_std(sel_gt, f_mask)
    l_ch_std = F.l1_loss(std_out, std_gt)

    if sel_out.shape[1] >= 2:
        pair_m = f_mask[:, 1:] * f_mask[:, :-1]
        dt_out = sel_out[:, 1:] - sel_out[:, :-1]
        dt_gt = sel_gt[:, 1:] - sel_gt[:, :-1]
        dt_std_out = _masked_clip_std(dt_out, pair_m)
        dt_std_gt = _masked_clip_std(dt_gt, pair_m)
        l_dt_std = F.l1_loss(dt_std_out, dt_std_gt)
    else:
        l_dt_std = sel_out.new_zeros(())

    return 0.5 * l_ch_std + 0.5 * l_dt_std


def bap_hiband_loss(
    bap_out: torch.Tensor,
    bap_gt: torch.Tensor,
    f_mask: torch.Tensor,
    over_weight: float = 2.0,
    under_weight: float = 0.5,
) -> torch.Tensor:
    """Asymmetric penalty against hi-band `bap[..., 3:5]` over-prediction (breathy/buzzy hiss)."""
    diff = bap_out[..., 3:5] - bap_gt[..., 3:5]
    asym = over_weight * F.relu(diff) + under_weight * F.relu(-diff)
    fm_3d = f_mask.unsqueeze(-1)
    return (asym * fm_3d).sum() / (f_mask.sum().clamp(min=1.0) * 2.0)


def _compute_lr_step(
    step: int,
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
    total_steps: int | None,
    time_progress: float | None,
    full_decay: bool,
) -> float:
    if full_decay:
        if step <= warmup_steps and warmup_steps > 0:
            return min_lr + (peak_lr - min_lr) * (float(step) / float(warmup_steps))
        if time_progress is not None:
            prog = max(0.0, min(1.0, float(time_progress)))
        elif total_steps is not None and total_steps > warmup_steps:
            prog = max(0.0, min(1.0, float(step - warmup_steps) / float(total_steps - warmup_steps)))
        else:
            prog = 0.0
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
    return compute_wsd_lr(
        step=step,
        base_lr=peak_lr,
        min_lr=min_lr,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        time_progress=time_progress,
    )


def _set_opt_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for pg in opt.param_groups:
        pg["lr"] = float(lr) * float(pg.get("lr_scale", 1.0))


# ---------------------------------------------------------------------------
# 5. Atomic Checkpointing
# ---------------------------------------------------------------------------


def _save_v08_lr_ckpt(
    path: Path,
    cloner: EndToEndReDimCAMClonerV07,
    model: ChotuV08LRModel,
    mas: MASAligner,
    disc: nn.Module,
    metrics: dict[str, Any],
    step: int,
    elapsed_s: float,
    langs: Sequence[str],
    opt_g: torch.optim.Optimizer | None = None,
    opt_d: torch.optim.Optimizer | None = None,
    stage: str = "lr",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    refiner_cfg = model.refiner.get_config() if hasattr(model.refiner, "get_config") else {}
    payload: dict[str, Any] = {
        "version": "v0.8-lr",
        "stage": stage,
        "step": int(step),
        "elapsed_s": round(float(elapsed_s), 2),
        "langs": list(langs),
        "metrics": metrics,
        "cloner_config": cloner.get_config(),
        "pred_config": model.predictor.get_config(),
        "vocoder_config": model.vocoder.get_config(),
        "refiner_config": refiner_cfg,
        "cloner_state_dict": cloner.state_dict(),
        "pred_state_dict": model.predictor.state_dict(),
        "vocoder_state_dict": model.vocoder.state_dict(),
        "refiner_state_dict": model.refiner.state_dict(),
        "mas_state_dict": mas.state_dict(),
        "disc_state_dict": disc.state_dict(),
    }
    if opt_g is not None:
        payload["opt_g_state_dict"] = opt_g.state_dict()
    if opt_d is not None:
        payload["opt_d_state_dict"] = opt_d.state_dict()
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# 6. Real Synthesis Evaluation (`v04_unseen` + `globe_unseen[30]`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_v08_lr_v04_unseen(
    cloner: EndToEndReDimCAMClonerV07,
    model: ChotuV08LRModel,
    en_bundle: LangShardBundle,
    all_spk_to_clips: dict[int, list[int]],
    ws_pt: WeSpeakerResNet34PT | None,
    utmos: nn.Module | None,
    max_clips: int = 8,
) -> dict[str, float]:
    """Evaluate `v04_unseen` using `model.synthesize_lr(...)` and report sharpness + prosody."""
    was_refiner_training = model.refiner.training
    was_vocoder_training = model.vocoder.training
    cloner.eval()
    model.eval()

    ds = en_bundle.ds
    alkove_embs = en_bundle.alkove_embs
    utmos_l: list[float] = []
    ws_l: list[float] = []
    alk_l: list[float] = []
    mcd_l: list[float] = []
    hi_std_l: list[float] = []
    f0_std_l: list[float] = []

    eval_list = ds.unseen_eval_idx[:max_clips] if max_clips > 0 else ds.unseen_eval_idx
    try:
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
                alk_l.append(float(np.dot(cloner_out.spk_id[0].cpu().numpy(), alkove_embs[ref_ci])))

            ids_t = torch.from_numpy(c["ids"]).long().unsqueeze(0)
            wav_p, aux = model.synthesize_lr(
                ids_t,
                cloner_out.film_pack,
                style_tokens=cloner_out.style_tokens,
                prosody_stats=cloner_out.prosody_stats,
                lang_id=en_bundle.lang_id,
                center_z=True,
            )
            if wav_p.ndim == 1:
                wav_p = wav_p.unsqueeze(0)
            wav_np = wav_p.squeeze(0).cpu().numpy()
            n_s = len(wav_np)

            mcep_a = aux["mcep"]
            if mcep_a.ndim == 3:
                mcep_a = mcep_a[0]
            if mcep_a.shape[0] >= 2 and mcep_a.shape[-1] >= 48:
                hi_std_l.append(float(mcep_a[:, 13:48].std(dim=0).mean().item()))

            lf0_a = aux["log_f0"].reshape(-1)
            voi_a = aux["voicing"].reshape(-1) > 0.5
            if int(voi_a.sum().item()) >= 2:
                f0_std_l.append(float(lf0_a[voi_a].std().item()))

            gt_np = ds.read_pcm_slice(c["a_off"], c["a_len"], 0, min(n_s, c["pcm_len"]))
            n_min = min(len(gt_np), n_s)
            if n_min >= HOP * 4:
                mcd, _ = compute_mcd_and_sc(gt_np[:n_min], wav_np[:n_min])
                if math.isfinite(mcd):
                    mcd_l.append(float(mcd))
            if ws_pt is not None and n_s >= 8000:
                emb_p = ws_pt(wav_p)[0].cpu().numpy()
                ws_l.append(float(np.dot(emb_p, c["spk_emb"])))
            if utmos is not None and n_s >= 8000:
                utmos_l.append(float(score_utmos_full_24k(utmos, wav_p)))
    finally:
        model.refiner.train(was_refiner_training)
        model.vocoder.train(was_vocoder_training)

    gc.collect()
    trim_memory()
    return {
        "utmos": round(float(np.mean(utmos_l)) if utmos_l else 0.0, 4),
        "ws_cos": round(float(np.mean(ws_l)) if ws_l else 0.0, 4),
        "alk_cos": round(float(np.mean(alk_l)) if alk_l else 0.0, 4),
        "mcd": round(float(np.mean(mcd_l)) if mcd_l else 0.0, 3),
        "hi_std": round(float(np.mean(hi_std_l)) if hi_std_l else 0.0, 4),
        "f0_std": round(float(np.mean(f0_std_l)) if f0_std_l else 0.0, 4),
    }


@torch.no_grad()
def evaluate_v08_lr_globe_unseen(
    cloner: EndToEndReDimCAMClonerV07,
    model: ChotuV08LRModel,
    globe_ds: GlobeRefsDataset,
    en_bundle: LangShardBundle,
    ws_pt: WeSpeakerResNet34PT | None,
    utmos: nn.Module | None,
    max_speakers: int = 30,
) -> dict[str, float]:
    """Evaluate `globe_unseen` using `model.synthesize_lr(...)`."""
    was_refiner_training = model.refiner.training
    was_vocoder_training = model.vocoder.training
    cloner.eval()
    model.eval()

    utmos_l: list[float] = []
    ws_l: list[float] = []
    alk_l: list[float] = []

    eval_spks = globe_ds.unseen_idx[:max_speakers] if max_speakers > 0 else globe_ds.unseen_idx
    if len(eval_spks) == 0:
        model.refiner.train(was_refiner_training)
        model.vocoder.train(was_vocoder_training)
        return {"utmos": 0.0, "ws_cos": 0.0, "alk_cos": 0.0, "n_spks": 0}

    v04_ds = en_bundle.ds
    text_pool = v04_ds.unseen_eval_idx if len(v04_ds.unseen_eval_idx) > 0 else v04_ds.train_idx
    try:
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
            alk_l.append(float(np.dot(cloner_out.spk_id[0].cpu().numpy(), globe_ds.alkove_embs[si_i])))

            text_ci = int(text_pool[idx_i % len(text_pool)])
            c = v04_ds.get_clip(text_ci)
            ids_t = torch.from_numpy(c["ids"]).long().unsqueeze(0)
            wav_p, _aux = model.synthesize_lr(
                ids_t,
                cloner_out.film_pack,
                style_tokens=cloner_out.style_tokens,
                prosody_stats=cloner_out.prosody_stats,
                lang_id=en_bundle.lang_id,
                center_z=True,
            )
            if wav_p.ndim == 1:
                wav_p = wav_p.unsqueeze(0)
            n_s = int(wav_p.shape[-1])
            if ws_pt is not None and n_s >= 8000:
                emb_p = ws_pt(wav_p)[0].cpu().numpy()
                ws_l.append(float(np.dot(emb_p, globe_ds.ws_embs[si_i])))
            if utmos is not None and n_s >= 8000:
                utmos_l.append(float(score_utmos_full_24k(utmos, wav_p)))
    finally:
        model.refiner.train(was_refiner_training)
        model.vocoder.train(was_vocoder_training)

    gc.collect()
    trim_memory()
    return {
        "utmos": round(float(np.mean(utmos_l)) if utmos_l else 0.0, 4),
        "ws_cos": round(float(np.mean(ws_l)) if ws_l else 0.0, 4),
        "alk_cos": round(float(np.mean(alk_l)) if alk_l else 0.0, 4),
        "n_spks": int(len(eval_spks)),
    }


# ---------------------------------------------------------------------------
# 7. Main Training Loop (No EMA)
# ---------------------------------------------------------------------------


def train_v08_lr(cfg: V08LRTrainConfig) -> dict[str, Any]:
    """Train the v0.8-LR 40 Hz 1-step Latent GAN Refiner + LatentMSD."""
    stop_requested = False

    def _on_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(f"[v0.8-LR] Signal {signum} received; saving latest checkpoint and stopping...", flush=True)

    try:
        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)
    except ValueError:
        pass

    torch.set_num_threads(max(1, int(cfg.threads)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    t_start = time.perf_counter()

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = cfg.out_dir / "v08_lr_best.pt"
    latest_ckpt = cfg.out_dir / "v08_lr_latest.pt"

    # Global stats from v04 metadata
    v04_meta = json.loads((cfg.v04_dir / "meta.json").read_text(encoding="utf-8"))
    gstats = v04_meta["global_stats"]
    lf0_mean = float(gstats["log_f0_mean"])
    lf0_std = float(gstats["log_f0_std"])
    mcep36_mean = np.asarray(gstats["mcep_mean"], dtype=np.float32)
    mcep36_std = np.asarray(gstats["mcep_std"], dtype=np.float32)

    shards, _mcep48_mean, _mcep48_std = discover_multilingual_shards(
        cfg.v04_dir, cfg.mcep48_dir, cfg.tier2_dir, lf0_mean_default=lf0_mean
    )
    en_bundle = shards["en"]
    all_en_spk_to_clips = _build_speaker_clip_index(en_bundle.ds, np.arange(len(en_bundle.ds.speaker_id)))  # type: ignore[arg-type]

    lang_clip_counts = {k: len(b.ds.train_idx) for k, b in shards.items()}
    lang_names, lang_probs = compute_lang_sampling_probs(lang_clip_counts, alpha=cfg.lang_temp_alpha)
    print(
        f"[v0.8-LR] Loaded {len(lang_names)} shards (alpha={cfg.lang_temp_alpha}): "
        + ", ".join(f"{lg}={lang_clip_counts[lg]}({p:.2%})" for lg, p in zip(lang_names, lang_probs)),
        flush=True,
    )

    cloner = EndToEndReDimCAMClonerV07()
    model = ChotuV08LRModel(ChotuV08LRConfig(use_aligner=False))
    mas = MASAligner(enc_dim=96, feat_dim=N_MCEP + 2, align_dim=64, prior_scaling=1.0)
    stage_name = "lr_e2e" if cfg.e2e else "lr"
    disc: nn.Module = CombinedDiscriminators() if cfg.e2e else LatentMSD()
    criterion = OvernightLoss(sr=FS) if cfg.e2e else None

    if cfg.e2e:
        opt_g = torch.optim.AdamW(
            [
                {"params": list(model.refiner.parameters()), "lr": cfg.peak_lr, "lr_scale": 1.0},
                {"params": list(model.vocoder.parameters()), "lr": 0.5 * cfg.peak_lr, "lr_scale": 0.5},
            ],
            lr=cfg.peak_lr,
            betas=(0.8, 0.99),
            weight_decay=1e-4,
        )
    else:
        opt_g = torch.optim.AdamW(model.refiner.parameters(), lr=cfg.peak_lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=cfg.disc_lr, betas=(0.8, 0.99), weight_decay=1e-4)

    start_step = 0
    resumed_refiner = False

    if cfg.resume is not None:
        ck = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        model.load_v08_checkpoint(cfg.resume, strict_base=True)
        if "cloner_state_dict" in ck:
            cloner.load_state_dict(ck["cloner_state_dict"], strict=True)
        if "mas_state_dict" in ck:
            mas.load_state_dict(ck["mas_state_dict"], strict=False)
        if "refiner_state_dict" in ck:
            model.refiner.load_state_dict(ck["refiner_state_dict"], strict=True)
            resumed_refiner = True
        same_stage = (not cfg.e2e) or (ck.get("stage") == "lr_e2e")
        if same_stage:
            if "disc_state_dict" in ck:
                disc.load_state_dict(ck["disc_state_dict"], strict=True)
            if "opt_g_state_dict" in ck:
                opt_g.load_state_dict(ck["opt_g_state_dict"])
            if "opt_d_state_dict" in ck:
                opt_d.load_state_dict(ck["opt_d_state_dict"])
            start_step = int(ck.get("step", 0))
            print(f"[v0.8-LR] Resumed ({stage_name}) from {cfg.resume} at step {start_step}", flush=True)
        else:
            print(
                f"[v0.8-LR] Warm-started --e2e refiner+vocoder from {cfg.resume} "
                f"(prev stage={ck.get('stage', 'unknown')}; fresh CombinedDiscriminators & optimizers)",
                flush=True,
            )
        del ck
    elif cfg.init_v08 is not None:
        model.load_v08_checkpoint(cfg.init_v08, strict_base=True)
        ck = torch.load(cfg.init_v08, map_location="cpu", weights_only=False)
        if "cloner_state_dict" in ck:
            cloner.load_state_dict(ck["cloner_state_dict"], strict=True)
        if "mas_state_dict" in ck:
            mas.load_state_dict(ck["mas_state_dict"], strict=False)
        print(f"[v0.8-LR] Initialized frozen v0.8 base from {cfg.init_v08} (mode={stage_name})", flush=True)
        del ck
    else:
        raise ValueError("Must specify either --init-v08 or --resume.")

    if not resumed_refiner:
        t_stats = time.perf_counter()
        lat_mean, lat_std = compute_latent_norm_stats(shards, n_samples=cfg.norm_samples, seed=cfg.seed)
        model.refiner.set_norm_stats(lat_mean, lat_std)
        print(
            f"[v0.8-LR] Computed 54-dim norm stats ({cfg.norm_samples} clips, "
            f"{time.perf_counter() - t_stats:.1f}s): "
            f"mcep_c0={lat_mean[0]:.2f}±{lat_std[0]:.2f} "
            f"bap4={lat_mean[52]:.3f}±{lat_std[52]:.3f} "
            f"lf0={lat_mean[53]:.3f}±{lat_std[53]:.3f}",
            flush=True,
        )

    # Freeze base modules strictly; unfreeze refiner (+ vocoder in --e2e) + disc
    frozen_mods = (cloner, mas, model.predictor) if cfg.e2e else (cloner, mas, model.predictor, model.vocoder)
    for mod in frozen_mods:
        for p in mod.parameters():
            p.requires_grad_(False)
        mod.eval()
    for p in model.refiner.parameters():
        p.requires_grad_(True)
    model.refiner.train()
    if cfg.e2e:
        for p in model.vocoder.parameters():
            p.requires_grad_(True)
        model.vocoder.train()
        g_trainable = list(model.refiner.parameters()) + list(model.vocoder.parameters())
    else:
        g_trainable = list(model.refiner.parameters())
    for p in disc.parameters():
        p.requires_grad_(True)
    disc.train()

    n_refiner_params = sum(p.numel() for p in model.refiner.parameters() if p.requires_grad)
    n_vocoder_params = sum(p.numel() for p in model.vocoder.parameters() if p.requires_grad)
    n_disc_params = sum(p.numel() for p in disc.parameters() if p.requires_grad)
    print(
        f"[v0.8-LR] mode={stage_name} | Trainable params: refiner={n_refiner_params:,} "
        f"vocoder={n_vocoder_params:,} | disc={n_disc_params:,} "
        f"| NO EMA | batch={cfg.batch_size} crop={cfg.crop_frames} "
        f"| globe_every={cfg.globe_every if cfg.e2e else 0} disc_every={cfg.disc_every if cfg.e2e else 1} "
        f"| RSS={get_rss_mb():.0f}MB",
        flush=True,
    )

    # Load eval models once (frozen)
    globe_ds = GlobeRefsDataset(cfg.globe_dir) if cfg.globe_dir.is_dir() else None
    globe_probs = (
        compute_f0_bucket_probs(globe_ds.lf0_means, globe_ds.train_idx)
        if (cfg.e2e and globe_ds is not None and len(globe_ds.train_idx) > 0)
        else None
    )
    ws_onnx = cfg.v04_dir / WESPEAKER_FILE
    if not ws_onnx.is_file():
        ws_onnx = cfg.globe_dir / WESPEAKER_FILE
    ws_pt = WeSpeakerResNet34PT(onnx_path=ws_onnx, orig_sr=FS, freeze=True) if ws_onnx.is_file() else None
    utmos = load_utmos_bf16()

    best_score = -1e9
    best_ev: dict[str, Any] = {}
    last_ev: dict[str, Any] = {}

    def _run_eval(cur_step: int) -> dict[str, Any]:
        nonlocal best_score, best_ev, last_ev
        ev_v04 = evaluate_v08_lr_v04_unseen(
            cloner=cloner,
            model=model,
            en_bundle=en_bundle,
            all_spk_to_clips=all_en_spk_to_clips,
            ws_pt=ws_pt,
            utmos=utmos,
            max_clips=cfg.v04_eval_clips,
        )
        if globe_ds is not None:
            ev_globe = evaluate_v08_lr_globe_unseen(
                cloner=cloner,
                model=model,
                globe_ds=globe_ds,
                en_bundle=en_bundle,
                ws_pt=ws_pt,
                utmos=utmos,
                max_speakers=cfg.globe_eval_speakers,
            )
            score = (
                0.35 * ev_v04["utmos"]
                + 0.35 * ev_globe["utmos"]
                + 0.60 * ev_v04["ws_cos"]
                + 0.80 * ev_globe["ws_cos"]
            )
        else:
            ev_globe = {"utmos": 0.0, "ws_cos": 0.0, "alk_cos": 0.0, "n_spks": 0}
            score = 0.50 * ev_v04["utmos"] + 1.00 * ev_v04["ws_cos"] - 0.05 * ev_v04["mcd"]

        rss_mb = round(get_rss_mb(), 1)
        ev = {
            "v04_unseen": ev_v04,
            "globe_unseen": ev_globe,
            "score": round(float(score), 4),
            "rss_mb": rss_mb,
        }
        last_ev = ev
        elapsed_tot = time.perf_counter() - t_start
        _save_v08_lr_ckpt(
            latest_ckpt,
            cloner,
            model,
            mas,
            disc,
            ev,
            cur_step,
            elapsed_tot,
            lang_names,
            opt_g=opt_g,
            opt_d=opt_d,
            stage=stage_name,
        )
        if score > best_score or not best_ckpt.is_file():
            best_score = score
            best_ev = ev
            _save_v08_lr_ckpt(
                best_ckpt,
                cloner,
                model,
                mas,
                disc,
                ev,
                cur_step,
                elapsed_tot,
                lang_names,
                opt_g=opt_g,
                opt_d=opt_d,
                stage=stage_name,
            )

        print(
            f"[v0.8-LR EVAL step {cur_step:06d}] "
            f"v04(ws={ev_v04['ws_cos']:.3f} alk={ev_v04['alk_cos']:.3f} "
            f"utmos={ev_v04['utmos']:.3f} mcd={ev_v04['mcd']:.2f} "
            f"hi_std={ev_v04['hi_std']:.3f} f0_std={ev_v04['f0_std']:.3f}) | "
            f"globe(ws={ev_globe['ws_cos']:.3f} alk={ev_globe['alk_cos']:.3f} utmos={ev_globe['utmos']:.3f}) | "
            f"score={score:.4f} | best={best_score:.4f} | RSS={rss_mb:.0f}MB",
            flush=True,
        )
        return ev

    if cfg.eval_at_start and not stop_requested:
        _run_eval(start_step)

    budget_sec = float(cfg.hours) * 3600.0
    fixed_steps = int(cfg.steps)
    total_steps_opt = (start_step + fixed_steps) if fixed_steps > 0 else None
    step = start_step
    local_steps = 0
    t_loop = time.perf_counter()

    acc_g = 0.0
    acc_d = 0.0
    acc_d_n = 0
    acc_l1 = 0.0
    acc_sharp = 0.0
    acc_bap = 0.0
    acc_f0 = 0.0
    acc_gan = 0.0
    acc_fm = 0.0
    acc_ws = 0.0
    acc_ws_n = 0
    acc_utmos = 0.0
    acc_utmos_n = 0
    acc_globe_n = 0
    acc_n = 0
    gc_every = 100 if cfg.e2e else 200

    try:
        while not stop_requested:
            elapsed_loop = time.perf_counter() - t_loop
            if fixed_steps > 0:
                if local_steps >= fixed_steps:
                    break
                time_prog = None
            else:
                if elapsed_loop >= budget_sec:
                    break
                time_prog = min(1.0, elapsed_loop / max(budget_sec, 1.0))

            step += 1
            local_steps += 1

            lr_g = _compute_lr_step(
                step=step,
                peak_lr=cfg.peak_lr,
                min_lr=cfg.min_lr,
                warmup_steps=cfg.warmup_steps,
                total_steps=total_steps_opt,
                time_progress=time_prog,
                full_decay=cfg.full_decay,
            )
            lr_d = _compute_lr_step(
                step=step,
                peak_lr=cfg.disc_lr,
                min_lr=cfg.min_lr,
                warmup_steps=cfg.warmup_steps,
                total_steps=total_steps_opt,
                time_progress=time_prog,
                full_decay=cfg.full_decay,
            )
            _set_opt_lr(opt_g, lr_g)
            _set_opt_lr(opt_d, lr_d)

            gan_ramp = min(1.0, float(step) / float(max(cfg.gan_ramp_steps, 1)))

            if cfg.e2e and (
                cfg.globe_every > 0
                and globe_ds is not None
                and globe_probs is not None
                and (step % cfg.globe_every == 0)
            ):
                # -------------------------------------------------------------
                # E2E GLOBE STEP (1/5): Noisy-ref WeSpeaker + Diff-UTMOS + F0
                # -------------------------------------------------------------
                gb = _sample_globe_balanced_batch(
                    globe_ds, globe_probs, cfg.batch_size, rng, min_sec=2.0, max_sec=6.0, aug_prob=cfg.ref_aug_prob
                )
                bs_cur = len(gb["spk_ids"])
                text_lang = str(rng.choice(lang_names, p=lang_probs))
                text_bundle = shards[text_lang]
                text_ds = text_bundle.ds
                text_cids = rng.choice(
                    text_ds.train_idx, size=bs_cur, replace=len(text_ds.train_idx) < bs_cur
                )
                fb = prepare_full_batch(
                    text_ds, text_cids, PAD_ID_V08, lf0_mean, lf0_std, mcep36_mean, mcep36_std, rng, noise_std=0.0  # type: ignore[arg-type]
                )
                lid_t = sample_lang_id_with_dropout(text_bundle.lang_id, bs_cur, rng, lang_dropout_p=cfg.lang_dropout_p)

                with torch.no_grad():
                    feats, raw_prosody = cloner.frontend(gb["ref_16k"])
                    cloner_out = cloner.cloner(feats, raw_prosody=raw_prosody)
                    enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = model.predictor.unpack_conditioning(
                        cloner_out.film_pack, prosody_stats=cloner_out.prosody_stats
                    )
                    enc, log_dur_p = model.predictor.encode_phonemes(
                        fb["ids"], enc_spk, lang_id=lid_t, p_mask=fb["p_mask"], dur_bias=dur_bias
                    )
                    exp_enc, pos_feats, f_mask = _build_predicted_crop_expansion(
                        enc, log_dur_p, fb["p_lens"], crop_f=cfg.crop_frames, rng=rng
                    )
                    lf0_p, v_log_p, mcep_p, bap_p, lat_p, h_dec = model.predictor.decode_frames(
                        exp_enc,
                        pos_feats,
                        dec_spk,
                        dec_film,
                        style_tokens=cloner_out.style_tokens,
                        lf0_bias=lf0_bias,
                        f_mask=f_mask,
                        style_dropout_p=0.0,
                        prosody_stats=cloner_out.prosody_stats,
                        center_z=False,
                    )
                    v_prob_p = torch.sigmoid(v_log_p)

                mcep_out, bap_out, lf0_out = model.refiner(
                    mcep_p, bap_p, lf0_p, v_prob_p, h_dec, dec_spk, f_mask=f_mask
                )
                wav_pred = model.vocoder(lf0_out, v_prob_p, mcep_out, bap_out, lat_p.detach(), voc_film.detach())

                opt_g.zero_grad(set_to_none=True)
                ref_std_tgt = torch.clamp(torch.abs(raw_prosody[:, 1]) * FRONTEND_LF0_STD, min=0.06, max=0.30)
                l_f0_dist = f0_distribution_match_loss(
                    lf0_out, v_prob_p, f_mask, gb["lf0_means"], ref_lf0_std=ref_std_tgt
                )
                loss_g = 1.5 * l_f0_dist
                if ws_pt is not None:
                    emb_pred = ws_pt(wav_pred)
                    ws_cos = F.cosine_similarity(emb_pred, gb["ws_embs"], dim=-1).mean()
                    loss_g = loss_g + 2.5 * (1.0 - ws_cos)
                    acc_ws += float(ws_cos.item())
                    acc_ws_n += 1
                if utmos is not None:
                    bi = int(rng.integers(0, bs_cur))
                    mos = forward_utmos_diff(utmos, wav_pred[bi : bi + 1], 16000)
                    loss_g = loss_g + 1.0 * F.relu(4.25 - mos)
                    acc_utmos += float(mos.item())
                    acc_utmos_n += 1

                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(g_trainable, 2.0)
                opt_g.step()

                acc_g += float(loss_g.item())
                acc_f0 += float(l_f0_dist.item())
                acc_globe_n += 1
                acc_n += 1

            elif cfg.e2e:
                # -------------------------------------------------------------
                # E2E STUDIO STEP (4/5): Refiner + Vocoder on 24 kHz Waveform
                # -------------------------------------------------------------
                assert criterion is not None
                lg_idx = int(rng.choice(len(lang_names), p=lang_probs))
                bundle = shards[lang_names[lg_idx]]
                ds = bundle.ds
                train_pool = ds.train_idx
                bs_cur = min(int(cfg.batch_size), len(train_pool))
                sample_p = getattr(ds, "balanced_probs", None)
                cids = rng.choice(
                    train_pool,
                    size=bs_cur,
                    replace=len(train_pool) < bs_cur,
                    p=sample_p,
                )

                fb = prepare_full_batch(
                    ds, cids, PAD_ID_V08, lf0_mean, lf0_std, mcep36_mean, mcep36_std, rng, noise_std=0.0  # type: ignore[arg-type]
                )
                ref_16k, _ref_cids = _sample_shard_ref_16k(
                    bundle, cids, rng, min_sec=2.0, max_sec=6.0, aug_prob=cfg.ref_aug_prob
                )
                lid_t = sample_lang_id_with_dropout(bundle.lang_id, bs_cur, rng, lang_dropout_p=cfg.lang_dropout_p)

                with torch.no_grad():
                    cloner_out = cloner(ref_16k)
                    enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = model.predictor.unpack_conditioning(
                        cloner_out.film_pack, prosody_stats=cloner_out.prosody_stats
                    )
                    enc, _log_dur_p = model.predictor.encode_phonemes(
                        fb["ids"], enc_spk, lang_id=lid_t, p_mask=fb["p_mask"], dur_bias=dur_bias
                    )
                    log_p = mas.log_prob_matrix(
                        enc, fb["ac_feats"], p_lens=fb["p_lens"], f_lens=fb["f_lens"], prior_weight=1.0
                    )
                    durs_list = mas.viterbi_mas(log_p, fb["p_lens"], fb["f_lens"])

                    cb = build_crop_tensors_v07(
                        ds,
                        bundle.mcep48_mm,
                        fb["clips"],
                        durs_list,
                        crop_f=cfg.crop_frames,
                        lf0_mean=lf0_mean,
                        rng=rng,  # type: ignore[arg-type]
                    )
                    b_idx = torch.arange(bs_cur).unsqueeze(1)
                    exp_enc = enc[b_idx, cb["p2f"], :]
                    lf0_p, v_log_p, mcep_p, bap_p, lat_p, h_dec = model.predictor.decode_frames(
                        exp_enc,
                        cb["pos"],
                        dec_spk,
                        dec_film,
                        style_tokens=cloner_out.style_tokens,
                        lf0_bias=lf0_bias,
                        f_mask=cb["f_mask"],
                        style_dropout_p=0.0,
                        prosody_stats=cloner_out.prosody_stats,
                        center_z=False,
                    )
                    v_prob_p = torch.sigmoid(v_log_p)
                    fm = cb["f_mask"]
                    vm_gt = (cb["v"] > 0.5).float() * fm

                # Trainable Refiner -> Vocoder (do NOT detach lf0_out)
                mcep_out, bap_out, lf0_out = model.refiner(
                    mcep_p, bap_p, lf0_p, v_prob_p, h_dec, dec_spk, f_mask=fm
                )
                wav_pred = model.vocoder(lf0_out, v_prob_p, mcep_out, bap_out, lat_p.detach(), voc_film.detach())
                wav_gt = cb["wav"]
                sc, mag, mel80, band, lm512_p, lm512_t, lm1024_p, lm1024_t = criterion(wav_pred, wav_gt)

                # --- 1. Waveform Discriminator Step (Hinge, every --disc-every steps) ---
                if cfg.disc_every > 0 and (step % cfg.disc_every == 0):
                    opt_d.zero_grad(set_to_none=True)
                    dr_o, _ = disc(wav_gt, lm512_t.detach(), lm1024_t.detach())
                    df_o, _ = disc(wav_pred.detach(), lm512_p.detach(), lm1024_p.detach())
                    loss_d = hinge_disc_loss(dr_o, df_o)
                    loss_d.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
                    opt_d.step()
                    acc_d += float(loss_d.item())
                    acc_d_n += 1

                # --- 2. Generator (Refiner + Vocoder) Step ---
                opt_g.zero_grad(set_to_none=True)
                for p in disc.parameters():
                    p.requires_grad_(False)
                with torch.no_grad():
                    _, r_feats = disc(wav_gt, lm512_t.detach(), lm1024_t.detach())
                f_outs, f_feats = disc(wav_pred, lm512_p, lm1024_p)
                for p in disc.parameters():
                    p.requires_grad_(True)

                l_stft = sc + mag + 2.0 * mel80 + 0.5 * band
                l_adv = hinge_gen_loss(f_outs)
                l_fm = sum(F.l1_loss(ff, rf.detach()) for ff, rf in zip(f_feats, r_feats)) / float(
                    max(len(f_feats), 1)
                )

                l_sharp = mcep_sharpness_loss(mcep_out, cb["mcep"], fm)
                l_bap_hi = bap_hiband_loss(bap_out, cb["bap"], fm)
                l_f0 = delta_f0_and_std_loss(lf0_out, cb["lf0"], vm_gt)

                loss_g = (
                    l_stft
                    + gan_ramp * (0.5 * l_adv + 1.4 * l_fm)
                    + 0.4 * l_sharp
                    + 0.5 * l_bap_hi
                    + 0.4 * l_f0
                )
                if ws_pt is not None:
                    emb_pred = ws_pt(wav_pred)
                    with torch.no_grad():
                        emb_gt = ws_pt(wav_gt)
                    ws_cos = F.cosine_similarity(emb_pred, emb_gt, dim=-1).mean()
                    loss_g = loss_g + 1.5 * (1.0 - ws_cos)
                    acc_ws += float(ws_cos.item())
                    acc_ws_n += 1
                if utmos is not None and (step % 2 == 0):
                    bi = int(rng.integers(0, bs_cur))
                    mos = forward_utmos_diff(utmos, wav_pred[bi : bi + 1], 16000)
                    loss_g = loss_g + 0.6 * F.relu(4.30 - mos)
                    acc_utmos += float(mos.item())
                    acc_utmos_n += 1

                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(g_trainable, 2.0)
                opt_g.step()

                acc_g += float(loss_g.item())
                acc_l1 += float(l_stft.item())
                acc_sharp += float(l_sharp.item())
                acc_bap += float(l_bap_hi.item())
                acc_f0 += float(l_f0.item())
                acc_gan += float(l_adv.item())
                acc_fm += float(l_fm.item())
                acc_n += 1

            else:
                # -------------------------------------------------------------
                # OFFLINE 40 Hz LATENT GAN STEP (Default backward-compat mode)
                # -------------------------------------------------------------
                lg_idx = int(rng.choice(len(lang_names), p=lang_probs))
                bundle = shards[lang_names[lg_idx]]
                ds = bundle.ds
                train_pool = ds.train_idx
                bs_cur = min(int(cfg.batch_size), len(train_pool))
                cids = rng.choice(train_pool, size=bs_cur, replace=False)

                fb = prepare_full_batch(
                    ds, cids, PAD_ID_V08, lf0_mean, lf0_std, mcep36_mean, mcep36_std, rng, noise_std=0.0  # type: ignore[arg-type]
                )
                ref_16k, _ref_cids = _sample_shard_ref_16k(
                    bundle, cids, rng, min_sec=2.0, max_sec=6.0, aug_prob=cfg.ref_aug_prob
                )
                lid_t = sample_lang_id_with_dropout(bundle.lang_id, bs_cur, rng, lang_dropout_p=cfg.lang_dropout_p)

                # Frozen forward pass: Cloner -> Encoder -> MAS -> Fast 40 Hz Crop -> Decoder
                with torch.no_grad():
                    cloner_out = cloner(ref_16k)
                    enc_spk, dec_spk, dec_film, _voc_film, lf0_bias, dur_bias = model.predictor.unpack_conditioning(
                        cloner_out.film_pack, prosody_stats=cloner_out.prosody_stats
                    )
                    enc, _log_dur_p = model.predictor.encode_phonemes(
                        fb["ids"], enc_spk, lang_id=lid_t, p_mask=fb["p_mask"], dur_bias=dur_bias
                    )
                    log_p = mas.log_prob_matrix(
                        enc, fb["ac_feats"], p_lens=fb["p_lens"], f_lens=fb["f_lens"], prior_weight=1.0
                    )
                    durs_list = mas.viterbi_mas(log_p, fb["p_lens"], fb["f_lens"])

                    cb = build_crop_tensors_lr(
                        ds,
                        bundle.mcep48_mm,
                        fb["clips"],
                        durs_list,
                        crop_f=cfg.crop_frames,
                        lf0_mean=lf0_mean,
                        rng=rng,
                    )
                    b_idx = torch.arange(bs_cur).unsqueeze(1)
                    exp_enc = enc[b_idx, cb["p2f"], :]
                    lf0_p, v_log_p, mcep_p, bap_p, _lat_p, h_dec = model.predictor.decode_frames(
                        exp_enc,
                        cb["pos"],
                        dec_spk,
                        dec_film,
                        style_tokens=cloner_out.style_tokens,
                        lf0_bias=lf0_bias,
                        f_mask=cb["f_mask"],
                        style_dropout_p=0.0,
                        prosody_stats=cloner_out.prosody_stats,
                        center_z=False,
                    )
                    v_prob_p = torch.sigmoid(v_log_p)
                    fm = cb["f_mask"]
                    v_gt = cb["v"]
                    v_mask_gt = v_gt > 0.5

                    # CRITICAL: clean unvoiced lf0_gt with lf0_p so zero -11σ spikes enter norm space
                    lf0_gt_clean = torch.where(v_mask_gt, cb["lf0"], lf0_p)
                    x_gt_norm = model.refiner.normalize(model.refiner.pack_latent(cb["mcep"], cb["bap"], lf0_gt_clean))
                    x_pred_norm = model.refiner.normalize(model.refiner.pack_latent(mcep_p, bap_p, lf0_p))

                # --- Refiner Forward ---
                x_out_norm = model.refiner.forward_norm(x_pred_norm, h_dec, dec_spk, v_prob_p, f_mask=fm)

                # Match unvoiced lf0 identically between real and fake before LatentMSD
                lf0_out_disc = torch.where(v_mask_gt, x_out_norm[..., 53], x_pred_norm[..., 53])
                x_out_for_disc = torch.cat([x_out_norm[..., :53], lf0_out_disc.unsqueeze(-1)], dim=-1)

                # --- 1. Discriminator Step ---
                opt_d.zero_grad(set_to_none=True)
                real_logits_d, _ = disc(x_gt_norm, v_prob_p, f_mask=fm)
                fake_logits_d, _ = disc(x_out_for_disc.detach(), v_prob_p, f_mask=fm)
                loss_d = hinge_disc_loss(real_logits_d, fake_logits_d)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                opt_d.step()

                # --- 2. Generator (Refiner) Step ---
                opt_g.zero_grad(set_to_none=True)
                for p in disc.parameters():
                    p.requires_grad_(False)
                with torch.no_grad():
                    _, real_feats_g = disc(x_gt_norm, v_prob_p, f_mask=fm)
                fake_logits_g, fake_feats_g = disc(x_out_for_disc, v_prob_p, f_mask=fm)
                for p in disc.parameters():
                    p.requires_grad_(True)

                l_l1 = masked_latent_l1_loss(x_out_norm, x_gt_norm, v_gt, fm)

                x_out_denorm = model.refiner.denormalize(x_out_norm)
                mcep_out, bap_out, lf0_out = model.refiner.unpack_latent(x_out_denorm)

                l_sharp = mcep_sharpness_loss(mcep_out, cb["mcep"], fm)
                l_bap_hi = bap_hiband_loss(bap_out, cb["bap"], fm)
                vm_gt = v_mask_gt.float() * fm
                l_f0 = delta_f0_and_std_loss(lf0_out, cb["lf0"], vm_gt)

                l_gan_g = hinge_gen_loss(fake_logits_g)
                l_fm = feature_matching_loss(real_feats_g, fake_feats_g)

                loss_g = (
                    0.5 * l_l1
                    + 0.6 * l_sharp
                    + 0.8 * l_bap_hi
                    + 0.5 * l_f0
                    + gan_ramp * (0.5 * l_gan_g + 2.0 * l_fm)
                )
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(model.refiner.parameters(), 1.0)
                opt_g.step()

                acc_g += float(loss_g.item())
                acc_d += float(loss_d.item())
                acc_d_n += 1
                acc_l1 += float(l_l1.item())
                acc_sharp += float(l_sharp.item())
                acc_bap += float(l_bap_hi.item())
                acc_f0 += float(l_f0.item())
                acc_gan += float(l_gan_g.item())
                acc_fm += float(l_fm.item())
                acc_n += 1

            if step % max(cfg.log_every, 1) == 0:
                sps = float(local_steps) / max(time.perf_counter() - t_loop, 1e-6)
                inv = 1.0 / float(max(acc_n, 1))
                inv_d = 1.0 / float(max(acc_d_n, 1))
                if cfg.e2e:
                    inv_st = 1.0 / float(max(acc_n - acc_globe_n, 1))
                    ws_s = f"{acc_ws / max(acc_ws_n, 1):.3f}" if acc_ws_n > 0 else "n/a"
                    mos_s = f"{acc_utmos / max(acc_utmos_n, 1):.2f}" if acc_utmos_n > 0 else "n/a"
                    print(
                        f"[v0.8-LR-E2E step {step:06d}] "
                        f"g={acc_g * inv:.3f} d={acc_d * inv_d:.3f} "
                        f"stft={acc_l1 * inv_st:.3f} sharp={acc_sharp * inv_st:.3f} "
                        f"bap={acc_bap * inv_st:.3f} f0={acc_f0 * inv:.3f} "
                        f"gan={acc_gan * inv_st:.3f} fm={acc_fm * inv_st:.3f} "
                        f"ws={ws_s} mos={mos_s} glb={acc_globe_n} "
                        f"ramp={gan_ramp:.2f} lr={lr_g:.1e} {sps:.2f}it/s RSS={get_rss_mb():.0f}MB",
                        flush=True,
                    )
                else:
                    print(
                        f"[v0.8-LR step {step:06d}] "
                        f"g={acc_g * inv:.3f} d={acc_d * inv_d:.3f} "
                        f"l1={acc_l1 * inv:.3f} sharp={acc_sharp * inv:.3f} "
                        f"bap={acc_bap * inv:.3f} f0={acc_f0 * inv:.3f} "
                        f"gan={acc_gan * inv:.3f} fm={acc_fm * inv:.3f} "
                        f"ramp={gan_ramp:.2f} lr={lr_g:.1e} {sps:.2f}it/s RSS={get_rss_mb():.0f}MB",
                        flush=True,
                    )
                acc_g = acc_d = acc_l1 = acc_sharp = acc_bap = acc_f0 = acc_gan = acc_fm = 0.0
                acc_ws = acc_utmos = 0.0
                acc_d_n = acc_ws_n = acc_utmos_n = acc_globe_n = acc_n = 0

            if step % gc_every == 0:
                gc.collect()
                trim_memory()

            if cfg.eval_every > 0 and step % cfg.eval_every == 0:
                _run_eval(step)

        # Final eval + save on clean exit or signal
        if not stop_requested and (cfg.eval_every <= 0 or step % cfg.eval_every != 0):
            _run_eval(step)
        else:
            _save_v08_lr_ckpt(
                latest_ckpt,
                cloner,
                model,
                mas,
                disc,
                last_ev,
                step,
                time.perf_counter() - t_start,
                lang_names,
                opt_g=opt_g,
                opt_d=opt_d,
                stage=stage_name,
            )
    finally:
        for b in shards.values():
            if hasattr(b.ds, "close"):
                b.ds.close()
        if globe_ds is not None and hasattr(globe_ds, "close"):
            globe_ds.close()
        gc.collect()
        trim_memory()

    return {
        "step": step,
        "best_score": round(float(best_score), 4) if best_score > -1e8 else 0.0,
        "best_eval": best_ev,
        "last_eval": last_ev,
    }


# ---------------------------------------------------------------------------
# 8. CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Chotu TTS v0.8-LR 40 Hz 1-Step Latent GAN Refiner Trainer (No EMA).")
    ap.add_argument("--init-v08", type=Path, default=None, help="Path to v0.8 checkpoint (e.g. v08_joint_best.pt)")
    ap.add_argument("--resume", type=Path, default=None, help="Path to existing v0.8-LR checkpoint to resume")
    ap.add_argument("--v04-dir", type=Path, default=Path("/root/tiny_dsp_tts/data/v04_data"))
    ap.add_argument("--mcep48-dir", type=Path, default=Path("/root/tiny_dsp_tts/data/v07_mcep48"))
    ap.add_argument("--tier2-dir", type=Path, default=Path("/root/tiny_dsp_tts/data/v08_tier2"))
    ap.add_argument("--globe-dir", type=Path, default=Path("/root/tiny_dsp_tts/data/globe_refs_10k"))
    ap.add_argument("--out-dir", type=Path, default=Path("/root/tiny_dsp_tts/checkpoints/v08_lr"))
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--steps", type=int, default=0, help="Fixed steps override (0 = use --hours budget)")
    ap.add_argument("--batch-size", type=int, default=None, help="Batch size (default: 2 for --e2e, 4 for offline)")
    ap.add_argument("--crop-frames", type=int, default=96)
    ap.add_argument("--peak-lr", type=float, default=2e-4)
    ap.add_argument("--disc-lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument(
        "--gan-ramp-steps", type=int, default=None, help="GAN ramp steps (default: 200 for --e2e, 500 for offline)"
    )
    ap.add_argument("--full-decay", action="store_true")
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--eval-at-start", action="store_true")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--norm-samples", type=int, default=500)
    ap.add_argument("--lang-temp-alpha", type=float, default=0.65)
    ap.add_argument("--lang-dropout-p", type=float, default=0.35)
    ap.add_argument("--ref-aug-prob", type=float, default=0.25)
    ap.add_argument("--v04-eval-clips", type=int, default=8)
    ap.add_argument("--globe-eval-speakers", type=int, default=30)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--e2e",
        action="store_true",
        help="Enable end-to-end refiner (1.0x LR) + vocoder (0.5x LR) training on 24 kHz audio (No EMA, no wav_L1)",
    )
    ap.add_argument("--globe-every", type=int, default=5, help="Run GLOBE step every N steps in --e2e mode (default 5)")
    ap.add_argument(
        "--disc-every", type=int, default=2, help="Update waveform discriminator every N studio steps in --e2e mode"
    )
    args = ap.parse_args(argv)

    batch_size = args.batch_size if args.batch_size is not None else (2 if args.e2e else 4)
    gan_ramp_steps = args.gan_ramp_steps if args.gan_ramp_steps is not None else (200 if args.e2e else 500)

    train_v08_lr(
        V08LRTrainConfig(
            init_v08=args.init_v08,
            resume=args.resume,
            v04_dir=args.v04_dir,
            mcep48_dir=args.mcep48_dir,
            tier2_dir=args.tier2_dir,
            globe_dir=args.globe_dir,
            out_dir=args.out_dir,
            hours=args.hours,
            steps=args.steps,
            batch_size=batch_size,
            crop_frames=args.crop_frames,
            peak_lr=args.peak_lr,
            disc_lr=args.disc_lr,
            min_lr=args.min_lr,
            warmup_steps=args.warmup_steps,
            gan_ramp_steps=gan_ramp_steps,
            full_decay=args.full_decay,
            eval_every=args.eval_every,
            eval_at_start=args.eval_at_start,
            log_every=args.log_every,
            norm_samples=args.norm_samples,
            lang_temp_alpha=args.lang_temp_alpha,
            lang_dropout_p=args.lang_dropout_p,
            ref_aug_prob=args.ref_aug_prob,
            v04_eval_clips=args.v04_eval_clips,
            globe_eval_speakers=args.globe_eval_speakers,
            threads=args.threads,
            seed=args.seed,
            e2e=args.e2e,
            globe_every=args.globe_every,
            disc_every=args.disc_every,
        )
    )


if __name__ == "__main__":
    main()


__all__ = [
    "V08LRTrainConfig",
    "compute_latent_norm_stats",
    "build_crop_tensors_lr",
    "LatentMSD",
    "hinge_disc_loss",
    "hinge_gen_loss",
    "feature_matching_loss",
    "masked_latent_l1_loss",
    "mcep_sharpness_loss",
    "bap_hiband_loss",
    "evaluate_v08_lr_v04_unseen",
    "evaluate_v08_lr_globe_unseen",
    "train_v08_lr",
    "main",
    "ChotuLatentRefiner",
]
