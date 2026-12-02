"""Chotu TTS v0.7 3-Stage Curriculum Trainer (True AdaLN, DirectPitchHead, 48-MCEP, StyleExtractor).

3-Stage Curriculum (`--stage {1,2,3,all}`):
  - Stage 1 (Filter + AdaLN Align; Cloner frozen, no Alkove/WeSpeaker loaded):
      Warmstarts from v0.6 via `load_v06_into_v07` + `load_v06_cloner_into_v07`, sets 48-MCEP
      normalization stats from `mcep48_stats.json`, trains TTS on `v04_data` paired GT with
      weighted 48-MCEP L1 (`1.5x` on dims `36..47`), Multi-Res STFT, 5-BAP L1, Frame F0 L1 (`w=2.0`),
      and Diff-UTMOS (`w=0.8`). Peak LR `3e-4` (new/woken `1.0x`, backbone `0.25x`).
  - Stage 2 (Cloner + StyleExtractor Pre-Align; TTS frozen, no UTMOS loaded):
      Trains `ReDimCAMClonerV07` on `v04_data + globe_refs_4k` (with F0-bucket balanced sampling)
      using Alkove/WeSpeaker cosine distillation, 64-Neg MoCo Queue InfoNCE (`tau=0.07`, `w=1.0`),
      `dec_spk_dispersion_loss (w=0.5)`, and Style-Token Orthogonality (`w=0.1`). Peak LR `3e-4`.
  - Stage 3 (Full Joint End-to-End Cloning; both unfrozen):
      Alternating 50% `v04_data` paired + 50% `globe_refs_4k` cross-text with `style_dropout_p=0.15`,
      Mean-F0 + Std-F0 Distribution Match (`w=2.5`), Wav Speaker Cosine (`w=3.5`), 64-Neg MoCo
      Queue InfoNCE (`w=1.0`), `dec_spk_dispersion_loss (w=0.5)`, Style-Token Orthogonality (`w=0.1`),
      weighted 48-MCEP L1 (`1.5x` on `36..47`), Multi-Res STFT, and Diff-UTMOS (`w=0.8`) on BOTH
      even & odd steps. Peak LR `1.5e-4` (backbone `3.75e-5`).

Strictly NO EMA, NO mid-training fork/export subprocesses, zero-RAM `mmap_mode="r"` for `mcep48.npy`,
`trim_memory()` every 200 steps, and clean SIGTERM/SIGINT checkpointing.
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
import json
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

from chotu_tts.core.aligner import MASAligner
from chotu_tts.core.dsp import compute_mcd_and_sc
from chotu_tts.core.wespeaker import WESPEAKER_FILE, WeSpeakerResNet34PT
from chotu_tts.models.v07 import (
    N_MCEP_V07,
    ChotuV07Config,
    ChotuV07Model,
    load_v06_into_v07,
)
from chotu_tts.train.data import (
    FS,
    HOP,
    N_BAP,
    N_MCEP,
    V04Dataset,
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
    _compute_speaker_lf0_means,
    _load_alkove_embs,
    _resample_24k_to_16k_torch,
)
from chotu_tts.v06.train_v06_sim import (
    GlobeRefsDataset,
    _build_predicted_crop_expansion,
    dec_spk_dispersion_loss,
)
from chotu_tts.v07.cloner import (
    EndToEndReDimCAMClonerV07,
    load_v06_cloner_into_v07,
)

NEW_MODULE_PATTERNS: tuple[str, ...] = (
    "style_extractor",
    "style_xattn",
    "direct_pitch_head",
    "out_head",
    "vocoder",
    "prosody_head",
)


@dataclass
class V07TrainConfig:
    """Configuration for the Chotu TTS v0.7 3-stage curriculum trainer."""

    stage: str = "all"
    warmstart: Path | None = None
    resume: Path | None = None
    data_dir: Path = Path("data/v04_data")
    mcep48_dir: Path = Path("data/v07_mcep48")
    globe_dir: Path = Path("data/globe_refs_4k")
    out_dir: Path = Path("checkpoints/v07")
    stage1_hours: float = 1.5
    stage2_hours: float = 1.0
    stage3_hours: float = 4.0
    stage1_steps: int = 0
    stage2_steps: int = 0
    stage3_steps: int = 0
    batch_size: int = 4
    crop_frames: int = 64
    min_crop_sec: float = 2.0
    max_crop_sec: float = 6.0
    eval_every: int = 1000
    style_dropout_p: float = 0.15
    ref_aug_prob: float = 0.30
    moco_queue_size: int = 64
    moco_temp: float = 0.07
    utmos_floor: float = 4.3
    threads: int = 2
    seed: int = 42


# ---------------------------------------------------------------------------
# Schedule, Parameter Groups & Data Helpers
# ---------------------------------------------------------------------------


def compute_wsd_lr(
    step: int,
    base_lr: float,
    min_lr: float = 1e-5,
    warmup_steps: int = 300,
    total_steps: int | None = None,
    time_progress: float | None = None,
) -> float:
    """Warmup-Stable-Decay (WSD) LR schedule: linear warmup -> flat plateau -> final 20% cosine decay."""
    if total_steps is not None and total_steps > 0:
        eff_warmup = (
            max(1, min(warmup_steps, int(round(0.1 * total_steps))))
            if total_steps < 1000
            else warmup_steps
        )
        if step <= eff_warmup:
            return base_lr * (float(step) / float(max(eff_warmup, 1)))
        decay_start = int(0.8 * total_steps)
        if step <= decay_start:
            return base_lr
        decay_span = max(total_steps - decay_start, 1)
        prog = min(1.0, max(0.0, float(step - decay_start) / float(decay_span)))
        floor = min(min_lr, base_lr)
        return floor + 0.5 * (base_lr - floor) * (1.0 + math.cos(math.pi * prog))

    # Wall-clock time-budget mode
    if step <= warmup_steps:
        return base_lr * (float(step) / float(max(warmup_steps, 1)))
    t_prog = 0.0 if time_progress is None else min(1.0, max(0.0, float(time_progress)))
    if t_prog <= 0.8:
        return base_lr
    prog = min(1.0, max(0.0, (t_prog - 0.8) / 0.2))
    floor = min(min_lr, base_lr)
    return floor + 0.5 * (base_lr - floor) * (1.0 + math.cos(math.pi * prog))


def build_v07_param_groups(
    cloner: EndToEndReDimCAMClonerV07,
    model: ChotuV07Model,
    peak_lr: float,
    backbone_mult: float = 0.25,
) -> list[dict[str, Any]]:
    """Build 2 differential LR groups: new/woken modules (`1.0x`) vs pretrained backbone (`0.25x`)."""
    new_params: list[nn.Parameter] = []
    backbone_params: list[nn.Parameter] = []

    named_sources = [
        ("cloner", cloner.cloner.named_parameters()),
        ("predictor", model.predictor.named_parameters()),
        ("vocoder", model.vocoder.named_parameters()),
    ]
    for prefix, params in named_sources:
        for name, p in params:
            if not p.requires_grad:
                continue
            full_name = f"{prefix}.{name}"
            if any(pat in full_name for pat in NEW_MODULE_PATTERNS):
                new_params.append(p)
            else:
                backbone_params.append(p)

    groups: list[dict[str, Any]] = []
    if new_params:
        groups.append({"params": new_params, "lr": peak_lr, "lr_mult": 1.0, "group_name": "new_woken"})
    if backbone_params:
        groups.append(
            {
                "params": backbone_params,
                "lr": peak_lr * backbone_mult,
                "lr_mult": backbone_mult,
                "group_name": "backbone",
            }
        )
    return groups


def compute_f0_bucket_probs(lf0_means: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute F0-bucket balanced sampling probabilities over `indices` (<115 Hz, 115-200 Hz, >200 Hz)."""
    n = len(indices)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    f0_hz = np.exp(np.asarray(lf0_means[indices], dtype=np.float64))
    buckets = np.zeros(n, dtype=np.int32)
    buckets[(f0_hz >= 115.0) & (f0_hz <= 200.0)] = 1
    buckets[f0_hz > 200.0] = 2

    weights = np.zeros(n, dtype=np.float64)
    active_buckets = [b for b in (0, 1, 2) if int(np.sum(buckets == b)) > 0]
    for b in active_buckets:
        mask = buckets == b
        cnt = int(np.sum(mask))
        weights[mask] = (1.0 / float(len(active_buckets))) / float(cnt)
    total = float(weights.sum())
    if total <= 0.0:
        return np.full(n, 1.0 / float(n), dtype=np.float64)
    return weights / total


def augment_ref_audio_v07(
    wav_16k: torch.Tensor,
    rng: np.random.Generator,
    aug_prob: float = 0.30,
    sr: int = CLONER_SR,
) -> torch.Tensor:
    """30% Ref-Clip Augmentation (Cloner input ONLY): RMS gain, ±4 dB EQ tilt, lead/tail silence, 20-35 dB SNR noise."""
    bsz, n_samples = wav_16k.shape
    out = wav_16k.clone()
    for bi in range(bsz):
        if float(rng.random()) >= aug_prob:
            continue
        x = out[bi]

        # 1) Random RMS gain in [0.03, 0.18]
        cur_rms = float(torch.sqrt(torch.mean(x * x) + 1e-10).item())
        target_rms = float(rng.uniform(0.03, 0.18))
        if cur_rms > 1e-5:
            x = x * (target_rms / cur_rms)

        # 2) Random 1st-order shelf EQ tilt (±4 dB)
        tilt_db = float(rng.uniform(-4.0, 4.0))
        alpha = float(np.clip(tilt_db / 12.0, -0.38, 0.38))
        shifted = torch.cat([x[:1], x[:-1]], dim=0)
        x = x - alpha * shifted
        # Re-normalize RMS after tilt
        post_rms = float(torch.sqrt(torch.mean(x * x) + 1e-10).item())
        if post_rms > 1e-5:
            x = x * (target_rms / post_rms)

        # 3) Random 0.2-0.8s lead/tail silence (preserving tensor length n_samples)
        lead_s = int(rng.uniform(0.2, 0.8) * sr)
        tail_s = int(rng.uniform(0.2, 0.8) * sr)
        max_sil = max(0, n_samples // 4)
        lead_s = min(lead_s, max_sil)
        tail_s = min(tail_s, max_sil)
        if lead_s > 0:
            x = torch.cat([torch.zeros(lead_s, dtype=x.dtype, device=x.device), x[:-lead_s]], dim=0)
        if tail_s > 0:
            x = torch.cat([x[tail_s:], torch.zeros(tail_s, dtype=x.dtype, device=x.device)], dim=0)

        # 4) Light additive noise at 20-35 dB SNR
        snr_db = float(rng.uniform(20.0, 35.0))
        sig_rms = float(torch.sqrt(torch.mean(x * x) + 1e-10).item())
        noise_rms = sig_rms * (10.0 ** (-snr_db / 20.0))
        noise = torch.from_numpy(rng.standard_normal(n_samples).astype(np.float32)).to(x.device) * noise_rms
        x = x + noise

        out[bi] = torch.clamp(x, -0.98, 0.98)
    return out


# ---------------------------------------------------------------------------
# v0.7 Losses: MoCo-64 Queue InfoNCE, Style Orthogonality, 48-MCEP L1, F0 Match
# ---------------------------------------------------------------------------


class MoCoQueueInfoNCE(nn.Module):
    """64-negative ring-buffer MoCo InfoNCE loss with same-speaker masking."""

    def __init__(self, dim: int, queue_size: int = 64, temperature: float = 0.07) -> None:
        super().__init__()
        self.dim = int(dim)
        self.queue_size = int(queue_size)
        self.temperature = float(temperature)
        self.register_buffer("queue", torch.zeros(self.queue_size, self.dim, dtype=torch.float32))
        self.register_buffer("queue_spk", torch.full((self.queue_size,), -1, dtype=torch.long))
        self.ptr: int = 0

    @torch.no_grad()
    def enqueue(self, keys: torch.Tensor, spk_ids: torch.Tensor) -> None:
        k = F.normalize(keys.detach(), p=2, dim=-1)
        s = spk_ids.detach().to(dtype=torch.long, device=self.queue_spk.device)
        bsz = k.shape[0]
        if bsz == 0:
            return
        for i in range(bsz):
            self.queue[self.ptr].copy_(k[i])
            self.queue_spk[self.ptr] = s[i]
            self.ptr = (self.ptr + 1) % self.queue_size

    def forward(
        self,
        query: torch.Tensor,
        pos_key: torch.Tensor,
        spk_ids: torch.Tensor | Sequence[int] | np.ndarray,
    ) -> torch.Tensor:
        bsz = query.shape[0]
        if bsz == 0:
            return query.sum() * 0.0

        device = query.device
        tau = max(self.temperature, 1e-6)
        q = F.normalize(query, p=2, dim=-1)
        k = F.normalize(pos_key.detach(), p=2, dim=-1)
        sids = torch.as_tensor(spk_ids, device=device, dtype=torch.long)

        # Positive logits [B, 1]
        pos_logits = (q * k).sum(dim=-1, keepdim=True) / tau

        # In-batch negative logits [B, B] (mask diagonal + same-speaker)
        in_batch = (q @ k.T) / tau
        same_batch = sids.unsqueeze(1) == sids.unsqueeze(0)
        in_batch = in_batch.masked_fill(same_batch, -1e9)

        # Queue negative logits [B, K] (mask uninitialized + same-speaker)
        # Clone snapshot before enqueue so in-place ring-buffer update never invalidates autograd
        q_bank = self.queue.detach().clone().to(device=device)
        q_spks = self.queue_spk.detach().clone().to(device=device)
        neg_logits = (q @ q_bank.T) / tau
        invalid_q = (q_spks < 0).unsqueeze(0) | (sids.unsqueeze(1) == q_spks.unsqueeze(0))
        neg_logits = neg_logits.masked_fill(invalid_q, -1e9)

        logits = torch.cat([pos_logits, in_batch, neg_logits], dim=-1)
        labels = torch.zeros(bsz, device=device, dtype=torch.long)
        loss = F.cross_entropy(logits, labels)

        self.enqueue(k, sids)
        return loss


def style_token_orthogonality_loss(style_tokens: torch.Tensor) -> torch.Tensor:
    """`||S S^T - I||_F` on L2-normalized `style_tokens [B, 8, D]` to prevent token collapse."""
    s_norm = F.normalize(style_tokens, p=2, dim=-1, eps=1e-6)
    gram = torch.bmm(s_norm, s_norm.transpose(1, 2))
    eye = torch.eye(s_norm.shape[1], device=s_norm.device, dtype=s_norm.dtype).unsqueeze(0)
    diff = gram - eye
    return torch.sqrt((diff * diff).sum(dim=(1, 2)) + 1e-8).mean()


def mcep48_l1_loss(
    mcep_pred: torch.Tensor,
    mcep_gt: torch.Tensor,
    f_mask: torch.Tensor,
    hi_weight: float = 1.5,
) -> torch.Tensor:
    """Weighted 48-MCEP L1 loss giving `1.5x` weight to high-order formant dims `36..47`."""
    n_dim = mcep_pred.shape[-1]
    w = torch.ones(n_dim, device=mcep_pred.device, dtype=mcep_pred.dtype)
    if n_dim > N_MCEP:
        w[N_MCEP:] = float(hi_weight)
    fm3 = f_mask.unsqueeze(-1)
    denom = (f_mask.sum().clamp(min=1.0)) * float(w.sum().item())
    return (torch.abs(mcep_pred - mcep_gt) * w.view(1, 1, -1) * fm3).sum() / denom


def f0_distribution_match_loss(
    lf0_pred: torch.Tensor,
    v_prob: torch.Tensor,
    f_mask: torch.Tensor,
    ref_lf0_mean: torch.Tensor,
    ref_lf0_std: torch.Tensor | None = None,
) -> torch.Tensor:
    """Match voiced log-F0 mean and std of predicted utterance to reference speaker statistics."""
    voi_w = v_prob.detach() * f_mask
    w_sum = voi_w.sum(dim=1).clamp(min=1.0)
    pred_mean = (lf0_pred * voi_w).sum(dim=1) / w_sum
    loss = F.l1_loss(pred_mean, ref_lf0_mean)
    if ref_lf0_std is not None:
        pred_var = (((lf0_pred - pred_mean.unsqueeze(1)) ** 2) * voi_w).sum(dim=1) / w_sum
        pred_std = torch.sqrt(pred_var + 1e-6)
        loss = loss + F.l1_loss(pred_std, ref_lf0_std)
    return loss


# ---------------------------------------------------------------------------
# Dataset Helpers (48-MCEP mmap + F0-balanced GLOBE sampling)
# ---------------------------------------------------------------------------


def load_mcep48_mmap_and_stats(mcep48_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Open `mcep48.npy` with zero-RAM `mmap_mode='r'` and load `mcep48_stats.json`."""
    mcep_path = mcep48_dir / "mcep48.npy"
    stats_path = mcep48_dir / "mcep48_stats.json"
    if not mcep_path.is_file():
        raise FileNotFoundError(f"mcep48.npy not found at {mcep_path}; run extract_mcep48.py first.")
    if not stats_path.is_file():
        raise FileNotFoundError(f"mcep48_stats.json not found at {stats_path}")
    mcep48_mm = np.load(mcep_path, mmap_mode="r")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    mean48 = np.asarray(stats["mean"], dtype=np.float32)
    std48 = np.asarray(stats["std"], dtype=np.float32)
    return mcep48_mm, mean48, std48


def build_crop_tensors_v07(
    ds: V04Dataset,
    mcep48_mm: np.ndarray,
    clips: list[dict[str, Any]],
    durs_list: list[np.ndarray],
    crop_f: int,
    lf0_mean: float,
    rng: np.random.Generator,
) -> dict[str, torch.Tensor]:
    """Slice random `crop_f` frames with 48-MCEP from memmap + aligned 24 kHz OGG audio."""
    bsz = len(clips)
    p2f = torch.zeros((bsz, crop_f), dtype=torch.long)
    pos = torch.zeros((bsz, crop_f, 6), dtype=torch.float32)
    f_mask = torch.zeros((bsz, crop_f), dtype=torch.float32)
    lf0 = torch.full((bsz, crop_f), lf0_mean, dtype=torch.float32)
    voi = torch.zeros((bsz, crop_f), dtype=torch.float32)
    mcep48 = torch.zeros((bsz, crop_f, N_MCEP_V07), dtype=torch.float32)
    bap = torch.ones((bsz, crop_f, N_BAP), dtype=torch.float32)
    wav = torch.zeros((bsz, crop_f * HOP), dtype=torch.float32)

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
        pcm = ds.read_pcm_slice(c["a_off"], c["a_len"], s * HOP, crop_f * HOP)
        wav[bi] = torch.from_numpy(pcm)

    return {
        "p2f": p2f,
        "pos": pos,
        "f_mask": f_mask,
        "lf0": lf0,
        "v": voi,
        "mcep": mcep48,
        "bap": bap,
        "wav": wav,
    }


def _sample_v04_ref_16k(
    ds: V04Dataset,
    target_cids: np.ndarray,
    spk_to_clips: dict[int, list[int]],
    rng: np.random.Generator,
    min_sec: float = 2.0,
    max_sec: float = 6.0,
    aug_prob: float = 0.30,
) -> tuple[torch.Tensor, list[int]]:
    crop_24k = int(rng.integers(int(min_sec * FS), int(max_sec * FS) + 1))
    bsz = len(target_cids)
    wavs_24k = torch.zeros((bsz, crop_24k), dtype=torch.float32)
    ref_cids: list[int] = []
    for bi, ci in enumerate(target_cids):
        ci_i = int(ci)
        sid = int(ds.speaker_id[ci_i])
        cands = spk_to_clips.get(sid, [ci_i])
        others = [c for c in cands if c != ci_i]
        ref_ci = int(others[int(rng.integers(0, len(others)))]) if others else ci_i
        ref_cids.append(ref_ci)
        pcm_len = int(ds.pcm_lens[ref_ci])
        start_s = int(rng.integers(0, pcm_len - crop_24k + 1)) if pcm_len > crop_24k else 0
        pcm = ds.read_pcm_slice(int(ds.a_offs[ref_ci]), int(ds.a_lens[ref_ci]), start_s, crop_24k)
        wavs_24k[bi] = torch.from_numpy(pcm)
    wavs_16k = _resample_24k_to_16k_torch(wavs_24k)
    if aug_prob > 0.0:
        wavs_16k = augment_ref_audio_v07(wavs_16k, rng, aug_prob=aug_prob)
    return wavs_16k, ref_cids


def _sample_globe_balanced_batch(
    globe_ds: GlobeRefsDataset,
    probs: np.ndarray,
    bs: int,
    rng: np.random.Generator,
    min_sec: float = 2.0,
    max_sec: float = 6.0,
    aug_prob: float = 0.30,
) -> dict[str, Any]:
    pool = globe_ds.train_idx
    replace = len(pool) < bs
    spk_idx = rng.choice(pool, size=bs, replace=replace, p=probs if len(probs) == len(pool) else None)
    crop_16k = int(rng.integers(int(min_sec * CLONER_SR), int(max_sec * CLONER_SR) + 1))
    wavs = torch.zeros((len(spk_idx), crop_16k), dtype=torch.float32)
    for bi, si in enumerate(spk_idx):
        pcm = globe_ds.read_pcm_16k(int(si))
        if len(pcm) >= crop_16k:
            st = int(rng.integers(0, len(pcm) - crop_16k + 1))
            seg = pcm[st : st + crop_16k]
        else:
            seg = np.pad(pcm, (0, crop_16k - len(pcm)), mode="constant")
        wavs[bi] = torch.from_numpy(seg)
    if aug_prob > 0.0:
        wavs = augment_ref_audio_v07(wavs, rng, aug_prob=aug_prob)
    return {
        "ref_16k": wavs,
        "spk_ids": [int(i) for i in spk_idx],
        "ws_embs": torch.from_numpy(globe_ds.ws_embs[spk_idx].copy()),
        "alk_embs": torch.from_numpy(globe_ds.alkove_embs[spk_idx].copy()),
        "lf0_means": torch.from_numpy(globe_ds.lf0_means[spk_idx].copy()),
    }


def _save_v07_ckpt(
    path: Path,
    cloner: EndToEndReDimCAMClonerV07,
    model: ChotuV07Model,
    mas: MASAligner,
    disc: CombinedDiscriminators,
    metrics: dict[str, Any],
    stage_name: str,
    step: int,
    elapsed_s: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "v0.7",
        "stage": stage_name,
        "step": int(step),
        "elapsed_s": round(float(elapsed_s), 2),
        "metrics": metrics,
        "cloner_config": cloner.get_config(),
        "pred_config": model.predictor.get_config(),
        "vocoder_config": model.vocoder.get_config(),
        "cloner_state_dict": cloner.state_dict(),
        "pred_state_dict": model.predictor.state_dict(),
        "vocoder_state_dict": model.vocoder.state_dict(),
        "mas_state_dict": mas.state_dict(),
        "disc_state_dict": disc.state_dict(),
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Evaluation Loops (`v04_unseen`, `globe_unseen[30]`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_v07_v04_unseen(
    cloner: EndToEndReDimCAMClonerV07,
    model: ChotuV07Model,
    ds: V04Dataset,
    alkove_embs: np.ndarray | None,
    all_spk_to_clips: dict[int, list[int]],
    ws_pt: WeSpeakerResNet34PT | None,
    utmos: nn.Module | None,
    max_clips: int = 8,
) -> dict[str, float]:
    cloner.eval()
    model.eval()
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
            alk_l.append(float(np.dot(cloner_out.spk_id[0].cpu().numpy(), alkove_embs[ref_ci])))

        ids_t = torch.from_numpy(c["ids"]).long().unsqueeze(0)
        _durs, lf0, voi, mcep, bap, lat, voc_film = model.predictor.infer_single(
            ids_t,
            cloner_out.film_pack,
            cloner_out.style_tokens,
            cloner_out.prosody_stats,
        )
        wav_p = model.vocoder(lf0, voi, mcep, bap, lat, voc_film)
        wav_np = wav_p.squeeze(0).cpu().numpy()
        n_s = len(wav_np)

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

    trim_memory()
    return {
        "utmos": round(float(np.mean(utmos_l)) if utmos_l else 0.0, 4),
        "ws_cos": round(float(np.mean(ws_l)) if ws_l else 0.0, 4),
        "alk_cos": round(float(np.mean(alk_l)) if alk_l else 0.0, 4),
        "mcd": round(float(np.mean(mcd_l)) if mcd_l else 0.0, 3),
    }


@torch.no_grad()
def evaluate_v07_globe_unseen(
    cloner: EndToEndReDimCAMClonerV07,
    model: ChotuV07Model,
    globe_ds: GlobeRefsDataset,
    v04_ds: V04Dataset,
    ws_pt: WeSpeakerResNet34PT | None,
    utmos: nn.Module | None,
    max_speakers: int = 30,
    cloner_only: bool = False,
) -> dict[str, float]:
    cloner.eval()
    model.eval()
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

        cloner_out, ws_emb = cloner.forward_with_ws(ref_16k)
        alk_l.append(float(np.dot(cloner_out.spk_id[0].cpu().numpy(), globe_ds.alkove_embs[si_i])))

        if cloner_only:
            ws_l.append(float(np.dot(ws_emb[0].cpu().numpy(), globe_ds.ws_embs[si_i])))
            continue

        text_ci = int(text_pool[idx_i % len(text_pool)])
        c = v04_ds.get_clip(text_ci)
        ids_t = torch.from_numpy(c["ids"]).long().unsqueeze(0)
        _durs, lf0, voi, mcep, bap, lat, voc_film = model.predictor.infer_single(
            ids_t,
            cloner_out.film_pack,
            cloner_out.style_tokens,
            cloner_out.prosody_stats,
        )
        wav_p = model.vocoder(lf0, voi, mcep, bap, lat, voc_film)
        n_s = int(wav_p.shape[-1])
        if ws_pt is not None and n_s >= 8000:
            emb_p = ws_pt(wav_p)[0].cpu().numpy()
            ws_l.append(float(np.dot(emb_p, globe_ds.ws_embs[si_i])))
        if utmos is not None and n_s >= 8000:
            utmos_l.append(float(score_utmos_full_24k(utmos, wav_p)))

    trim_memory()
    return {
        "utmos": round(float(np.mean(utmos_l)) if utmos_l else 0.0, 4),
        "ws_cos": round(float(np.mean(ws_l)) if ws_l else 0.0, 4),
        "alk_cos": round(float(np.mean(alk_l)) if alk_l else 0.0, 4),
        "n_spks": int(len(eval_spks)),
    }


# ---------------------------------------------------------------------------
# Main 3-Stage Curriculum Trainer
# ---------------------------------------------------------------------------


def _apply_wsd_to_optimizer(
    opt: torch.optim.Optimizer,
    step: int,
    peak_lr: float,
    total_steps: int | None,
    time_progress: float | None,
) -> float:
    base_now = compute_wsd_lr(
        step=step,
        base_lr=peak_lr,
        min_lr=1e-5,
        warmup_steps=300,
        total_steps=total_steps,
        time_progress=time_progress,
    )
    for pg in opt.param_groups:
        mult = float(pg.get("lr_mult", 1.0))
        pg["lr"] = max(1e-5 * mult, base_now * mult)
    return base_now


def train_v07(cfg: V07TrainConfig) -> dict[str, Any]:
    """Run Chotu TTS v0.7 curriculum stages (1, 2, 3, or all)."""
    stop_requested = False

    def _on_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(f"[signal] Received {signum}; saving latest checkpoint after current step.", flush=True)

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

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    stages = ["1", "2", "3"] if cfg.stage == "all" else [cfg.stage]

    v04_ds = V04Dataset(cfg.data_dir)
    mcep48_mm, mcep48_mean, mcep48_std = load_mcep48_mmap_and_stats(cfg.mcep48_dir)

    gstats = v04_ds.meta["global_stats"]
    lf0_mean = float(gstats["log_f0_mean"])
    lf0_std = float(gstats["log_f0_std"])
    mcep36_mean = np.asarray(gstats["mcep_mean"], dtype=np.float32)
    mcep36_std = np.asarray(gstats["mcep_std"], dtype=np.float32)
    pad_id = int(v04_ds.meta.get("pad_id", 178))

    train_spk_to_clips = _build_speaker_clip_index(v04_ds, v04_ds.train_idx)
    all_spk_to_clips = _build_speaker_clip_index(v04_ds, np.arange(len(v04_ds.speaker_id)))
    spk_lf0_means = _compute_speaker_lf0_means(v04_ds, lf0_mean)

    cloner = EndToEndReDimCAMClonerV07()
    model = ChotuV07Model(ChotuV07Config(use_aligner=False))
    mas = MASAligner(enc_dim=96, feat_dim=N_MCEP + 2, align_dim=64, prior_scaling=1.0)
    disc = CombinedDiscriminators()

    if cfg.resume is not None:
        if not cfg.resume.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {cfg.resume}")
        ck = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        if "cloner_state_dict" in ck:
            cloner.load_state_dict(ck["cloner_state_dict"], strict=False)
        if "pred_state_dict" in ck:
            model.predictor.load_state_dict(ck["pred_state_dict"], strict=False)
        if "vocoder_state_dict" in ck:
            model.vocoder.load_state_dict(ck["vocoder_state_dict"], strict=False)
        if "mas_state_dict" in ck:
            mas.load_state_dict(ck["mas_state_dict"], strict=False)
        if "disc_state_dict" in ck:
            disc.load_state_dict(ck["disc_state_dict"], strict=False)
        print(f"[v0.7] Resumed v0.7 checkpoint from {cfg.resume}", flush=True)
        del ck
    elif cfg.warmstart is not None:
        if not cfg.warmstart.is_file():
            raise FileNotFoundError(f"Warmstart checkpoint not found: {cfg.warmstart}")
        ck = torch.load(cfg.warmstart, map_location="cpu", weights_only=False)
        rep_tts = load_v06_into_v07(model, ck)
        rep_cl = load_v06_cloner_into_v07(cloner, ck)
        if "mas_state_dict" in ck:
            mas.load_state_dict(ck["mas_state_dict"], strict=False)
        if "disc_state_dict" in ck:
            disc.load_state_dict(ck["disc_state_dict"], strict=False)
        print(
            f"[v0.7] Warm-started from v0.6 {cfg.warmstart} | "
            f"tts(loaded={len(rep_tts['loaded'])}, transplanted={len(rep_tts['transplanted'])}, "
            f"woke_style={rep_tts['woke_style_xattn']}) | "
            f"cloner(loaded={len(rep_cl['loaded'])}, new={len(rep_cl['new'])})",
            flush=True,
        )
        del ck

    with torch.no_grad():
        model.predictor.lf0_mean.fill_(lf0_mean)
        model.predictor.lf0_std.fill_(lf0_std)
        model.predictor.mcep_mean.copy_(torch.from_numpy(mcep48_mean))
        model.predictor.mcep_std.copy_(torch.from_numpy(mcep48_std))

    for p in mas.parameters():
        p.requires_grad_(False)
    mas.eval()

    criterion = OvernightLoss(sr=FS)
    results: dict[str, Any] = {}

    try:
        for stg in stages:
            if stop_requested:
                break

            stage_idx = int(stg)
            best_ckpt = cfg.out_dir / f"v07_stage{stage_idx}_best.pt"
            latest_ckpt = cfg.out_dir / f"v07_stage{stage_idx}_latest.pt"
            joint_best_ckpt = cfg.out_dir / "v07_joint_best.pt"
            joint_latest_ckpt = cfg.out_dir / "v07_joint_latest.pt"

            if stage_idx == 1:
                hours = cfg.stage1_hours
                fixed_steps = cfg.stage1_steps
                peak_lr = 3.0e-4
                # Cloner frozen, TTS unfrozen; NO Alkove/WeSpeaker loaded
                for p in cloner.parameters():
                    p.requires_grad_(False)
                for p in model.parameters():
                    p.requires_grad_(True)
                cloner.eval()
                model.train()
                disc.train()
                globe_ds = None
                globe_probs = None
                alkove_v04 = None
                ws_pt = None
                utmos = load_utmos_bf16()
            elif stage_idx == 2:
                hours = cfg.stage2_hours
                fixed_steps = cfg.stage2_steps
                peak_lr = 3.0e-4
                # Cloner unfrozen, TTS frozen; NO UTMOS loaded
                for p in cloner.frontend.parameters():
                    p.requires_grad_(False)
                for p in cloner.cloner.parameters():
                    p.requires_grad_(True)
                for p in model.parameters():
                    p.requires_grad_(False)
                cloner.cloner.train()
                model.eval()
                globe_ds = GlobeRefsDataset(cfg.globe_dir)
                globe_probs = compute_f0_bucket_probs(globe_ds.lf0_means, globe_ds.train_idx)
                alkove_v04 = _load_alkove_embs(cfg.data_dir)
                ws_pt = None
                utmos = None
            else:
                hours = cfg.stage3_hours
                fixed_steps = cfg.stage3_steps
                peak_lr = 1.5e-4
                # Both unfrozen
                for p in cloner.frontend.parameters():
                    p.requires_grad_(False)
                for p in cloner.cloner.parameters():
                    p.requires_grad_(True)
                for p in model.parameters():
                    p.requires_grad_(True)
                cloner.cloner.train()
                model.train()
                disc.train()
                globe_ds = GlobeRefsDataset(cfg.globe_dir)
                globe_probs = compute_f0_bucket_probs(globe_ds.lf0_means, globe_ds.train_idx)
                alkove_v04 = _load_alkove_embs(cfg.data_dir)
                ws_onnx = cfg.data_dir / WESPEAKER_FILE
                if not ws_onnx.is_file():
                    ws_onnx = cfg.globe_dir / WESPEAKER_FILE
                ws_pt = WeSpeakerResNet34PT(onnx_path=ws_onnx, orig_sr=FS, freeze=True) if ws_onnx.is_file() else None
                utmos = load_utmos_bf16()

            param_groups = build_v07_param_groups(cloner, model, peak_lr=peak_lr, backbone_mult=0.25)
            all_trainable = [p for pg in param_groups for p in pg["params"]]
            opt_g = torch.optim.AdamW(
                param_groups,
                betas=(0.9, 0.98),
                weight_decay=0.01,
                foreach=True,
            )
            opt_d = (
                torch.optim.AdamW(
                    disc.parameters(),
                    lr=1.2e-4,
                    betas=(0.9, 0.98),
                    weight_decay=0.01,
                    foreach=True,
                )
                if stage_idx in (1, 3)
                else None
            )

            moco_alk = MoCoQueueInfoNCE(dim=192, queue_size=cfg.moco_queue_size, temperature=cfg.moco_temp)
            moco_ws = MoCoQueueInfoNCE(dim=256, queue_size=cfg.moco_queue_size, temperature=cfg.moco_temp)

            budget_s = max(0.0, hours) * 3600.0
            total_steps = fixed_steps if fixed_steps > 0 else None
            max_steps = fixed_steps if fixed_steps > 0 else 10_000_000
            eval_every = min(cfg.eval_every, fixed_steps) if fixed_steps > 0 else cfg.eval_every

            best_score = -1e9
            best_ev: dict[str, Any] = {}
            t_stage = time.perf_counter()
            t_log = t_stage
            step = 0
            log_cnt = 0
            log_loss_sum = 0.0

            print(
                f"[v0.7 stage{stage_idx}] Start | peak_lr={peak_lr:.1e} | "
                f"budget={'%d steps' % fixed_steps if fixed_steps > 0 else '%.2fh' % hours} | "
                f"ws_pt={'YES' if ws_pt is not None else 'NO'} | utmos={'YES' if utmos is not None else 'NO'} | "
                f"RSS={get_rss_mb():.1f}MB",
                flush=True,
            )

            while step < max_steps and not stop_requested:
                elapsed_stage = time.perf_counter() - t_stage
                if total_steps is None and elapsed_stage >= budget_s:
                    break
                step += 1
                time_prog = None if total_steps is not None else (elapsed_stage / max(budget_s, 1.0))
                cur_lr = _apply_wsd_to_optimizer(opt_g, step, peak_lr, total_steps, time_prog)

                if stage_idx == 1:
                    # ---------------------------------------------------------
                    # STAGE 1: Filter + AdaLN Align (v04 paired, Cloner frozen)
                    # ---------------------------------------------------------
                    cids = rng.choice(
                        v04_ds.train_idx,
                        size=min(cfg.batch_size, len(v04_ds.train_idx)),
                        replace=len(v04_ds.train_idx) < cfg.batch_size,
                        p=v04_ds.balanced_probs,
                    )
                    bs_cur = len(cids)
                    fb = prepare_full_batch(
                        v04_ds, cids, pad_id, lf0_mean, lf0_std, mcep36_mean, mcep36_std, rng, noise_std=0.02
                    )
                    ref_16k, _ = _sample_v04_ref_16k(
                        v04_ds, cids, train_spk_to_clips, rng, cfg.min_crop_sec, cfg.max_crop_sec, cfg.ref_aug_prob
                    )
                    with torch.no_grad():
                        feats, raw_prosody = cloner.frontend(ref_16k)
                        cloner_out = cloner.cloner(feats, raw_prosody=raw_prosody)

                    enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = model.predictor.unpack_conditioning(
                        cloner_out.film_pack, prosody_stats=cloner_out.prosody_stats
                    )
                    enc, log_dur_p = model.predictor.encode_phonemes(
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

                    cb = build_crop_tensors_v07(
                        v04_ds, mcep48_mm, fb["clips"], durs_list, crop_f=cfg.crop_frames, lf0_mean=lf0_mean, rng=rng
                    )
                    b_idx = torch.arange(bs_cur).unsqueeze(1)
                    exp_enc = enc[b_idx, cb["p2f"], :]
                    lf0_p, v_log_p, mcep_p, bap_p, lat_p, _ = model.predictor.decode_frames(
                        exp_enc,
                        cb["pos"],
                        dec_spk,
                        dec_film,
                        style_tokens=cloner_out.style_tokens,
                        lf0_bias=lf0_bias,
                        f_mask=cb["f_mask"],
                        style_dropout_p=0.0,
                        prosody_stats=cloner_out.prosody_stats,
                    )

                    fm = cb["f_mask"]
                    fm_sum = fm.sum().clamp(min=1.0)
                    vm = (cb["v"] > 0.5).float() * fm

                    l_mcep = mcep48_l1_loss(mcep_p, cb["mcep"], fm, hi_weight=1.5)
                    l_bap = (torch.abs(bap_p - cb["bap"]) * fm.unsqueeze(-1)).sum() / (fm_sum * N_BAP)
                    l_f0 = (torch.abs(lf0_p - cb["lf0"]) * vm).sum() / vm.sum().clamp(min=1.0)
                    l_voi = (F.binary_cross_entropy_with_logits(v_log_p, cb["v"], reduction="none") * fm).sum() / fm_sum

                    lat_mask = (torch.rand((bs_cur, 1, 1), device=lat_p.device) > 0.5).float()
                    wav_pred = model.vocoder(
                        torch.clamp(lf0_p, 3.85, 6.2).detach(),
                        torch.sigmoid(v_log_p).detach(),
                        mcep_p,
                        bap_p,
                        lat_p * lat_mask,
                        voc_film,
                    )
                    wav_gt = cb["wav"]
                    sc, mag, mel80, band, lm512_p, lm512_t, lm1024_p, lm1024_t = criterion(wav_pred, wav_gt)

                    wav_gt_voc = model.vocoder(cb["lf0"], cb["v"], cb["mcep"], cb["bap"], None, voc_film)
                    sc_gt, mag_gt, mel80_gt, _, _, _, _, _ = criterion(wav_gt_voc, wav_gt)
                    l_gt_anchor = 0.5 * mel80_gt + 0.5 * (sc_gt + mag_gt)

                    if opt_d is not None and step % 4 == 0:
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

                    loss = (
                        sc
                        + mag
                        + 2.0 * mel80
                        + 0.5 * band
                        + 0.5 * F.l1_loss(wav_pred, wav_gt)
                        + l_gt_anchor
                        + 1.5 * l_mcep
                        + 2.0 * l_f0
                        + 0.3 * l_bap
                        + 0.2 * l_voi
                        + 0.3 * l_dur
                        + 1e-3 * lat_p.pow(2).mean()
                        + gan_w * (0.15 * adv + 0.5 * fm_l)
                    )
                    if utmos is not None and (step % 4 == 0):
                        bi = int(rng.integers(0, bs_cur))
                        mos = forward_utmos_diff(utmos, wav_pred[bi : bi + 1], 16000)
                        loss = loss + 0.8 * F.relu(cfg.utmos_floor - mos)

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(all_trainable, 2.0)
                    opt_g.step()

                elif stage_idx == 2:
                    # ---------------------------------------------------------
                    # STAGE 2: Cloner + StyleExtractor Pre-Align (TTS frozen)
                    # ---------------------------------------------------------
                    assert globe_ds is not None and globe_probs is not None
                    opt_g.zero_grad(set_to_none=True)

                    if step % 2 == 0:
                        cids = rng.choice(
                            v04_ds.train_idx,
                            size=min(cfg.batch_size, len(v04_ds.train_idx)),
                            replace=len(v04_ds.train_idx) < cfg.batch_size,
                            p=v04_ds.balanced_probs,
                        )
                        ref_16k, ref_cids = _sample_v04_ref_16k(
                            v04_ds, cids, train_spk_to_clips, rng, cfg.min_crop_sec, cfg.max_crop_sec, cfg.ref_aug_prob
                        )
                        spk_ids = [int(v04_ds.speaker_id[int(ci)]) for ci in cids]
                        ws_tgt = torch.from_numpy(
                            np.stack([v04_ds.spk_embs[sid].astype(np.float32) for sid in spk_ids], axis=0)
                        )
                        alk_tgt = (
                            torch.from_numpy(np.stack([alkove_v04[rc] for rc in ref_cids], axis=0))
                            if alkove_v04 is not None
                            else None
                        )
                    else:
                        gb = _sample_globe_balanced_batch(
                            globe_ds, globe_probs, cfg.batch_size, rng, cfg.min_crop_sec, cfg.max_crop_sec, cfg.ref_aug_prob
                        )
                        ref_16k = gb["ref_16k"]
                        spk_ids = [100_000 + s for s in gb["spk_ids"]]
                        ws_tgt = gb["ws_embs"]
                        alk_tgt = gb["alk_embs"]

                    with torch.no_grad():
                        feats, raw_prosody = cloner.frontend(ref_16k)
                    cloner_out, ws_emb = cloner.cloner.forward_with_ws(feats, raw_prosody=raw_prosody)
                    _, dec_spk, _, _, _, _ = model.predictor.unpack_conditioning(
                        cloner_out.film_pack, prosody_stats=cloner_out.prosody_stats
                    )

                    ws_cos = F.cosine_similarity(ws_emb, ws_tgt, dim=-1).mean()
                    l_ws = (1.0 - ws_cos) + 1.0 * moco_ws(ws_emb, ws_tgt, spk_ids)
                    l_disp = dec_spk_dispersion_loss(dec_spk, spk_ids)
                    l_orth = style_token_orthogonality_loss(cloner_out.style_tokens)
                    l_pros = F.mse_loss(cloner_out.prosody_stats, raw_prosody.detach())

                    loss = l_ws + 0.5 * l_disp + 0.1 * l_orth + 0.2 * l_pros
                    if alk_tgt is not None:
                        alk_cos = F.cosine_similarity(cloner_out.spk_id, alk_tgt, dim=-1).mean()
                        loss = loss + (1.0 - alk_cos) + 1.0 * moco_alk(cloner_out.spk_id, alk_tgt, spk_ids)

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(all_trainable, 2.0)
                    opt_g.step()

                else:
                    # ---------------------------------------------------------
                    # STAGE 3: Full Joint End-to-End Cloning (50/50 alternating)
                    # ---------------------------------------------------------
                    assert globe_ds is not None and globe_probs is not None
                    if step % 2 == 0:
                        # EVEN STEP: v04_data paired anchor
                        cids = rng.choice(
                            v04_ds.train_idx,
                            size=min(cfg.batch_size, len(v04_ds.train_idx)),
                            replace=len(v04_ds.train_idx) < cfg.batch_size,
                            p=v04_ds.balanced_probs,
                        )
                        bs_cur = len(cids)
                        fb = prepare_full_batch(
                            v04_ds, cids, pad_id, lf0_mean, lf0_std, mcep36_mean, mcep36_std, rng, noise_std=0.02
                        )
                        batch_spk_ids = [int(c["speaker_id"]) for c in fb["clips"]]
                        lf0_spk_tgt = torch.tensor([spk_lf0_means[sid] for sid in batch_spk_ids], dtype=torch.float32)

                        ref_16k, ref_cids = _sample_v04_ref_16k(
                            v04_ds, cids, train_spk_to_clips, rng, cfg.min_crop_sec, cfg.max_crop_sec, cfg.ref_aug_prob
                        )
                        with torch.no_grad():
                            feats, raw_prosody = cloner.frontend(ref_16k)
                        cloner_out, ws_emb = cloner.cloner.forward_with_ws(feats, raw_prosody=raw_prosody)

                        enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = model.predictor.unpack_conditioning(
                            cloner_out.film_pack, prosody_stats=cloner_out.prosody_stats
                        )
                        enc, log_dur_p = model.predictor.encode_phonemes(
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

                        cb = build_crop_tensors_v07(
                            v04_ds, mcep48_mm, fb["clips"], durs_list, crop_f=cfg.crop_frames, lf0_mean=lf0_mean, rng=rng
                        )
                        b_idx = torch.arange(bs_cur).unsqueeze(1)
                        exp_enc = enc[b_idx, cb["p2f"], :]
                        lf0_p, v_log_p, mcep_p, bap_p, lat_p, _ = model.predictor.decode_frames(
                            exp_enc,
                            cb["pos"],
                            dec_spk,
                            dec_film,
                            style_tokens=cloner_out.style_tokens,
                            lf0_bias=lf0_bias,
                            f_mask=cb["f_mask"],
                            style_dropout_p=cfg.style_dropout_p,
                            prosody_stats=cloner_out.prosody_stats,
                        )

                        fm = cb["f_mask"]
                        fm_sum = fm.sum().clamp(min=1.0)
                        vm = (cb["v"] > 0.5).float() * fm

                        l_mcep = mcep48_l1_loss(mcep_p, cb["mcep"], fm, hi_weight=1.5)
                        l_bap = (torch.abs(bap_p - cb["bap"]) * fm.unsqueeze(-1)).sum() / (fm_sum * N_BAP)
                        l_f0 = (torch.abs(lf0_p - cb["lf0"]) * vm).sum() / vm.sum().clamp(min=1.0)
                        l_voi = (F.binary_cross_entropy_with_logits(v_log_p, cb["v"], reduction="none") * fm).sum() / fm_sum

                        ref_std_tgt = torch.clamp(torch.abs(raw_prosody[:, 1]) * lf0_std, min=0.05, max=0.60)
                        l_f0_dist = f0_distribution_match_loss(
                            lf0_p, torch.sigmoid(v_log_p), fm, lf0_spk_tgt, ref_lf0_std=ref_std_tgt
                        )

                        lat_mask = (torch.rand((bs_cur, 1, 1), device=lat_p.device) > 0.5).float()
                        wav_pred = model.vocoder(
                            torch.clamp(lf0_p, 3.85, 6.2).detach(),
                            torch.sigmoid(v_log_p).detach(),
                            mcep_p,
                            bap_p,
                            lat_p * lat_mask,
                            voc_film,
                        )
                        wav_gt = cb["wav"]
                        sc, mag, mel80, band, lm512_p, lm512_t, lm1024_p, lm1024_t = criterion(wav_pred, wav_gt)

                        wav_gt_voc = model.vocoder(cb["lf0"], cb["v"], cb["mcep"], cb["bap"], None, voc_film)
                        sc_gt, mag_gt, mel80_gt, _, _, _, _, _ = criterion(wav_gt_voc, wav_gt)
                        l_gt_anchor = 0.5 * mel80_gt + 0.5 * (sc_gt + mag_gt)

                        if opt_d is not None and step % 4 == 0:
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

                        l_disp = dec_spk_dispersion_loss(dec_spk, batch_spk_ids)
                        l_orth = style_token_orthogonality_loss(cloner_out.style_tokens)

                        loss = (
                            sc
                            + mag
                            + 2.0 * mel80
                            + 0.5 * band
                            + 0.5 * F.l1_loss(wav_pred, wav_gt)
                            + l_gt_anchor
                            + 1.5 * l_mcep
                            + 1.5 * l_f0
                            + 2.5 * l_f0_dist
                            + 0.3 * l_bap
                            + 0.2 * l_voi
                            + 0.3 * l_dur
                            + 0.5 * l_disp
                            + 0.1 * l_orth
                            + 1e-3 * lat_p.pow(2).mean()
                            + gan_w * (0.15 * adv + 0.5 * fm_l)
                        )
                        if alkove_v04 is not None:
                            alk_t = torch.from_numpy(np.stack([alkove_v04[rc] for rc in ref_cids], axis=0))
                            loss = loss + 0.5 * (1.0 - F.cosine_similarity(cloner_out.spk_id, alk_t, dim=-1).mean())
                        if utmos is not None and (step % 4 == 0):
                            bi = int(rng.integers(0, bs_cur))
                            mos = forward_utmos_diff(utmos, wav_pred[bi : bi + 1], 16000)
                            loss = loss + 0.8 * F.relu(cfg.utmos_floor - mos)

                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(all_trainable, 2.0)
                        opt_g.step()
                    else:
                        # ODD STEP: GLOBE cross-text cloning with F0-bucket balanced sampling
                        gb = _sample_globe_balanced_batch(
                            globe_ds, globe_probs, cfg.batch_size, rng, cfg.min_crop_sec, cfg.max_crop_sec, cfg.ref_aug_prob
                        )
                        bs_cur = len(gb["spk_ids"])
                        globe_sids = [100_000 + s for s in gb["spk_ids"]]
                        text_cids = rng.choice(
                            v04_ds.train_idx, size=bs_cur, replace=len(v04_ds.train_idx) < bs_cur
                        )
                        fb = prepare_full_batch(
                            v04_ds, text_cids, pad_id, lf0_mean, lf0_std, mcep36_mean, mcep36_std, rng, noise_std=0.0
                        )

                        with torch.no_grad():
                            feats, raw_prosody = cloner.frontend(gb["ref_16k"])
                        cloner_out, ws_emb = cloner.cloner.forward_with_ws(feats, raw_prosody=raw_prosody)

                        enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = model.predictor.unpack_conditioning(
                            cloner_out.film_pack, prosody_stats=cloner_out.prosody_stats
                        )
                        enc, log_dur_p = model.predictor.encode_phonemes(
                            fb["ids"], enc_spk, p_mask=fb["p_mask"], dur_bias=dur_bias
                        )
                        exp_enc, pos_feats, f_mask = _build_predicted_crop_expansion(
                            enc, log_dur_p, fb["p_lens"], crop_f=cfg.crop_frames, rng=rng
                        )
                        lf0_p, v_log_p, mcep_p, bap_p, lat_p, _ = model.predictor.decode_frames(
                            exp_enc,
                            pos_feats,
                            dec_spk,
                            dec_film,
                            style_tokens=cloner_out.style_tokens,
                            lf0_bias=lf0_bias,
                            f_mask=f_mask,
                            style_dropout_p=cfg.style_dropout_p,
                            prosody_stats=cloner_out.prosody_stats,
                        )
                        wav_pred = model.vocoder(
                            torch.clamp(lf0_p, 3.85, 6.2).detach(),
                            torch.sigmoid(v_log_p).detach(),
                            mcep_p,
                            bap_p,
                            lat_p,
                            voc_film,
                        )

                        opt_g.zero_grad(set_to_none=True)
                        ref_std_tgt = torch.clamp(torch.abs(raw_prosody[:, 1]) * lf0_std, min=0.05, max=0.60)
                        l_f0_dist = f0_distribution_match_loss(
                            lf0_p, torch.sigmoid(v_log_p), f_mask, gb["lf0_means"], ref_lf0_std=ref_std_tgt
                        )
                        l_alk_cos = 1.0 - F.cosine_similarity(cloner_out.spk_id, gb["alk_embs"], dim=-1).mean()
                        l_alk_nce = moco_alk(cloner_out.spk_id, gb["alk_embs"], globe_sids)
                        l_disp = dec_spk_dispersion_loss(dec_spk, globe_sids)
                        l_orth = style_token_orthogonality_loss(cloner_out.style_tokens)

                        loss = (
                            2.5 * l_f0_dist
                            + 0.6 * l_alk_cos
                            + 0.5 * l_alk_nce
                            + 0.5 * l_disp
                            + 0.1 * l_orth
                            + 1e-3 * lat_p.pow(2).mean()
                        )
                        if ws_pt is not None:
                            emb_pred = ws_pt(wav_pred)
                            ws_cos = F.cosine_similarity(emb_pred, gb["ws_embs"], dim=-1).mean()
                            l_ws_nce = moco_ws(emb_pred, gb["ws_embs"], globe_sids)
                            loss = loss + 3.5 * (1.0 - ws_cos) + 1.0 * l_ws_nce
                        else:
                            ws_cos = F.cosine_similarity(ws_emb, gb["ws_embs"], dim=-1).mean()
                            loss = loss + 1.0 * (1.0 - ws_cos) + 1.0 * moco_ws(ws_emb, gb["ws_embs"], globe_sids)

                        if utmos is not None and (((step + 1) // 2) % 2 == 0):
                            bi = int(rng.integers(0, bs_cur))
                            mos = forward_utmos_diff(utmos, wav_pred[bi : bi + 1], 16000)
                            loss = loss + 0.8 * F.relu(cfg.utmos_floor - mos)

                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(all_trainable, 2.0)
                        opt_g.step()

                log_cnt += 1
                log_loss_sum += float(loss.item())

                if step % 100 == 0 or (total_steps is not None and step == total_steps):
                    now = time.perf_counter()
                    sps = log_cnt / max(now - t_log, 1e-6)
                    avg_l = log_loss_sum / max(log_cnt, 1)
                    print(
                        f"[v0.7 s{stage_idx} step {step:05d} | {(now - t_stage) / 60.0:5.1f}m] "
                        f"{sps:.2f} step/s | lr={cur_lr:.2e} | loss={avg_l:.3f} | RSS={get_rss_mb():.1f}MB",
                        flush=True,
                    )
                    t_log = now
                    log_cnt = 0
                    log_loss_sum = 0.0

                if step % 200 == 0:
                    trim_memory()

                is_final_step = step == max_steps or stop_requested or (
                    total_steps is None and (time.perf_counter() - t_stage) >= budget_s
                )
                if step % eval_every == 0 or is_final_step:
                    ev_v04 = (
                        evaluate_v07_v04_unseen(cloner, model, v04_ds, alkove_v04, all_spk_to_clips, ws_pt, utmos)
                        if stage_idx in (1, 3)
                        else {"utmos": 0.0, "ws_cos": 0.0, "alk_cos": 0.0, "mcd": 0.0}
                    )
                    ev_globe = (
                        evaluate_v07_globe_unseen(
                            cloner,
                            model,
                            globe_ds,
                            v04_ds,
                            ws_pt,
                            utmos,
                            max_speakers=30,
                            cloner_only=(stage_idx == 2),
                        )
                        if globe_ds is not None
                        else {"utmos": 0.0, "ws_cos": 0.0, "alk_cos": 0.0, "n_spks": 0}
                    )
                    ev = {
                        "v04_unseen": ev_v04,
                        "globe_unseen": ev_globe,
                        "rss_mb": round(get_rss_mb(), 1),
                    }
                    if stage_idx == 1:
                        score = ev_v04["utmos"] - 0.1 * ev_v04["mcd"]
                    elif stage_idx == 2:
                        score = 0.5 * ev_globe["ws_cos"] + 0.5 * ev_globe["alk_cos"]
                    else:
                        score = (
                            0.35 * ev_v04["utmos"]
                            + 0.35 * ev_globe["utmos"]
                            + 0.60 * ev_v04["ws_cos"]
                            + 0.80 * ev_globe["ws_cos"]
                        )

                    elapsed_tot = time.perf_counter() - t_global
                    _save_v07_ckpt(latest_ckpt, cloner, model, mas, disc, ev, f"stage{stage_idx}", step, elapsed_tot)
                    if stage_idx == 3:
                        _save_v07_ckpt(joint_latest_ckpt, cloner, model, mas, disc, ev, "joint", step, elapsed_tot)

                    if score > best_score or not best_ckpt.is_file():
                        best_score = score
                        best_ev = ev
                        _save_v07_ckpt(best_ckpt, cloner, model, mas, disc, ev, f"stage{stage_idx}", step, elapsed_tot)
                        if stage_idx == 3:
                            _save_v07_ckpt(joint_best_ckpt, cloner, model, mas, disc, ev, "joint", step, elapsed_tot)

                    print(
                        f"[v0.7 s{stage_idx} EVAL step {step:05d}] "
                        f"v04_unseen(ws={ev_v04['ws_cos']:.3f} alk={ev_v04['alk_cos']:.3f} "
                        f"utmos={ev_v04['utmos']:.3f} mcd={ev_v04['mcd']:.2f}) | "
                        f"globe_unseen[{ev_globe['n_spks']}](ws={ev_globe['ws_cos']:.3f} "
                        f"alk={ev_globe['alk_cos']:.3f} utmos={ev_globe['utmos']:.3f}) | "
                        f"score={score:.3f} RSS={ev['rss_mb']:.1f}MB",
                        flush=True,
                    )

                    if stage_idx == 1:
                        cloner.eval()
                        model.train()
                        disc.train()
                    elif stage_idx == 2:
                        cloner.cloner.train()
                        model.eval()
                    else:
                        cloner.cloner.train()
                        model.train()
                        disc.train()

            results[f"stage{stage_idx}"] = {
                "steps": step,
                "best_ckpt": str(best_ckpt),
                "latest_ckpt": str(latest_ckpt),
                "best_metrics": best_ev,
            }

            if globe_ds is not None:
                globe_ds.close()
            del opt_g, opt_d, utmos, ws_pt, alkove_v04, moco_alk, moco_ws
            trim_memory()
    finally:
        v04_ds.close()

    return results


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Chotu TTS v0.7 3-Stage Curriculum Trainer (No EMA).")
    ap.add_argument("--stage", choices=["1", "2", "3", "all"], default="all")
    ap.add_argument("--warmstart", type=Path, default=None, help="Path to v0.6 checkpoint for warmstart")
    ap.add_argument("--resume", type=Path, default=None, help="Path to existing v0.7 checkpoint to resume")
    ap.add_argument("--data-dir", type=Path, default=Path("data/v04_data"))
    ap.add_argument("--mcep48-dir", type=Path, default=Path("data/v07_mcep48"))
    ap.add_argument("--globe-dir", type=Path, default=Path("data/globe_refs_4k"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/v07"))
    ap.add_argument("--stage1-hours", type=float, default=1.5)
    ap.add_argument("--stage2-hours", type=float, default=1.0)
    ap.add_argument("--stage3-hours", type=float, default=4.0)
    ap.add_argument("--stage1-steps", type=int, default=0, help="Override Stage 1 duration with fixed steps")
    ap.add_argument("--stage2-steps", type=int, default=0, help="Override Stage 2 duration with fixed steps")
    ap.add_argument("--stage3-steps", type=int, default=0, help="Override Stage 3 duration with fixed steps")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--crop-frames", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    train_v07(
        V07TrainConfig(
            stage=args.stage,
            warmstart=args.warmstart,
            resume=args.resume,
            data_dir=args.data_dir,
            mcep48_dir=args.mcep48_dir,
            globe_dir=args.globe_dir,
            out_dir=args.out_dir,
            stage1_hours=args.stage1_hours,
            stage2_hours=args.stage2_hours,
            stage3_hours=args.stage3_hours,
            stage1_steps=args.stage1_steps,
            stage2_steps=args.stage2_steps,
            stage3_steps=args.stage3_steps,
            batch_size=args.batch_size,
            crop_frames=args.crop_frames,
            eval_every=args.eval_every,
            threads=args.threads,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()


__all__ = [
    "NEW_MODULE_PATTERNS",
    "V07TrainConfig",
    "MoCoQueueInfoNCE",
    "augment_ref_audio_v07",
    "build_crop_tensors_v07",
    "build_v07_param_groups",
    "compute_f0_bucket_probs",
    "compute_wsd_lr",
    "f0_distribution_match_loss",
    "mcep48_l1_loss",
    "style_token_orthogonality_loss",
    "train_v07",
    "main",
]
