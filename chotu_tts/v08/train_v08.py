"""Chotu TTS v0.8 3-Stage Multilingual Curriculum Trainer (Universal IPA 256, 32 Langs, DirectPitchHeadV08).

3-Stage Curriculum (`--stage {1,2,3,all}`):
  - Stage 1 (Multilingual IPA + `lang_emb` + `DirectPitchHeadV08` Align; Cloner frozen):
      Warmstarts from v0.7 via `load_v07_into_v08` + `cloner.load_state_dict(..., strict=True)`.
      Trains TTS on paired multilingual batches across `en` (`v04_data` + `v07_mcep48`) + all
      completed `--tier2-dir/<lang>/DONE` shards with temperature-balanced sampling (`p_l ∝ N_l^0.5`)
      and `lang_dropout_p=0.15`. Active `z_f0` zero-mean penalty (`w=0.5`), weighted 48-MCEP L1,
      Multi-Res STFT, 5-BAP L1, Frame F0 L1 (`w=2.0`), and Diff-UTMOS (`w=0.8`). Peak LR `3e-4`.
  - Stage 2 (10K-Speaker Cloner + `StyleExtractor` Pre-Align; TTS frozen):
      Trains `ReDimCAMClonerV07` on `v04 + tier2 + globe_refs_10k` with Alkove/WeSpeaker cosine,
      64-Neg MoCo Queue InfoNCE (`tau=0.07`, `w=1.0`), `dec_spk_dispersion_loss (w=0.5)`,
      Style-Token Orthogonality (`w=0.1`), and `l_pros (w=0.5)`. Peak LR `3e-4`.
  - Stage 3 (Joint Multilingual Cloning; both unfrozen):
      2:1 Even:Odd step ratio (`step % 3 != 2` EVEN paired multilingual anchor; `step % 3 == 2`
      ODD cross-text cloning with STRICT Detached-Encoder Guard guaranteeing `0.0` grads on
      `emb`, `encoder`, `dur_head`, and `lang_emb`). Active `l_pros (w=0.5)`, `z_f0` zero-mean
      penalty (`w=0.5`), and Diff-UTMOS (`w=0.8`) on BOTH even and odd steps. Peak LR `1.5e-4`.

Strictly NO EMA, NO mid-training fork/export subprocesses, zero-RAM `mmap_mode="r"` for all
`mcep48.npy` arrays, `max_crop_sec=6.0`, `trim_memory()` every 200 steps, and clean SIGTERM/SIGINT
checkpointing.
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
import io
import json
import math
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from chotu_tts.core.aligner import MASAligner
from chotu_tts.core.dsp import compute_mcd_and_sc
from chotu_tts.core.wespeaker import WESPEAKER_FILE, WeSpeakerResNet34PT
from chotu_tts.models.v08 import (
    ChotuV08Config,
    ChotuV08Model,
    ChotuV08Predictor,
    load_v07_into_v08,
)
from chotu_tts.train.data import (
    FS,
    HOP,
    N_BAP,
    N_MCEP,
    V04Dataset,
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
from chotu_tts.v07.cloner import EndToEndReDimCAMClonerV07
from chotu_tts.v07.train_v07 import (
    MoCoQueueInfoNCE,
    _apply_wsd_to_optimizer,
    _sample_globe_balanced_batch,
    augment_ref_audio_v07,
    build_crop_tensors_v07,
    compute_f0_bucket_probs,
    compute_wsd_lr,
    f0_distribution_match_loss,
    load_mcep48_mmap_and_stats,
    mcep48_l1_loss,
    style_token_orthogonality_loss,
)
from chotu_tts.v08.vocab_ipa import PAD_ID_V08, UNIVERSAL_LANG_ID, get_lang_id

NEW_MODULE_PATTERNS_V08: tuple[str, ...] = (
    "lang_emb",
    "emb",
    "direct_pitch_head",
    "style_extractor",
    "style_xattn",
    "out_head",
    "vocoder",
    "prosody_head",
)


@dataclass
class V08TrainConfig:
    """Configuration for the Chotu TTS v0.8 3-stage multilingual curriculum trainer."""

    stage: str = "all"
    warmstart: Path | None = None
    resume: Path | None = None
    v04_dir: Path = Path("data/v04_data")
    mcep48_dir: Path = Path("data/v07_mcep48")
    tier2_dir: Path = Path("data/v08_tier2")
    globe_dir: Path = Path("data/globe_refs_10k")
    out_dir: Path = Path("checkpoints/v08")
    stage1_hours: float = 4.0
    stage2_hours: float = 2.0
    stage3_hours: float = 6.0
    stage1_steps: int = 0
    stage2_steps: int = 0
    stage3_steps: int = 0
    batch_size: int = 4
    crop_frames: int = 64
    min_crop_sec: float = 2.0
    max_crop_sec: float = 6.0
    eval_every: int = 1000
    lang_temp_alpha: float = 0.5
    lang_dropout_p: float = 0.15
    style_dropout_p: float = 0.15
    ref_aug_prob: float = 0.30
    moco_queue_size: int = 64
    moco_temp: float = 0.07
    utmos_floor: float = 4.3
    threads: int = 2
    seed: int = 42


# ---------------------------------------------------------------------------
# Core v0.8 Helpers: Language Sampling, Detached-Encoder Guard, z_f0 Penalty
# ---------------------------------------------------------------------------


def compute_lang_sampling_probs(
    lang_clip_counts: Mapping[str, int],
    alpha: float = 0.5,
) -> tuple[list[str], np.ndarray]:
    """Compute temperature-balanced language sampling probabilities `p_l ∝ N_l^alpha`."""
    langs: list[str] = []
    weights: list[float] = []
    for lang, cnt in lang_clip_counts.items():
        c = int(cnt)
        if c > 0:
            langs.append(str(lang))
            weights.append(float(c) ** float(alpha))
    if not langs:
        return [], np.zeros((0,), dtype=np.float64)
    arr = np.asarray(weights, dtype=np.float64)
    probs = arr / max(float(arr.sum()), 1e-12)
    return langs, probs


def sample_lang_id_with_dropout(
    lang_id: int,
    bsz: int,
    rng: np.random.Generator,
    lang_dropout_p: float = 0.15,
) -> torch.Tensor:
    """Create `[B]` int64 `lang_id` tensor with `lang_dropout_p` chance of dropping to `0` (universal)."""
    lids = np.full((bsz,), int(lang_id), dtype=np.int64)
    if lang_dropout_p > 0.0:
        drop_mask = rng.random(bsz) < float(lang_dropout_p)
        lids[drop_mask] = UNIVERSAL_LANG_ID
    return torch.from_numpy(lids)


def encode_phonemes_detached_guard(
    predictor: ChotuV08Predictor,
    phoneme_ids: torch.Tensor,
    enc_spk: torch.Tensor,
    lang_id: torch.Tensor | int | None = None,
    p_mask: torch.Tensor | None = None,
    dur_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """STRICT Detached-Encoder Guard for Stage 3 ODD cross-text steps.

    Wraps `encode_phonemes` in `torch.no_grad()` and detaches both `enc` and `log_dur_p`
    so `||grad emb|| = ||grad encoder|| = ||grad dur_head|| = ||grad lang_emb|| = 0.0`.
    """
    with torch.no_grad():
        enc, log_dur_p = predictor.encode_phonemes(
            phoneme_ids,
            enc_spk,
            lang_id=lang_id,
            p_mask=p_mask,
            dur_bias=dur_bias,
        )
    return enc.detach(), log_dur_p.detach()


def z_f0_zero_mean_loss(z_f0: torch.Tensor, voi_w: torch.Tensor) -> torch.Tensor:
    """Penalize per-utterance voiced mean of `z_f0`: `mean(z_f0 * voi_w)^2` to stop streaming DC pitch drift."""
    w = voi_w.detach()
    w_sum = w.sum(dim=1).clamp(min=1.0)
    mean_z = (z_f0 * w).sum(dim=1) / w_sum
    return (mean_z * mean_z).mean()


def build_v08_param_groups(
    cloner: EndToEndReDimCAMClonerV07,
    model: ChotuV08Model,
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
            if any(pat in full_name for pat in NEW_MODULE_PATTERNS_V08):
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


# ---------------------------------------------------------------------------
# Zero-RAM Memmap Multilingual Dataset Wrapper (`en` + `--tier2-dir/<lang>`)
# ---------------------------------------------------------------------------


class Tier2LangDataset:
    """V04Dataset-compatible zero-RAM memmap reader for a `<tier2-dir>/<lang>/` shard."""

    def __init__(self, shard_dir: str | Path) -> None:
        self.data_dir = Path(shard_dir)
        self.meta = json.loads((self.data_dir / "meta.json").read_text(encoding="utf-8"))
        self.lang = str(self.meta.get("lang", self.data_dir.name))
        self.lang_id = int(self.meta.get("lang_id", get_lang_id(self.lang)))

        self.ids = np.load(self.data_dir / "ids.npy", mmap_mode="r")
        self.log_f0 = np.load(self.data_dir / "log_f0.npy", mmap_mode="r")
        self.voicing = np.load(self.data_dir / "voicing.npy", mmap_mode="r")
        self.mcep48 = np.load(self.data_dir / "mcep48.npy", mmap_mode="r")
        mcep36_path = self.data_dir / "mcep.npy"
        self.mcep = np.load(mcep36_path, mmap_mode="r") if mcep36_path.is_file() else None
        self.bap = np.load(self.data_dir / "bap.npy", mmap_mode="r")

        self.speaker_id = np.load(self.data_dir / "speaker_id.npy")
        self.split = np.load(self.data_dir / "split.npy")
        self.p_offs = np.load(self.data_dir / "phoneme_offsets.npy")
        self.f_offs = np.load(self.data_dir / "frame_offsets.npy")
        self.a_offs = np.load(self.data_dir / "audio_offsets.npy")
        self.a_lens = np.load(self.data_dir / "audio_lens.npy")
        self.pcm_lens = np.load(self.data_dir / "pcm_lens.npy")

        clip_embs_path = self.data_dir / "clip_embs.npy"
        spk_embs_path = self.data_dir / "spk_embs.npy"
        n_clips = len(self.speaker_id)
        n_spks = int(self.speaker_id.max()) + 1 if n_clips > 0 else 1
        self.clip_embs = (
            np.load(clip_embs_path)
            if clip_embs_path.is_file()
            else np.zeros((n_clips, 256), dtype=np.float32)
        )
        self.spk_embs = (
            np.load(spk_embs_path)
            if spk_embs_path.is_file()
            else np.zeros((n_spks, 256), dtype=np.float32)
        )
        self.has_wespeaker = bool(self.meta.get("has_wespeaker", False)) or bool(
            np.linalg.norm(self.clip_embs[: min(4, n_clips)]) > 1e-4
        )

        alk_path = self.data_dir / "alkove_clip_embs.npy"
        self.alkove_embs = np.load(alk_path) if alk_path.is_file() else None
        self.ogg_file = open(self.data_dir / "audio.ogg.bin", "rb")

        self.train_idx = np.where(self.split == 0)[0]
        if len(self.train_idx) == 0:
            self.train_idx = np.arange(n_clips, dtype=np.int64)
        self.unseen_eval_idx = np.where(self.split == 2)[0]

        tr_spks = self.speaker_id[self.train_idx]
        uniq, cnts = np.unique(tr_spks, return_counts=True)
        cnt_map = {int(u): int(c) for u, c in zip(uniq, cnts)}
        w = np.array([1.0 / max(cnt_map[int(s)], 1) for s in tr_spks], dtype=np.float64)
        self.balanced_probs = w / max(float(w.sum()), 1e-12)

    def get_clip(self, ci: int) -> dict[str, Any]:
        p0, p1 = int(self.p_offs[ci]), int(self.p_offs[ci + 1])
        f0, f1 = int(self.f_offs[ci]), int(self.f_offs[ci + 1])
        sid = int(self.speaker_id[ci])
        mcep36 = (
            np.array(self.mcep[f0:f1], dtype=np.float32)
            if self.mcep is not None
            else np.array(self.mcep48[f0:f1, :N_MCEP], dtype=np.float32)
        )
        return {
            "ci": ci,
            "speaker_id": sid,
            "ids": np.array(self.ids[p0:p1], dtype=np.int64),
            "lf0": np.array(self.log_f0[f0:f1], dtype=np.float32),
            "v": np.array(self.voicing[f0:f1], dtype=np.float32),
            "mcep": mcep36,
            "bap": np.array(self.bap[f0:f1], dtype=np.float32),
            "clip_emb": self.clip_embs[ci].astype(np.float32),
            "spk_emb": self.spk_embs[sid].astype(np.float32),
            "a_off": int(self.a_offs[ci]),
            "a_len": int(self.a_lens[ci]),
            "pcm_len": int(self.pcm_lens[ci]),
        }

    def read_pcm_slice(self, a_off: int, a_len: int, start_sample: int, n_samples: int) -> np.ndarray:
        self.ogg_file.seek(a_off)
        raw = self.ogg_file.read(a_len)
        wav, _ = sf.read(io.BytesIO(raw), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        end = start_sample + n_samples
        if len(wav) >= end:
            return wav[start_sample:end].astype(np.float32)
        out = np.zeros((n_samples,), dtype=np.float32)
        avail = max(0, len(wav) - start_sample)
        if avail > 0:
            out[:avail] = wav[start_sample : start_sample + avail]
        return out

    def close(self) -> None:
        self.ogg_file.close()


@dataclass
class LangShardBundle:
    """Unified handle for one language shard (`en` or a Tier 2 shard)."""

    lang: str
    lang_id: int
    ds: V04Dataset | Tier2LangDataset
    mcep48_mm: np.ndarray
    spk_offset: int
    train_spk_to_clips: dict[int, list[int]]
    spk_lf0_means: dict[int, float]
    alkove_embs: np.ndarray | None
    has_wespeaker: bool


def discover_multilingual_shards(
    v04_dir: Path,
    mcep48_dir: Path,
    tier2_dir: Path | None,
    lf0_mean_default: float,
) -> tuple[dict[str, LangShardBundle], np.ndarray, np.ndarray]:
    """Load `en` (`v04_data` + `v07_mcep48`) plus every completed `<tier2_dir>/<lang>/DONE` shard."""
    v04_ds = V04Dataset(v04_dir)
    en_mcep48_mm, mcep48_mean, mcep48_std = load_mcep48_mmap_and_stats(mcep48_dir)
    en_alk = _load_alkove_embs(v04_dir)

    shards: dict[str, LangShardBundle] = {
        "en": LangShardBundle(
            lang="en",
            lang_id=get_lang_id("en"),
            ds=v04_ds,
            mcep48_mm=en_mcep48_mm,
            spk_offset=0,
            train_spk_to_clips=_build_speaker_clip_index(v04_ds, v04_ds.train_idx),
            spk_lf0_means=_compute_speaker_lf0_means(v04_ds, lf0_mean_default),
            alkove_embs=en_alk,
            has_wespeaker=True,
        )
    }

    spk_offset = 200_000
    if tier2_dir is not None and tier2_dir.is_dir():
        for sub in sorted(tier2_dir.iterdir()):
            if not sub.is_dir():
                continue
            if not (sub / "DONE").is_file() or not (sub / "meta.json").is_file():
                continue
            lang_ds = Tier2LangDataset(sub)
            if lang_ds.lang in shards:
                lang_ds.close()
                continue
            shards[lang_ds.lang] = LangShardBundle(
                lang=lang_ds.lang,
                lang_id=lang_ds.lang_id,
                ds=lang_ds,
                mcep48_mm=lang_ds.mcep48,
                spk_offset=spk_offset,
                train_spk_to_clips=_build_speaker_clip_index(lang_ds, lang_ds.train_idx),  # type: ignore[arg-type]
                spk_lf0_means=_compute_speaker_lf0_means(lang_ds, lf0_mean_default),  # type: ignore[arg-type]
                alkove_embs=lang_ds.alkove_embs,
                has_wespeaker=lang_ds.has_wespeaker,
            )
            spk_offset += 100_000

    return shards, mcep48_mean, mcep48_std


def _sample_shard_ref_16k(
    bundle: LangShardBundle,
    target_cids: np.ndarray,
    rng: np.random.Generator,
    min_sec: float = 2.0,
    max_sec: float = 6.0,
    aug_prob: float = 0.30,
) -> tuple[torch.Tensor, list[int]]:
    ds = bundle.ds
    crop_24k = int(rng.integers(int(min_sec * FS), int(max_sec * FS) + 1))
    bsz = len(target_cids)
    wavs_24k = torch.zeros((bsz, crop_24k), dtype=torch.float32)
    ref_cids: list[int] = []
    for bi, ci in enumerate(target_cids):
        ci_i = int(ci)
        sid = int(ds.speaker_id[ci_i])
        cands = bundle.train_spk_to_clips.get(sid, [ci_i])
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


def _save_v08_ckpt(
    path: Path,
    cloner: EndToEndReDimCAMClonerV07,
    model: ChotuV08Model,
    mas: MASAligner,
    disc: CombinedDiscriminators,
    metrics: dict[str, Any],
    stage_name: str,
    step: int,
    elapsed_s: float,
    langs: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "v0.8",
        "stage": stage_name,
        "step": int(step),
        "elapsed_s": round(float(elapsed_s), 2),
        "langs": list(langs),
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


@torch.no_grad()
def _enforce_v08_zero_invariants(model: ChotuV08Model) -> None:
    """Keep `lang_emb[0]` (universal zero-shot fallback) and `emb[pad_id]` strictly zero."""
    model.predictor.lang_emb.weight[UNIVERSAL_LANG_ID].zero_()
    if model.predictor.pad_id < model.predictor.emb.weight.shape[0]:
        model.predictor.emb.weight[model.predictor.pad_id].zero_()


# ---------------------------------------------------------------------------
# Evaluation Loops (`v04_unseen`, `globe_unseen[30]`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_v08_v04_unseen(
    cloner: EndToEndReDimCAMClonerV07,
    model: ChotuV08Model,
    en_bundle: LangShardBundle,
    all_spk_to_clips: dict[int, list[int]],
    ws_pt: WeSpeakerResNet34PT | None,
    utmos: nn.Module | None,
    max_clips: int = 8,
) -> dict[str, float]:
    cloner.eval()
    model.eval()
    ds = en_bundle.ds
    alkove_embs = en_bundle.alkove_embs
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
            lang_id=en_bundle.lang_id,
            center_z=False,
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
def evaluate_v08_globe_unseen(
    cloner: EndToEndReDimCAMClonerV07,
    model: ChotuV08Model,
    globe_ds: GlobeRefsDataset,
    en_bundle: LangShardBundle,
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

    v04_ds = en_bundle.ds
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
            lang_id=en_bundle.lang_id,
            center_z=False,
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
# Main 3-Stage Multilingual Trainer
# ---------------------------------------------------------------------------


def train_v08(cfg: V08TrainConfig) -> dict[str, Any]:
    """Run Chotu TTS v0.8 multilingual curriculum stages (1, 2, 3, or all)."""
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

    # Fail-fast on missing checkpoint paths before allocating datasets
    if cfg.resume is not None and not cfg.resume.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {cfg.resume}")
    if cfg.warmstart is not None and not cfg.warmstart.is_file():
        raise FileNotFoundError(f"Warmstart checkpoint not found: {cfg.warmstart}")

    torch.set_num_threads(max(1, cfg.threads))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    t_global = time.perf_counter()

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    stages = ["1", "2", "3"] if cfg.stage == "all" else [cfg.stage]

    # Peek v04 global stats
    v04_meta = json.loads((cfg.v04_dir / "meta.json").read_text(encoding="utf-8"))
    gstats = v04_meta["global_stats"]
    lf0_mean = float(gstats["log_f0_mean"])
    lf0_std = float(gstats["log_f0_std"])
    mcep36_mean = np.asarray(gstats["mcep_mean"], dtype=np.float32)
    mcep36_std = np.asarray(gstats["mcep_std"], dtype=np.float32)

    shards, mcep48_mean, mcep48_std = discover_multilingual_shards(
        cfg.v04_dir, cfg.mcep48_dir, cfg.tier2_dir, lf0_mean_default=lf0_mean
    )
    en_bundle = shards["en"]
    all_en_spk_to_clips = _build_speaker_clip_index(en_bundle.ds, np.arange(len(en_bundle.ds.speaker_id)))  # type: ignore[arg-type]

    lang_clip_counts = {k: len(b.ds.train_idx) for k, b in shards.items()}
    lang_names, lang_probs = compute_lang_sampling_probs(lang_clip_counts, alpha=cfg.lang_temp_alpha)
    ws_lang_counts = {k: len(b.ds.train_idx) for k, b in shards.items() if b.has_wespeaker}
    ws_lang_names, ws_lang_probs = compute_lang_sampling_probs(ws_lang_counts, alpha=cfg.lang_temp_alpha)

    print(
        f"[v0.8] Loaded {len(lang_names)} languages (alpha={cfg.lang_temp_alpha}): "
        + ", ".join(f"{lg}={lang_clip_counts[lg]}({p:.2%})" for lg, p in zip(lang_names, lang_probs)),
        flush=True,
    )

    cloner = EndToEndReDimCAMClonerV07()
    model = ChotuV08Model(ChotuV08Config(use_aligner=False))
    mas = MASAligner(enc_dim=96, feat_dim=N_MCEP + 2, align_dim=64, prior_scaling=1.0)
    disc = CombinedDiscriminators()

    if cfg.resume is not None:
        ck = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        if "cloner_state_dict" in ck:
            cloner.load_state_dict(ck["cloner_state_dict"], strict=True)
        if "pred_state_dict" in ck:
            model.predictor.load_state_dict(ck["pred_state_dict"], strict=True)
        if "vocoder_state_dict" in ck:
            model.vocoder.load_state_dict(ck["vocoder_state_dict"], strict=True)
        if "mas_state_dict" in ck:
            mas.load_state_dict(ck["mas_state_dict"], strict=False)
        if "disc_state_dict" in ck:
            disc.load_state_dict(ck["disc_state_dict"], strict=False)
        print(f"[v0.8] Resumed v0.8 checkpoint from {cfg.resume}", flush=True)
        del ck
    elif cfg.warmstart is not None:
        ck = torch.load(cfg.warmstart, map_location="cpu", weights_only=False)
        rep_tts = load_v07_into_v08(model, ck)
        if "cloner_state_dict" in ck:
            cloner.load_state_dict(ck["cloner_state_dict"], strict=True)
        if "mas_state_dict" in ck:
            mas.load_state_dict(ck["mas_state_dict"], strict=False)
        if "disc_state_dict" in ck:
            disc.load_state_dict(ck["disc_state_dict"], strict=False)
        print(
            f"[v0.8] Warm-started from v0.7 {cfg.warmstart} | "
            f"tts(loaded={len(rep_tts['loaded'])}, transplanted={len(rep_tts['transplanted'])}, "
            f"new={len(rep_tts['new'])}) | cloner=strict",
            flush=True,
        )
        del ck

    with torch.no_grad():
        model.predictor.lf0_mean.fill_(lf0_mean)
        model.predictor.lf0_std.fill_(lf0_std)
        model.predictor.mcep_mean.copy_(torch.from_numpy(mcep48_mean))
        model.predictor.mcep_std.copy_(torch.from_numpy(mcep48_std))
    _enforce_v08_zero_invariants(model)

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
            best_ckpt = cfg.out_dir / f"v08_stage{stage_idx}_best.pt"
            latest_ckpt = cfg.out_dir / f"v08_stage{stage_idx}_latest.pt"
            joint_best_ckpt = cfg.out_dir / "v08_joint_best.pt"
            joint_latest_ckpt = cfg.out_dir / "v08_joint_latest.pt"

            if stage_idx == 1:
                hours = cfg.stage1_hours
                fixed_steps = cfg.stage1_steps
                peak_lr = 3.0e-4
                for p in cloner.parameters():
                    p.requires_grad_(False)
                for p in model.parameters():
                    p.requires_grad_(True)
                cloner.eval()
                model.train()
                disc.train()
                globe_ds = None
                globe_probs = None
                ws_pt = None
                utmos = load_utmos_bf16()
            elif stage_idx == 2:
                hours = cfg.stage2_hours
                fixed_steps = cfg.stage2_steps
                peak_lr = 3.0e-4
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
                ws_pt = None
                utmos = None
            else:
                hours = cfg.stage3_hours
                fixed_steps = cfg.stage3_steps
                peak_lr = 1.5e-4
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
                ws_onnx = cfg.v04_dir / WESPEAKER_FILE
                if not ws_onnx.is_file():
                    ws_onnx = cfg.globe_dir / WESPEAKER_FILE
                ws_pt = WeSpeakerResNet34PT(onnx_path=ws_onnx, orig_sr=FS, freeze=True) if ws_onnx.is_file() else None
                utmos = load_utmos_bf16()

            param_groups = build_v08_param_groups(cloner, model, peak_lr=peak_lr, backbone_mult=0.25)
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
                f"[v0.8 stage{stage_idx}] Start | peak_lr={peak_lr:.1e} | langs={len(lang_names)} | "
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
                    # STAGE 1: Multilingual IPA + lang_emb + DirectPitchHeadV08
                    # ---------------------------------------------------------
                    lang_choice = str(rng.choice(lang_names, p=lang_probs))
                    bundle = shards[lang_choice]
                    ds = bundle.ds
                    cids = rng.choice(
                        ds.train_idx,
                        size=min(cfg.batch_size, len(ds.train_idx)),
                        replace=len(ds.train_idx) < cfg.batch_size,
                        p=ds.balanced_probs,
                    )
                    bs_cur = len(cids)
                    fb = prepare_full_batch(
                        ds, cids, PAD_ID_V08, lf0_mean, lf0_std, mcep36_mean, mcep36_std, rng, noise_std=0.02  # type: ignore[arg-type]
                    )
                    lid_t = sample_lang_id_with_dropout(bundle.lang_id, bs_cur, rng, cfg.lang_dropout_p)
                    ref_16k, _ = _sample_shard_ref_16k(
                        bundle, cids, rng, cfg.min_crop_sec, cfg.max_crop_sec, cfg.ref_aug_prob
                    )
                    with torch.no_grad():
                        feats, raw_prosody = cloner.frontend(ref_16k)
                        cloner_out = cloner.cloner(feats, raw_prosody=raw_prosody)

                    enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = model.predictor.unpack_conditioning(
                        cloner_out.film_pack, prosody_stats=cloner_out.prosody_stats
                    )
                    enc, log_dur_p = model.predictor.encode_phonemes(
                        fb["ids"], enc_spk, lang_id=lid_t, p_mask=fb["p_mask"], dur_bias=dur_bias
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
                        ds, bundle.mcep48_mm, fb["clips"], durs_list, crop_f=cfg.crop_frames, lf0_mean=lf0_mean, rng=rng  # type: ignore[arg-type]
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

                    fm = cb["f_mask"]
                    fm_sum = fm.sum().clamp(min=1.0)
                    vm = (cb["v"] > 0.5).float() * fm

                    l_mcep = mcep48_l1_loss(mcep_p, cb["mcep"], fm, hi_weight=1.5)
                    l_bap = (torch.abs(bap_p - cb["bap"]) * fm.unsqueeze(-1)).sum() / (fm_sum * N_BAP)
                    l_f0 = (torch.abs(lf0_p - cb["lf0"]) * vm).sum() / vm.sum().clamp(min=1.0)
                    l_voi = (F.binary_cross_entropy_with_logits(v_log_p, cb["v"], reduction="none") * fm).sum() / fm_sum
                    z_f0 = model.predictor.direct_pitch_head.predict_z_f0(h_dec)
                    l_zf0_zero = z_f0_zero_mean_loss(z_f0, vm)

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
                        + 0.5 * l_zf0_zero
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
                    _enforce_v08_zero_invariants(model)

                elif stage_idx == 2:
                    # ---------------------------------------------------------
                    # STAGE 2: 10K-Speaker Cloner + StyleExtractor Pre-Align
                    # ---------------------------------------------------------
                    assert globe_ds is not None and globe_probs is not None
                    opt_g.zero_grad(set_to_none=True)

                    if step % 2 == 0 and len(ws_lang_names) > 0:
                        lang_choice = str(rng.choice(ws_lang_names, p=ws_lang_probs))
                        bundle = shards[lang_choice]
                        ds = bundle.ds
                        cids = rng.choice(
                            ds.train_idx,
                            size=min(cfg.batch_size, len(ds.train_idx)),
                            replace=len(ds.train_idx) < cfg.batch_size,
                            p=ds.balanced_probs,
                        )
                        ref_16k, ref_cids = _sample_shard_ref_16k(
                            bundle, cids, rng, cfg.min_crop_sec, cfg.max_crop_sec, cfg.ref_aug_prob
                        )
                        local_sids = [int(ds.speaker_id[int(ci)]) for ci in cids]
                        spk_ids = [bundle.spk_offset + sid for sid in local_sids]
                        ws_tgt = torch.from_numpy(
                            np.stack([ds.spk_embs[sid].astype(np.float32) for sid in local_sids], axis=0)
                        )
                        alk_tgt = (
                            torch.from_numpy(np.stack([bundle.alkove_embs[rc] for rc in ref_cids], axis=0))
                            if bundle.alkove_embs is not None
                            else None
                        )
                    else:
                        gb = _sample_globe_balanced_batch(
                            globe_ds, globe_probs, cfg.batch_size, rng, cfg.min_crop_sec, cfg.max_crop_sec, cfg.ref_aug_prob
                        )
                        ref_16k = gb["ref_16k"]
                        spk_ids = [1_000_000 + s for s in gb["spk_ids"]]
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

                    loss = l_ws + 0.5 * l_disp + 0.1 * l_orth + 0.5 * l_pros
                    if alk_tgt is not None:
                        alk_norm = torch.linalg.norm(alk_tgt, dim=-1)
                        if bool(torch.all(alk_norm > 1e-4)):
                            alk_cos = F.cosine_similarity(cloner_out.spk_id, alk_tgt, dim=-1).mean()
                            loss = loss + (1.0 - alk_cos) + 1.0 * moco_alk(cloner_out.spk_id, alk_tgt, spk_ids)

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(all_trainable, 2.0)
                    opt_g.step()

                else:
                    # ---------------------------------------------------------
                    # STAGE 3: Joint Multilingual Cloning (2:1 Even:Odd Ratio)
                    # ---------------------------------------------------------
                    assert globe_ds is not None and globe_probs is not None
                    is_odd_step = (step % 3) == 2

                    if not is_odd_step:
                        # EVEN STEP (2 of every 3 steps): Paired multilingual anchor
                        lang_choice = str(rng.choice(lang_names, p=lang_probs))
                        bundle = shards[lang_choice]
                        ds = bundle.ds
                        cids = rng.choice(
                            ds.train_idx,
                            size=min(cfg.batch_size, len(ds.train_idx)),
                            replace=len(ds.train_idx) < cfg.batch_size,
                            p=ds.balanced_probs,
                        )
                        bs_cur = len(cids)
                        fb = prepare_full_batch(
                            ds, cids, PAD_ID_V08, lf0_mean, lf0_std, mcep36_mean, mcep36_std, rng, noise_std=0.02  # type: ignore[arg-type]
                        )
                        lid_t = sample_lang_id_with_dropout(bundle.lang_id, bs_cur, rng, cfg.lang_dropout_p)
                        local_sids = [int(c["speaker_id"]) for c in fb["clips"]]
                        batch_spk_ids = [bundle.spk_offset + sid for sid in local_sids]
                        lf0_spk_tgt = torch.tensor(
                            [bundle.spk_lf0_means.get(sid, lf0_mean) for sid in local_sids],
                            dtype=torch.float32,
                        )

                        ref_16k, ref_cids = _sample_shard_ref_16k(
                            bundle, cids, rng, cfg.min_crop_sec, cfg.max_crop_sec, cfg.ref_aug_prob
                        )
                        with torch.no_grad():
                            feats, raw_prosody = cloner.frontend(ref_16k)
                        cloner_out, _ws_emb = cloner.cloner.forward_with_ws(feats, raw_prosody=raw_prosody)

                        enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = model.predictor.unpack_conditioning(
                            cloner_out.film_pack, prosody_stats=cloner_out.prosody_stats
                        )
                        enc, log_dur_p = model.predictor.encode_phonemes(
                            fb["ids"], enc_spk, lang_id=lid_t, p_mask=fb["p_mask"], dur_bias=dur_bias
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
                            ds, bundle.mcep48_mm, fb["clips"], durs_list, crop_f=cfg.crop_frames, lf0_mean=lf0_mean, rng=rng  # type: ignore[arg-type]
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
                            style_dropout_p=cfg.style_dropout_p,
                            prosody_stats=cloner_out.prosody_stats,
                            center_z=False,
                        )

                        fm = cb["f_mask"]
                        fm_sum = fm.sum().clamp(min=1.0)
                        vm = (cb["v"] > 0.5).float() * fm

                        l_mcep = mcep48_l1_loss(mcep_p, cb["mcep"], fm, hi_weight=1.5)
                        l_bap = (torch.abs(bap_p - cb["bap"]) * fm.unsqueeze(-1)).sum() / (fm_sum * N_BAP)
                        l_f0 = (torch.abs(lf0_p - cb["lf0"]) * vm).sum() / vm.sum().clamp(min=1.0)
                        l_voi = (F.binary_cross_entropy_with_logits(v_log_p, cb["v"], reduction="none") * fm).sum() / fm_sum

                        z_f0 = model.predictor.direct_pitch_head.predict_z_f0(h_dec)
                        l_zf0_zero = z_f0_zero_mean_loss(z_f0, vm)
                        l_pros = F.mse_loss(cloner_out.prosody_stats, raw_prosody.detach())

                        ref_std_tgt = torch.clamp(torch.abs(raw_prosody[:, 1]) * lf0_std * 0.5, min=0.06, max=0.22)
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
                            + 0.5 * l_zf0_zero
                            + 0.5 * l_pros
                            + 0.3 * l_bap
                            + 0.2 * l_voi
                            + 0.3 * l_dur
                            + 0.5 * l_disp
                            + 0.1 * l_orth
                            + 1e-3 * lat_p.pow(2).mean()
                            + gan_w * (0.15 * adv + 0.5 * fm_l)
                        )
                        if bundle.alkove_embs is not None:
                            alk_t = torch.from_numpy(np.stack([bundle.alkove_embs[rc] for rc in ref_cids], axis=0))
                            if bool(torch.all(torch.linalg.norm(alk_t, dim=-1) > 1e-4)):
                                loss = loss + 0.5 * (1.0 - F.cosine_similarity(cloner_out.spk_id, alk_t, dim=-1).mean())
                        if utmos is not None and (step % 4 == 0):
                            bi = int(rng.integers(0, bs_cur))
                            mos = forward_utmos_diff(utmos, wav_pred[bi : bi + 1], 16000)
                            loss = loss + 0.8 * F.relu(cfg.utmos_floor - mos)

                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(all_trainable, 2.0)
                        opt_g.step()
                        _enforce_v08_zero_invariants(model)
                    else:
                        # ODD STEP (1 of every 3 steps): Cross-text cloning with STRICT Detached-Encoder Guard
                        gb = _sample_globe_balanced_batch(
                            globe_ds, globe_probs, cfg.batch_size, rng, cfg.min_crop_sec, cfg.max_crop_sec, cfg.ref_aug_prob
                        )
                        bs_cur = len(gb["spk_ids"])
                        globe_sids = [1_000_000 + s for s in gb["spk_ids"]]

                        text_lang = str(rng.choice(lang_names, p=lang_probs))
                        text_bundle = shards[text_lang]
                        text_ds = text_bundle.ds
                        text_cids = rng.choice(
                            text_ds.train_idx, size=bs_cur, replace=len(text_ds.train_idx) < bs_cur
                        )
                        fb = prepare_full_batch(
                            text_ds, text_cids, PAD_ID_V08, lf0_mean, lf0_std, mcep36_mean, mcep36_std, rng, noise_std=0.0  # type: ignore[arg-type]
                        )
                        lid_t = sample_lang_id_with_dropout(text_bundle.lang_id, bs_cur, rng, cfg.lang_dropout_p)

                        with torch.no_grad():
                            feats, raw_prosody = cloner.frontend(gb["ref_16k"])
                        cloner_out, ws_emb = cloner.cloner.forward_with_ws(feats, raw_prosody=raw_prosody)

                        enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = model.predictor.unpack_conditioning(
                            cloner_out.film_pack, prosody_stats=cloner_out.prosody_stats
                        )

                        # STRICT Detached-Encoder Guard: 0.0 grad on emb, encoder, dur_head, lang_emb
                        enc, log_dur_p = encode_phonemes_detached_guard(
                            model.predictor,
                            fb["ids"],
                            enc_spk,
                            lang_id=lid_t,
                            p_mask=fb["p_mask"],
                            dur_bias=dur_bias,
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
                            style_dropout_p=cfg.style_dropout_p,
                            prosody_stats=cloner_out.prosody_stats,
                            center_z=False,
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
                        v_prob = torch.sigmoid(v_log_p)
                        z_f0 = model.predictor.direct_pitch_head.predict_z_f0(h_dec)
                        l_zf0_zero = z_f0_zero_mean_loss(z_f0, v_prob.detach() * f_mask)
                        l_pros = F.mse_loss(cloner_out.prosody_stats, raw_prosody.detach())

                        ref_std_tgt = torch.clamp(torch.abs(raw_prosody[:, 1]) * lf0_std * 0.5, min=0.06, max=0.22)
                        l_f0_dist = f0_distribution_match_loss(
                            lf0_p, v_prob, f_mask, gb["lf0_means"], ref_lf0_std=ref_std_tgt
                        )
                        l_disp = dec_spk_dispersion_loss(dec_spk, globe_sids)
                        l_orth = style_token_orthogonality_loss(cloner_out.style_tokens)

                        loss = (
                            2.5 * l_f0_dist
                            + 0.5 * l_zf0_zero
                            + 0.5 * l_pros
                            + 0.5 * l_disp
                            + 0.1 * l_orth
                            + 1e-3 * lat_p.pow(2).mean()
                        )
                        if bool(torch.all(torch.linalg.norm(gb["alk_embs"], dim=-1) > 1e-4)):
                            l_alk_cos = 1.0 - F.cosine_similarity(cloner_out.spk_id, gb["alk_embs"], dim=-1).mean()
                            l_alk_nce = moco_alk(cloner_out.spk_id, gb["alk_embs"], globe_sids)
                            loss = loss + 0.6 * l_alk_cos + 0.5 * l_alk_nce

                        if ws_pt is not None:
                            emb_pred = ws_pt(wav_pred)
                            ws_cos = F.cosine_similarity(emb_pred, gb["ws_embs"], dim=-1).mean()
                            l_ws_nce = moco_ws(emb_pred, gb["ws_embs"], globe_sids)
                            loss = loss + 3.5 * (1.0 - ws_cos) + 1.0 * l_ws_nce
                        else:
                            ws_cos = F.cosine_similarity(ws_emb, gb["ws_embs"], dim=-1).mean()
                            loss = loss + 1.0 * (1.0 - ws_cos) + 1.0 * moco_ws(ws_emb, gb["ws_embs"], globe_sids)

                        if utmos is not None and ((step // 3) % 2 == 0):
                            bi = int(rng.integers(0, bs_cur))
                            mos = forward_utmos_diff(utmos, wav_pred[bi : bi + 1], 16000)
                            loss = loss + 0.8 * F.relu(cfg.utmos_floor - mos)

                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(all_trainable, 2.0)
                        opt_g.step()
                        _enforce_v08_zero_invariants(model)

                log_cnt += 1
                log_loss_sum += float(loss.item())

                if step % 100 == 0 or (total_steps is not None and step == total_steps):
                    now = time.perf_counter()
                    sps = log_cnt / max(now - t_log, 1e-6)
                    avg_l = log_loss_sum / max(log_cnt, 1)
                    print(
                        f"[v0.8 s{stage_idx} step {step:05d} | {(now - t_stage) / 60.0:5.1f}m] "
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
                        evaluate_v08_v04_unseen(cloner, model, en_bundle, all_en_spk_to_clips, ws_pt, utmos)
                        if stage_idx in (1, 3)
                        else {"utmos": 0.0, "ws_cos": 0.0, "alk_cos": 0.0, "mcd": 0.0}
                    )
                    ev_globe = (
                        evaluate_v08_globe_unseen(
                            cloner,
                            model,
                            globe_ds,
                            en_bundle,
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
                    _save_v08_ckpt(
                        latest_ckpt, cloner, model, mas, disc, ev, f"stage{stage_idx}", step, elapsed_tot, lang_names
                    )
                    if stage_idx == 3:
                        _save_v08_ckpt(
                            joint_latest_ckpt, cloner, model, mas, disc, ev, "joint", step, elapsed_tot, lang_names
                        )

                    if score > best_score or not best_ckpt.is_file():
                        best_score = score
                        best_ev = ev
                        _save_v08_ckpt(
                            best_ckpt, cloner, model, mas, disc, ev, f"stage{stage_idx}", step, elapsed_tot, lang_names
                        )
                        if stage_idx == 3:
                            _save_v08_ckpt(
                                joint_best_ckpt, cloner, model, mas, disc, ev, "joint", step, elapsed_tot, lang_names
                            )

                    print(
                        f"[v0.8 s{stage_idx} EVAL step {step:05d}] "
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
            del opt_g, opt_d, utmos, ws_pt, moco_alk, moco_ws
            trim_memory()
    finally:
        for b in shards.values():
            b.ds.close()

    return results


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Chotu TTS v0.8 3-Stage Multilingual Curriculum Trainer (No EMA).")
    ap.add_argument("--stage", choices=["1", "2", "3", "all"], default="all")
    ap.add_argument("--warmstart", type=Path, default=None, help="Path to v0.7 checkpoint for warmstart")
    ap.add_argument("--resume", type=Path, default=None, help="Path to existing v0.8 checkpoint to resume")
    ap.add_argument("--v04-dir", type=Path, default=Path("/root/tiny_dsp_tts/data/v04_data"))
    ap.add_argument("--mcep48-dir", type=Path, default=Path("/root/tiny_dsp_tts/data/v07_mcep48"))
    ap.add_argument("--tier2-dir", type=Path, default=Path("/root/tiny_dsp_tts/data/v08_tier2"))
    ap.add_argument("--globe-dir", type=Path, default=Path("/root/tiny_dsp_tts/data/globe_refs_10k"))
    ap.add_argument("--out-dir", type=Path, default=Path("/root/tiny_dsp_tts/checkpoints/v08"))
    ap.add_argument("--stage1-hours", type=float, default=4.0)
    ap.add_argument("--stage2-hours", type=float, default=2.0)
    ap.add_argument("--stage3-hours", type=float, default=6.0)
    ap.add_argument("--stage1-steps", type=int, default=0)
    ap.add_argument("--stage2-steps", type=int, default=0)
    ap.add_argument("--stage3-steps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--crop-frames", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--lang-temp-alpha", type=float, default=0.5)
    ap.add_argument("--lang-dropout-p", type=float, default=0.15)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    train_v08(
        V08TrainConfig(
            stage=args.stage,
            warmstart=args.warmstart,
            resume=args.resume,
            v04_dir=args.v04_dir,
            mcep48_dir=args.mcep48_dir,
            tier2_dir=args.tier2_dir,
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
            lang_temp_alpha=args.lang_temp_alpha,
            lang_dropout_p=args.lang_dropout_p,
            threads=args.threads,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()


__all__ = [
    "NEW_MODULE_PATTERNS_V08",
    "V08TrainConfig",
    "Tier2LangDataset",
    "LangShardBundle",
    "compute_lang_sampling_probs",
    "sample_lang_id_with_dropout",
    "encode_phonemes_detached_guard",
    "z_f0_zero_mean_loss",
    "build_v08_param_groups",
    "compute_wsd_lr",
    "discover_multilingual_shards",
    "train_v08",
    "main",
]
