"""12-Hour 2-CPU End-to-End Trainer & Auto-Exporter for Chotu TTS v0.6.

Schedule (--s0-hours 1.5, --s1-hours 10.5):
  - Stage 0 (1.5h): Train `EndToEndVoiceCloner` (`FullVoiceCloner`) on packed `v04_data`
                    (same-speaker different-utterance pairs, random 1.5-3.0s 16 kHz crops,
                    mild mic EQ/noise aug) against frozen v0.5 teacher FiLM +
                    `alkove_clip_embs.npy` distillation + 16-d prosody MSE.
  - Stage 1 (10.5h): Jointly unfreeze `ChotuV06Model` (warm-started from `v05r_best.pt`) +
                    `EndToEndVoiceCloner`:
                      * 50% GT Vocoder anchoring every step
                      * 30% per-sample style-token dropout
                      * Multi-res STFT + Mel80 + mcep/c0/f0/bap/voicing/dur
                      * Multi-res GAN (`CombinedDiscriminators`)
                      * Staggered `utmos_every=4 (w=1.4)` & `wav_spk_every=4 (offset=2, w=1.5)`
                      * `alkove` cosine distillation (`w=0.4`)
                      * Every `--eval-every 2000` steps: evaluate seen & unseen 0-shot
                        UTMOS + WeSpeaker cos + MCD, save `v06_best.pt` & `v06_latest.pt`,
                        and run `export_v06.py --no-upload` in an isolated subprocess.
  - Stage 2:        Auto-export & upload via isolated subprocess (`export_v06.py`) using
                    `HF_TOKEN` strictly from `os.environ` -> Public `KingNish/Chotu-TTS-v0.6`
                    + Space `KingNish/Chotu-TTS`.

Constraints:
  - OMP_NUM_THREADS=2, RSS < 1.55 GB, `gc.collect()` + `malloc_trim` every 500 steps.
  - ZERO `onnxruntime` inside the training process (uses pure-PyTorch `WeSpeakerResNet34PT`).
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
        os.sched_setaffinity(0, set(_allowed))

import argparse
import inspect
import math
import signal
import subprocess
import sys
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
from chotu_tts.models.v05 import ChotuV05Config, ChotuV05Model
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
from chotu_tts.v06.voicepack import concat_film_pack

CLONER_SR = 16000


@dataclass
class V06TrainConfig:
    """Configuration for the 12-hour Chotu TTS v0.6 trainer."""

    data_dir: Path = Path("data/v04_data")
    ckpt_dir: Path = Path("checkpoints/v06")
    export_dir: Path = Path("exports/chotu_v06")
    v05_ckpt: Path | None = None
    resume_ckpt: Path | None = None
    repo_id: str = "KingNish/Chotu-TTS-v0.6"
    space_dir: str = ""
    space_repo_id: str = "KingNish/Chotu-TTS"
    s0_hours: float = 1.5
    s1_hours: float = 10.5
    batch_size: int = 4
    crop_frames: int = 64
    eval_every: int = 2000
    sim_first: bool = True
    utmos_every: int = 4
    utmos_weight: float = 0.8
    wav_spk_every: int = 2
    wav_spk_offset: int = 1
    wav_spk_weight: float = 3.0
    f0_spk_weight: float = 1.5
    alkove_weight: float = 0.4
    alkove_infonce_weight: float = 0.6
    infonce_temp: float = 0.07
    style_dropout: float = 0.30
    export_mid_train: bool = False
    threads: int = 2
    seed: int = 42
    no_upload: bool = False
    smoke_test: bool = False


def masked_speaker_infonce_loss(
    emb_pred: torch.Tensor,
    emb_tgt: torch.Tensor,
    spk_ids: torch.Tensor | Sequence[int] | np.ndarray,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Speaker-aware InfoNCE loss masking same-speaker off-diagonal pairs with -1e9."""
    bsz = emb_pred.shape[0]
    if bsz == 0:
        return emb_pred.sum() * 0.0
    p = F.normalize(emb_pred, p=2, dim=-1)
    t = F.normalize(emb_tgt, p=2, dim=-1)
    sim = (p @ t.T) / max(float(temperature), 1e-6)
    sids = torch.as_tensor(spk_ids, device=emb_pred.device, dtype=torch.long)
    same_spk = sids.unsqueeze(1) == sids.unsqueeze(0)
    eye = torch.eye(bsz, dtype=torch.bool, device=emb_pred.device)
    sim = sim.masked_fill(same_spk & (~eye), -1e9)
    labels = torch.arange(bsz, device=emb_pred.device, dtype=torch.long)
    return F.cross_entropy(sim, labels)


def _compute_speaker_lf0_means(ds: V04Dataset, global_lf0_mean: float) -> np.ndarray:
    """Precompute each speaker's voiced mean log_f0 from training clips."""
    n_spk = int(ds.spk_embs.shape[0])
    sums = np.zeros(n_spk, dtype=np.float64)
    cnts = np.zeros(n_spk, dtype=np.int64)
    for ci in ds.train_idx:
        ci_i = int(ci)
        sid = int(ds.speaker_id[ci_i])
        f0, f1 = int(ds.f_offs[ci_i]), int(ds.f_offs[ci_i + 1])
        lf0 = np.asarray(ds.log_f0[f0:f1], dtype=np.float64)
        voi = np.asarray(ds.voicing[f0:f1], dtype=np.float32)
        vm = voi > 0.5
        if np.any(vm):
            sums[sid] += float(lf0[vm].sum())
            cnts[sid] += int(vm.sum())
    means = np.full(n_spk, float(global_lf0_mean), dtype=np.float32)
    valid = cnts > 0
    means[valid] = (sums[valid] / cnts[valid]).astype(np.float32)
    return means


def _build_speaker_clip_index(ds: V04Dataset, indices: np.ndarray) -> dict[int, list[int]]:
    """Map speaker_id -> list of clip indices within the given split."""
    spk_map: dict[int, list[int]] = {}
    for ci in indices:
        ci_i = int(ci)
        sid = int(ds.speaker_id[ci_i])
        spk_map.setdefault(sid, []).append(ci_i)
    return spk_map


def _resample_24k_to_16k_torch(wav_24k: torch.Tensor) -> torch.Tensor:
    """Fast linear 24 kHz -> 16 kHz resampling for batched waveforms [B, N]."""
    if wav_24k.ndim == 1:
        wav_24k = wav_24k.unsqueeze(0)
    n_out = max(1, int(round(wav_24k.shape[-1] * CLONER_SR / float(FS))))
    return F.interpolate(wav_24k.unsqueeze(1), size=n_out, mode="linear", align_corners=False).squeeze(1)


def _augment_ref_audio_16k(wav_16k: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Apply mild mic EQ tilt, gain jitter, and low-level noise augmentation."""
    bsz, n_samples = wav_16k.shape
    out = wav_16k.clone()
    for bi in range(bsz):
        x = out[bi]
        # Random gain
        gain = float(rng.uniform(0.75, 1.25))
        x = x * gain
        # Mild 1st-order spectral tilt (simulates mic EQ variation)
        if rng.random() < 0.7:
            alpha = float(rng.uniform(-0.30, 0.30))
            shifted = torch.cat([x[:1], x[:-1]], dim=0)
            x = x - alpha * shifted
        # Mild additive white noise
        if rng.random() < 0.6:
            noise_std = float(rng.uniform(0.0005, 0.004))
            x = x + torch.randn(n_samples, dtype=x.dtype) * noise_std
        out[bi] = torch.clamp(x, -0.98, 0.98)
    return out


def _sample_same_speaker_ref_audio_16k(
    ds: V04Dataset,
    target_cids: np.ndarray,
    spk_to_clips: dict[int, list[int]],
    rng: np.random.Generator,
    min_sec: float = 1.5,
    max_sec: float = 3.0,
    augment: bool = True,
) -> tuple[torch.Tensor, list[int]]:
    """Sample same-speaker different-utterance 1.5-3.0s 16 kHz crops for a batch."""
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
    if augment:
        wavs_16k = _augment_ref_audio_16k(wavs_16k, rng)
    return wavs_16k, ref_cids


def _load_alkove_embs(data_dir: Path) -> np.ndarray | None:
    """Load optional `[N_clips, 192]` L2-normalized alkove clip embeddings."""
    p = data_dir / "alkove_clip_embs.npy"
    if not p.is_file():
        return None
    arr = np.load(p).astype(np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True) + 1e-12
    return (arr / norms).astype(np.float32)


def _load_frozen_v05_teacher(v05_ckpt: Path | None) -> nn.Module | None:
    """Load frozen v0.5 SharedSpeakerFiLM teacher module from `v05r_best.pt`."""
    if v05_ckpt is None or not v05_ckpt.is_file():
        return None
    ck = torch.load(v05_ckpt, map_location="cpu", weights_only=False)
    pred_cfg = dict(ck.get("predictor_config", {}))
    cfg_fields = {k: v for k, v in pred_cfg.items() if hasattr(ChotuV05Config, k)}
    v05_model = ChotuV05Model(ChotuV05Config(**cfg_fields))
    if "pred_state_dict" in ck:
        v05_model.predictor.load_state_dict(ck["pred_state_dict"], strict=False)
    shared_film = v05_model.predictor.shared_film.eval()
    for p in shared_film.parameters():
        p.requires_grad_(False)
    del v05_model, ck
    trim_memory()
    return shared_film


def _call_decode_frames(
    pred: nn.Module,
    exp_enc: torch.Tensor,
    pos: torch.Tensor,
    dec_spk: torch.Tensor,
    dec_film: torch.Tensor,
    lf0_bias: torch.Tensor,
    f_mask: torch.Tensor | None,
    style_tokens: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Call `pred.decode_frames(...)` passing `style_tokens` when supported."""
    sig = inspect.signature(pred.decode_frames)
    kwargs: dict[str, Any] = {"lf0_bias": lf0_bias, "f_mask": f_mask}
    if "style_tokens" in sig.parameters:
        kwargs["style_tokens"] = style_tokens
    return pred.decode_frames(exp_enc, pos, dec_spk, dec_film, **kwargs)


def _infer_single_v06(
    pred: nn.Module,
    ids_t: torch.Tensor,
    film_pack: torch.Tensor,
    style_tokens: torch.Tensor,
    prosody_stats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run single-utterance free-running inference on `ChotuV06Predictor`."""
    return pred.infer_single(ids_t, film_pack, style_tokens, prosody_stats, gt_durs_1=None, style_dropout_p=0.0)


@torch.no_grad()
def _evaluate_split_v06(
    cloner: EndToEndVoiceCloner,
    pred: nn.Module,
    voc: nn.Module,
    ds: V04Dataset,
    indices: np.ndarray,
    spk_to_clips: dict[int, list[int]],
    ws_pt: WeSpeakerResNet34PT | None,
    utmos: nn.Module | None,
    max_clips: int = 8,
) -> dict[str, float]:
    """Evaluate zero-shot / seen synthesis via EndToEndVoiceCloner -> ChotuV06Model."""
    cloner.eval()
    pred.eval()
    voc.eval()

    utmos_l: list[float] = []
    cos_l: list[float] = []
    mcd_l: list[float] = []
    durs_all: list[np.ndarray] = []

    eval_list = indices[:max_clips] if max_clips > 0 else indices
    for ci in eval_list:
        ci_i = int(ci)
        c = ds.get_clip(ci_i)
        sid = c["speaker_id"]

        # Pick a different clip of the same speaker when available for true cross-utterance eval
        cands = spk_to_clips.get(sid, [ci_i])
        others = [x for x in cands if x != ci_i]
        ref_ci = others[0] if others else ci_i
        ref_len = min(int(ds.pcm_lens[ref_ci]), 4 * FS)
        ref_24k = ds.read_pcm_slice(int(ds.a_offs[ref_ci]), int(ds.a_lens[ref_ci]), 0, max(ref_len, FS))
        ref_16k = _resample_24k_to_16k_torch(torch.from_numpy(ref_24k).unsqueeze(0))

        cloner_out = cloner(ref_16k)
        ids_t = torch.from_numpy(c["ids"]).long().unsqueeze(0)
        durs_p, lf0, voi, mcep, bap, lat, voc_film = _infer_single_v06(
            pred,
            ids_t,
            cloner_out.film_pack,
            cloner_out.style_tokens,
            cloner_out.prosody_stats,
        )
        durs_all.append(durs_p.detach().cpu().numpy())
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
            cos_l.append(float(np.dot(emb_p, c["spk_emb"])))
        if utmos is not None and n_s >= 8000:
            utmos_l.append(float(score_utmos_full_24k(utmos, wav_p)))

    trim_memory()
    ds_st = MASAligner.dur_stats(durs_all)
    return {
        "utmos": round(float(np.mean(utmos_l)) if utmos_l else 0.0, 4),
        "spk_cos": round(float(np.mean(cos_l)) if cos_l else 0.0, 4),
        "mcd": round(float(np.mean(mcd_l)) if mcd_l else 0.0, 3),
        "max_dur": int(ds_st["max_dur"]),
        "pct_dur1": round(float(ds_st["pct_dur1"]), 2),
    }


def _evaluate_both_v06(
    cloner: EndToEndVoiceCloner,
    pred: nn.Module,
    voc: nn.Module,
    ds: V04Dataset,
    all_spk_to_clips: dict[int, list[int]],
    ws_pt: WeSpeakerResNet34PT | None,
    utmos: nn.Module | None,
    max_clips: int = 8,
) -> dict[str, Any]:
    """Evaluate both seen and unseen held-out splits."""
    ev_seen = _evaluate_split_v06(
        cloner, pred, voc, ds, ds.seen_eval_idx, all_spk_to_clips, ws_pt, utmos, max_clips=max_clips
    )
    ev_unseen = _evaluate_split_v06(
        cloner, pred, voc, ds, ds.unseen_eval_idx, all_spk_to_clips, ws_pt, utmos, max_clips=max_clips
    )
    return {
        "utmos_seen": ev_seen["utmos"],
        "spk_cos_seen": ev_seen["spk_cos"],
        "mcd_seen": ev_seen["mcd"],
        "utmos_unseen": ev_unseen["utmos"],
        "spk_cos_unseen": ev_unseen["spk_cos"],
        "mcd_unseen": ev_unseen["mcd"],
        "max_dur_unseen": ev_unseen["max_dur"],
        "pct_dur1_unseen": ev_unseen["pct_dur1"],
        "rss_mb": round(get_rss_mb(), 1),
    }


def _save_v06_ckpt(
    path: Path,
    cloner: EndToEndVoiceCloner,
    pred: nn.Module,
    voc: nn.Module,
    mas: MASAligner | None,
    disc: nn.Module | None,
    metrics: dict[str, Any],
    stage: str,
    step: int,
    elapsed_s: float,
) -> None:
    """Atomically save a Chotu TTS v0.6 checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    payload: dict[str, Any] = {
        "cloner_config": cloner.get_config() if hasattr(cloner, "get_config") else {},
        "predictor_config": pred.get_config() if hasattr(pred, "get_config") else {},
        "vocoder_config": voc.get_config() if hasattr(voc, "get_config") else {},
        "cloner_state_dict": {k: v.detach().cpu().clone() for k, v in cloner.state_dict().items()},
        "pred_state_dict": {k: v.detach().cpu().clone() for k, v in pred.state_dict().items()},
        "vocoder_state_dict": {k: v.detach().cpu().clone() for k, v in voc.state_dict().items()},
        "eval_metrics": metrics,
        "stage": stage,
        "step": step,
        "train_seconds": round(elapsed_s, 2),
    }
    if mas is not None:
        payload["mas_state_dict"] = {k: v.detach().cpu().clone() for k, v in mas.state_dict().items()}
    if disc is not None:
        payload["disc_state_dict"] = {k: v.detach().cpu().clone() for k, v in disc.state_dict().items()}
    torch.save(payload, tmp)
    tmp.replace(path)


def _run_export_subprocess(
    ckpt_path: Path,
    data_dir: Path,
    export_dir: Path,
    repo_id: str,
    space_dir: str,
    space_repo_id: str,
    upload: bool,
) -> int:
    """Spawn `export_v06.py` in an isolated subprocess so ORT never enters training RAM."""
    export_script = Path(__file__).resolve().with_name("export_v06.py")
    cmd = [
        sys.executable,
        str(export_script),
        "--ckpt",
        str(ckpt_path),
        "--data-dir",
        str(data_dir),
        "--export-dir",
        str(export_dir),
        "--repo-id",
        repo_id,
        "--space-repo-id",
        space_repo_id,
    ]
    if space_dir:
        cmd.extend(["--space-dir", space_dir])
    if not upload:
        cmd.append("--no-upload")

    print(f"[v0.6 export-subproc] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=os.environ.copy(), check=False)
    if proc.returncode != 0:
        print(f"[v0.6 export-subproc] WARNING: exited with code {proc.returncode}", flush=True)
    return proc.returncode


def train_v06_12h(cfg: V06TrainConfig) -> dict[str, Any]:
    """Run the 12-hour Chotu TTS v0.6 training pipeline (Stage 0 -> Stage 1 -> Stage 2)."""
    from chotu_tts.models.v06 import ChotuV06Config, ChotuV06Model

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
    best_ckpt = cfg.ckpt_dir / "v06_best.pt"
    latest_ckpt = cfg.ckpt_dir / "v06_latest.pt"

    ds = V04Dataset(cfg.data_dir)
    alkove_embs = _load_alkove_embs(cfg.data_dir)
    gstats = ds.meta["global_stats"]
    lf0_mean = float(gstats["log_f0_mean"])
    lf0_std = float(gstats["log_f0_std"])
    mcep_mean = np.asarray(gstats["mcep_mean"], dtype=np.float32)
    mcep_std = np.asarray(gstats["mcep_std"], dtype=np.float32)
    spk_lf0_means = _compute_speaker_lf0_means(ds, lf0_mean)
    pad_id = int(ds.meta.get("pad_id", 178))

    train_spk_to_clips = _build_speaker_clip_index(ds, ds.train_idx)
    all_spk_to_clips = _build_speaker_clip_index(ds, np.arange(len(ds.speaker_id)))

    cloner = EndToEndVoiceCloner()
    resuming = cfg.resume_ckpt is not None
    if resuming:
        if not cfg.resume_ckpt.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {cfg.resume_ckpt}")
        ck_s0 = torch.load(cfg.resume_ckpt, map_location="cpu", weights_only=False)
        if "cloner_state_dict" in ck_s0:
            cloner.load_state_dict(ck_s0["cloner_state_dict"], strict=False)
            print(f"[v0.6 resume] Loaded cloner_state_dict from {cfg.resume_ckpt}", flush=True)
        del ck_s0
        trim_memory()

    bs = 2 if cfg.smoke_test else cfg.batch_size
    crop_f = 32 if cfg.smoke_test else cfg.crop_frames
    s0_budget_s = max(0.0, cfg.s0_hours) * 3600.0
    s1_budget_s = max(0.0, cfg.s1_hours) * 3600.0
    s0_max_steps = 0 if cfg.s0_hours <= 0.0 else (2 if cfg.smoke_test else 10_000_000)
    s1_max_steps = 0 if cfg.s1_hours <= 0.0 else (2 if cfg.smoke_test else 10_000_000)
    eval_every = 2 if cfg.smoke_test else cfg.eval_every
    eval_max_clips = 1 if cfg.smoke_test else 8

    best_metrics: dict[str, Any] = {}
    best_score = -1e9

    try:
        # =====================================================================
        # STAGE 0: Train EndToEndVoiceCloner against frozen v0.5 FiLM + alkove + prosody
        # =====================================================================
        if s0_max_steps > 0 and not stop_requested:
            teacher_film_mod = _load_frozen_v05_teacher(cfg.v05_ckpt)
            cloner_params = [p for p in cloner.cloner.parameters() if p.requires_grad]
            opt_s0 = torch.optim.AdamW(cloner_params, lr=3.0e-4, betas=(0.9, 0.98), weight_decay=1e-4)

            cloner.train()
            t_s0 = time.perf_counter()
            s0_step = 0
            print(
                f"[v0.6 S0] Starting Cloner pretrain | budget={cfg.s0_hours:.2f}h | "
                f"resume={'YES' if resuming else 'NO'} | sim_first={'YES' if cfg.sim_first else 'NO'} | "
                f"teacher_v05={'YES' if teacher_film_mod is not None else 'NO'} | "
                f"alkove={'YES' if alkove_embs is not None else 'NO'} | RSS={get_rss_mb():.1f}MB",
                flush=True,
            )

            while s0_step < s0_max_steps and not stop_requested:
                if not cfg.smoke_test and (time.perf_counter() - t_s0) >= s0_budget_s:
                    break
                s0_step += 1
                prog = (
                    (s0_step / s0_max_steps)
                    if cfg.smoke_test
                    else min(1.0, (time.perf_counter() - t_s0) / max(s0_budget_s, 1.0))
                )
                cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
                opt_s0.param_groups[0]["lr"] = 3.0e-5 + (3.0e-4 - 3.0e-5) * cos_f

                cids = rng.choice(
                    ds.train_idx,
                    size=min(bs, len(ds.train_idx)),
                    replace=len(ds.train_idx) < bs,
                    p=ds.balanced_probs,
                )
                batch_spk_ids = [int(ds.speaker_id[int(ci)]) for ci in cids]
                ref_16k, _ref_cids = _sample_same_speaker_ref_audio_16k(
                    ds, cids, train_spk_to_clips, rng, min_sec=1.5, max_sec=3.0, augment=True
                )

                with torch.no_grad():
                    feats, raw_prosody = cloner.frontend(ref_16k)
                out = cloner.cloner(feats)

                l_prosody = F.mse_loss(out.prosody_stats, raw_prosody.detach())
                loss_s0 = 0.5 * l_prosody

                if teacher_film_mod is not None:
                    vv_np = np.stack([ds.spk_embs[sid] for sid in batch_spk_ids], axis=0).astype(np.float32)
                    vv_t = torch.from_numpy(vv_np)
                    with torch.no_grad():
                        t_film = concat_film_pack(*teacher_film_mod(vv_t))
                    l_film_l1 = F.l1_loss(out.film_pack, t_film)
                    l_film_cos = (1.0 - F.cosine_similarity(out.film_pack, t_film, dim=-1)).mean()
                    loss_s0 = loss_s0 + 1.5 * l_film_l1 + 0.5 * l_film_cos
                else:
                    loss_s0 = loss_s0 + 1e-3 * out.film_pack.pow(2).mean()

                if alkove_embs is not None:
                    alk_np = np.stack([alkove_embs[int(ci)] for ci in cids], axis=0)
                    alk_t = torch.from_numpy(alk_np)
                    l_alk = (1.0 - (out.spk_id * alk_t).sum(dim=-1)).mean()
                    loss_s0 = loss_s0 + 1.0 * l_alk
                    if cfg.sim_first:
                        l_alk_nce = masked_speaker_infonce_loss(
                            out.spk_id, alk_t, batch_spk_ids, temperature=cfg.infonce_temp
                        )
                        loss_s0 = loss_s0 + cfg.alkove_infonce_weight * l_alk_nce

                opt_s0.zero_grad(set_to_none=True)
                loss_s0.backward()
                torch.nn.utils.clip_grad_norm_(cloner_params, 2.0)
                opt_s0.step()

                if s0_step % 500 == 0:
                    trim_memory()
                    print(
                        f"[v0.6 S0 step {s0_step:05d}] loss={float(loss_s0.item()):.4f} "
                        f"prosody={float(l_prosody.item()):.4f} RSS={get_rss_mb():.1f}MB",
                        flush=True,
                    )

            # Persist Stage 0 cloner checkpoint so Stage 0 is never lost on restart
            s0_ckpt = cfg.ckpt_dir / "v06_s0_cloner.pt"
            s0_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "cloner_config": cloner.get_config() if hasattr(cloner, "get_config") else {},
                    "cloner_state_dict": {k: v.detach().cpu().clone() for k, v in cloner.state_dict().items()},
                    "stage": "stage0",
                    "step": s0_step,
                },
                s0_ckpt,
            )
            print(f"[v0.6 S0] DONE step={s0_step} -> saved {s0_ckpt} | RSS={get_rss_mb():.1f}MB", flush=True)

            del opt_s0, teacher_film_mod
            trim_memory()
        else:
            print(f"[v0.6 S0] Skipped (--s0-hours={cfg.s0_hours:.2f}) | RSS={get_rss_mb():.1f}MB", flush=True)

        # =====================================================================
        # STAGE 1: Joint EndToEndVoiceCloner + ChotuV06Model
        # =====================================================================
        model = ChotuV06Model(ChotuV06Config())
        pred = model.predictor
        voc = model.vocoder
        mas = MASAligner(enc_dim=96, feat_dim=N_MCEP + 2, align_dim=64, prior_scaling=1.0)
        disc = CombinedDiscriminators()

        if resuming and cfg.resume_ckpt is not None:
            ck = torch.load(cfg.resume_ckpt, map_location="cpu", weights_only=False)
            if "pred_state_dict" in ck:
                pred.load_state_dict(ck["pred_state_dict"], strict=False)
            if "vocoder_state_dict" in ck:
                voc.load_state_dict(ck["vocoder_state_dict"], strict=False)
            if "mas_state_dict" in ck:
                mas.load_state_dict(ck["mas_state_dict"], strict=False)
            if "disc_state_dict" in ck:
                disc.load_state_dict(ck["disc_state_dict"], strict=False)
            # Keep pred.lf0_mean / lf0_std / mcep_mean / mcep_std from resumed checkpoint
            if hasattr(pred, "lf0_mean"):
                lf0_mean = float(pred.lf0_mean.item())
            if hasattr(pred, "lf0_std"):
                lf0_std = float(pred.lf0_std.item())
            if hasattr(pred, "mcep_mean"):
                mcep_mean = pred.mcep_mean.detach().cpu().numpy().astype(np.float32)
            if hasattr(pred, "mcep_std"):
                mcep_std = pred.mcep_std.detach().cpu().numpy().astype(np.float32)
            spk_lf0_means = _compute_speaker_lf0_means(ds, lf0_mean)
            print(
                f"[v0.6 S1] Resumed pred/voc/mas/disc from {cfg.resume_ckpt} "
                f"(preserved lf0_mean={lf0_mean:.4f}, lf0_std={lf0_std:.4f})",
                flush=True,
            )
            del ck
            trim_memory()
        else:
            if cfg.v05_ckpt is not None and cfg.v05_ckpt.is_file():
                model.warmstart_from_v05(cfg.v05_ckpt)
                print(f"[v0.6 S1] Warm-started ChotuV06Model from {cfg.v05_ckpt}", flush=True)

            # Apply dataset meta.json global stats AFTER any v0.5 warmstart (not when resuming)
            with torch.no_grad():
                if hasattr(pred, "lf0_mean"):
                    pred.lf0_mean.fill_(lf0_mean)
                if hasattr(pred, "lf0_std"):
                    pred.lf0_std.fill_(lf0_std)
                if hasattr(pred, "mcep_mean"):
                    pred.mcep_mean.copy_(torch.from_numpy(mcep_mean))
                if hasattr(pred, "mcep_std"):
                    pred.mcep_std.copy_(torch.from_numpy(mcep_std))

            if cfg.v05_ckpt is not None and cfg.v05_ckpt.is_file():
                ck = torch.load(cfg.v05_ckpt, map_location="cpu", weights_only=False)
                if "mas_state_dict" in ck:
                    mas.load_state_dict(ck["mas_state_dict"], strict=False)
                if "disc_state_dict" in ck:
                    disc.load_state_dict(ck["disc_state_dict"], strict=False)
                del ck
                trim_memory()

        for p in mas.parameters():
            p.requires_grad_(False)
        mas.eval()

        # Pure-PyTorch WeSpeaker (ZERO onnxruntime!) and optional UTMOS22Strong
        ws_pt: WeSpeakerResNet34PT | None = None
        ws_onnx_path = cfg.data_dir / WESPEAKER_FILE
        if ws_onnx_path.is_file() and not cfg.smoke_test:
            ws_pt = WeSpeakerResNet34PT(onnx_path=ws_onnx_path, orig_sr=FS, freeze=True)
        utmos = None if cfg.smoke_test else load_utmos_bf16()

        criterion = OvernightLoss(sr=FS)

        cloner_params = [p for p in cloner.cloner.parameters() if p.requires_grad]
        pred_params = list(pred.parameters())
        voc_params = list(voc.parameters())
        for p in cloner_params + pred_params + voc_params:
            p.requires_grad_(True)

        opt_g = torch.optim.AdamW(
            [
                {"params": voc_params, "lr": 6.0e-5},
                {"params": pred_params, "lr": 4.0e-5},
                {"params": cloner_params, "lr": 8.0e-5},
            ],
            betas=(0.8, 0.99),
            weight_decay=1e-4,
        )
        opt_d = torch.optim.AdamW(disc.parameters(), lr=1.2e-4, betas=(0.8, 0.99), weight_decay=1e-4)

        cloner.train()
        pred.train()
        voc.train()
        disc.train()

        t_s1 = time.perf_counter()
        t_log = t_s1
        s1_step = 0
        log_steps = 0
        log_g_sum = 0.0
        log_ws_cos_sum = 0.0
        log_ws_cnt = 0
        log_nce_sum = 0.0
        log_nce_cnt = 0
        log_alk_sum = 0.0
        log_alk_cnt = 0
        log_mos_sum = 0.0
        log_mos_cnt = 0
        wav_spk_every = max(1, cfg.wav_spk_every)
        wav_spk_offset = cfg.wav_spk_offset % wav_spk_every
        utmos_every = max(1, cfg.utmos_every)

        print(
            f"[v0.6 S1] Starting Joint E2E training | budget={cfg.s1_hours:.2f}h | "
            f"sim_first={'YES' if cfg.sim_first else 'NO'} | "
            f"wav_spk_every={wav_spk_every} (w={cfg.wav_spk_weight:.2f}) | "
            f"utmos_every={utmos_every} (w={cfg.utmos_weight:.2f}) | "
            f"f0_spk_w={cfg.f0_spk_weight:.2f} | "
            f"ws_pt={'YES' if ws_pt is not None else 'NO'} | utmos={'YES' if utmos is not None else 'NO'} | "
            f"RSS={get_rss_mb():.1f}MB",
            flush=True,
        )

        while s1_step < s1_max_steps and not stop_requested:
            if not cfg.smoke_test and (time.perf_counter() - t_s1) >= s1_budget_s:
                break
            s1_step += 1
            prog = (
                (s1_step / s1_max_steps)
                if cfg.smoke_test
                else min(1.0, (time.perf_counter() - t_s1) / max(s1_budget_s, 1.0))
            )
            cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_g.param_groups[0]["lr"] = 8.0e-6 + (6.0e-5 - 8.0e-6) * cos_f
            opt_g.param_groups[1]["lr"] = 5.0e-6 + (4.0e-5 - 5.0e-6) * cos_f
            opt_g.param_groups[2]["lr"] = 1.0e-5 + (8.0e-5 - 1.0e-5) * cos_f
            opt_d.param_groups[0]["lr"] = 2.0e-5 + (1.2e-4 - 2.0e-5) * cos_f

            cids = rng.choice(
                ds.train_idx,
                size=min(bs, len(ds.train_idx)),
                replace=len(ds.train_idx) < bs,
                p=ds.balanced_probs,
            )
            bs_cur = len(cids)
            fb = prepare_full_batch(ds, cids, pad_id, lf0_mean, lf0_std, mcep_mean, mcep_std, rng, noise_std=0.02)
            batch_spk_ids = [int(c["speaker_id"]) for c in fb["clips"]]
            lf0_spk_tgt = torch.tensor([spk_lf0_means[sid] for sid in batch_spk_ids], dtype=torch.float32)

            ref_16k, _ = _sample_same_speaker_ref_audio_16k(
                ds, cids, train_spk_to_clips, rng, min_sec=1.5, max_sec=3.0, augment=True
            )
            with torch.no_grad():
                feats, raw_prosody = cloner.frontend(ref_16k)
            cloner_out = cloner.cloner(feats)

            enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = pred.unpack_conditioning(
                cloner_out.film_pack, prosody_stats=cloner_out.prosody_stats
            )

            # 30% per-sample style-token dropout
            st_mask = (torch.rand((bs_cur, 1, 1), device=cloner_out.style_tokens.device) > cfg.style_dropout).float()
            style_used = cloner_out.style_tokens * st_mask

            enc, log_dur_p = pred.encode_phonemes(fb["ids"], enc_spk, p_mask=fb["p_mask"], dur_bias=dur_bias)

            with torch.no_grad():
                log_p = mas.log_prob_matrix(enc, fb["ac_feats"], p_lens=fb["p_lens"], f_lens=fb["f_lens"], prior_weight=1.0)
                durs_list = mas.viterbi_mas(log_p, fb["p_lens"], fb["f_lens"])

            pm = fb["p_mask"]
            d_gt = torch.ones_like(log_dur_p)
            for bi, d_arr in enumerate(durs_list):
                d_gt[bi, : len(d_arr)] = torch.from_numpy(d_arr.astype(np.float32))
            l_dur = (((log_dur_p - torch.log(d_gt.clamp(min=1.0))) ** 2) * pm).sum() / pm.sum().clamp(min=1.0)

            cb = build_crop_tensors(ds, fb["clips"], durs_list, crop_f=crop_f, lf0_mean=lf0_mean, rng=rng)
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

            # 50% GT-feature Vocoder anchoring every step
            wav_gt_voc = voc(cb["lf0"], cb["v"], cb["mcep"], cb["bap"], None, voc_film)
            sc_gt, mag_gt, mel80_gt, _, _, _, _, _ = criterion(wav_gt_voc, wav_gt)
            l_gt_anchor = 0.5 * mel80_gt + 0.5 * (sc_gt + mag_gt)

            if s1_step % 2 == 1:
                opt_d.zero_grad(set_to_none=True)
                dr_o, _ = disc(wav_gt, lm512_t.detach(), lm1024_t.detach())
                df_o, _ = disc(wav_pred.detach(), lm512_p.detach(), lm1024_p.detach())
                d_loss = 0.5 * sum(torch.mean((r - 1.0) ** 2) + torch.mean(f**2) for r, f in zip(dr_o, df_o)) / len(dr_o)
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
                opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            with torch.no_grad():
                _, r_feats = disc(wav_gt, lm512_t.detach(), lm1024_t.detach())
            f_outs, f_feats = disc(wav_pred, lm512_p, lm1024_p)
            adv = sum(torch.mean((fo - 1.0) ** 2) for fo in f_outs) / len(f_outs)
            fm_l = sum(F.l1_loss(ff, rf.detach()) for ff, rf in zip(f_feats, r_feats)) / len(f_feats)
            gan_w = min(1.0, s1_step / 100.0)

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
                + cfg.f0_spk_weight * l_f0_spk
                + 0.3 * l_bap
                + 0.2 * l_voi
                + 0.3 * l_dur
                + 0.2 * l_prosody
                + 1e-3 * l_lat_l2
                + gan_w * (0.15 * adv + 0.5 * fm_l)
            )

            # Alkove distillation (cosine + masked speaker InfoNCE when sim_first)
            if alkove_embs is not None:
                alk_np = np.stack([alkove_embs[int(ci)] for ci in cids], axis=0)
                alk_t = torch.from_numpy(alk_np)
                l_alk = (1.0 - (cloner_out.spk_id * alk_t).sum(dim=-1)).mean()
                g_loss = g_loss + cfg.alkove_weight * l_alk
                log_alk_sum += float(l_alk.item())
                log_alk_cnt += 1
                if cfg.sim_first:
                    l_alk_nce = masked_speaker_infonce_loss(
                        cloner_out.spk_id, alk_t, batch_spk_ids, temperature=cfg.infonce_temp
                    )
                    g_loss = g_loss + cfg.alkove_infonce_weight * l_alk_nce
                    log_nce_sum += float(l_alk_nce.item())
                    log_nce_cnt += 1

            # WavWeSpeaker similarity-first loss (cosine + 0.5 * masked speaker InfoNCE)
            if ws_pt is not None and (s1_step % wav_spk_every == wav_spk_offset):
                emb_pred = ws_pt(wav_pred)
                emb_ref = fb["voice_vec"]
                ws_cos = F.cosine_similarity(emb_pred, emb_ref, dim=-1).mean()
                l_wav_cos = 1.0 - ws_cos
                if cfg.sim_first:
                    l_wav_nce = masked_speaker_infonce_loss(
                        emb_pred, emb_ref, batch_spk_ids, temperature=cfg.infonce_temp
                    )
                    l_wav_spk = l_wav_cos + 0.5 * l_wav_nce
                    log_nce_sum += float(l_wav_nce.item())
                    log_nce_cnt += 1
                else:
                    l_wav_spk = l_wav_cos
                g_loss = g_loss + cfg.wav_spk_weight * l_wav_spk
                log_ws_cos_sum += float(ws_cos.item())
                log_ws_cnt += 1

            # Moderate UTMOS quality anchor (staggered on multiples of utmos_every)
            if utmos is not None and (s1_step % utmos_every == 0):
                bi = int(rng.integers(0, bs_cur))
                mos = forward_utmos_diff(utmos, wav_pred[bi : bi + 1], 16000)
                g_loss = g_loss + cfg.utmos_weight * F.relu(4.5 - mos)
                log_mos_sum += float(mos.item())
                log_mos_cnt += 1

            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(voc_params + pred_params + cloner_params, 2.0)
            opt_g.step()

            log_steps += 1
            log_g_sum += float(g_loss.item())

            if s1_step % 100 == 0:
                now = time.perf_counter()
                elapsed_m = (now - t_s1) / 60.0
                sps = log_steps / max(now - t_log, 1e-6)
                avg_g = log_g_sum / max(log_steps, 1)
                avg_ws = log_ws_cos_sum / log_ws_cnt if log_ws_cnt > 0 else 0.0
                avg_nce = log_nce_sum / log_nce_cnt if log_nce_cnt > 0 else 0.0
                avg_alk = log_alk_sum / log_alk_cnt if log_alk_cnt > 0 else 0.0
                avg_mos = log_mos_sum / log_mos_cnt if log_mos_cnt > 0 else 0.0
                print(
                    f"[v0.6 S1 step {s1_step:05d} | {elapsed_m:5.1f}m] {sps:.2f} step/s | "
                    f"g={avg_g:.3f} ws_cos={avg_ws:.3f} infonce={avg_nce:.3f} "
                    f"alk={avg_alk:.3f} mos={avg_mos:.2f} RSS={get_rss_mb():.1f}MB",
                    flush=True,
                )
                t_log = now
                log_steps = 0
                log_g_sum = 0.0
                log_ws_cos_sum = 0.0
                log_ws_cnt = 0
                log_nce_sum = 0.0
                log_nce_cnt = 0
                log_alk_sum = 0.0
                log_alk_cnt = 0
                log_mos_sum = 0.0
                log_mos_cnt = 0

            if s1_step % 500 == 0:
                trim_memory()

            if s1_step % eval_every == 0 or s1_step == s1_max_steps or stop_requested:
                ev = _evaluate_both_v06(
                    cloner, pred, voc, ds, all_spk_to_clips, ws_pt, utmos, max_clips=eval_max_clips
                )
                score = 0.45 * ev["utmos_seen"] + 0.45 * ev["utmos_unseen"] + 0.50 * ev["spk_cos_unseen"]
                elapsed = time.perf_counter() - t_global
                _save_v06_ckpt(latest_ckpt, cloner, pred, voc, mas, disc, ev, "stage1", s1_step, elapsed)
                if score > best_score or not best_ckpt.is_file():
                    best_score = score
                    best_metrics = ev
                    _save_v06_ckpt(best_ckpt, cloner, pred, voc, mas, disc, ev, "stage1", s1_step, elapsed)

                print(
                    f"[v0.6 S1 step {s1_step:05d}] seen_utmos={ev['utmos_seen']:.3f} "
                    f"unseen_utmos={ev['utmos_unseen']:.3f} unseen_cos={ev['spk_cos_unseen']:.3f} "
                    f"unseen_mcd={ev['mcd_unseen']:.2f}dB score={score:.3f} RSS={ev['rss_mb']:.1f}MB",
                    flush=True,
                )

                # Opt-in mid-training export only (disabled by default to prevent fork()+OpenMP deadlocks)
                if cfg.export_mid_train and not cfg.smoke_test:
                    _run_export_subprocess(
                        ckpt_path=best_ckpt,
                        data_dir=cfg.data_dir,
                        export_dir=cfg.export_dir,
                        repo_id=cfg.repo_id,
                        space_dir=cfg.space_dir,
                        space_repo_id=cfg.space_repo_id,
                        upload=False,
                    )

                cloner.train()
                pred.train()
                voc.train()
                disc.train()
    finally:
        ds.close()

    # =========================================================================
    # STAGE 2: Final Auto-Export & Upload (isolated subprocess with HF_TOKEN)
    # =========================================================================
    trim_memory()
    if best_ckpt.is_file() and not cfg.smoke_test:
        _run_export_subprocess(
            ckpt_path=best_ckpt,
            data_dir=cfg.data_dir,
            export_dir=cfg.export_dir,
            repo_id=cfg.repo_id,
            space_dir=cfg.space_dir,
            space_repo_id=cfg.space_repo_id,
            upload=not cfg.no_upload,
        )

    return {
        "best_ckpt": str(best_ckpt),
        "latest_ckpt": str(latest_ckpt),
        "export_dir": str(cfg.export_dir),
        "best_metrics": best_metrics,
        "elapsed_s": round(time.perf_counter() - t_global, 2),
    }


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="12-hour 2-CPU Trainer & Auto-Exporter for Chotu TTS v0.6.")
    ap.add_argument("--data-dir", type=Path, default=Path("data/v04_data"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/v06"))
    ap.add_argument("--export-dir", type=Path, default=Path("exports/chotu_v06"))
    ap.add_argument("--v05-ckpt", type=Path, default=None, help="Path to v05r_best.pt for FiLM teacher & warmstart.")
    ap.add_argument("--resume", type=Path, default=None, help="Path to existing v0.6 checkpoint to resume from.")
    ap.add_argument("--repo-id", type=str, default="KingNish/Chotu-TTS-v0.6")
    ap.add_argument("--space-dir", type=str, default="")
    ap.add_argument("--space-repo-id", type=str, default="KingNish/Chotu-TTS")
    ap.add_argument("--s0-hours", type=float, default=1.5)
    ap.add_argument("--s1-hours", type=float, default=10.5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--crop-frames", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--sim-first", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--wav-spk-every", type=int, default=2)
    ap.add_argument("--wav-spk-weight", type=float, default=3.0)
    ap.add_argument("--utmos-weight", type=float, default=0.8)
    ap.add_argument("--f0-spk-weight", type=float, default=1.5)
    ap.add_argument("--infonce-temp", type=float, default=0.07)
    ap.add_argument("--export-mid-train", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args(argv)

    train_v06_12h(
        V06TrainConfig(
            data_dir=args.data_dir,
            ckpt_dir=args.ckpt_dir,
            export_dir=args.export_dir,
            v05_ckpt=args.v05_ckpt,
            resume_ckpt=args.resume,
            repo_id=args.repo_id,
            space_dir=args.space_dir,
            space_repo_id=args.space_repo_id,
            s0_hours=args.s0_hours,
            s1_hours=args.s1_hours,
            batch_size=args.batch_size,
            crop_frames=args.crop_frames,
            eval_every=args.eval_every,
            sim_first=args.sim_first,
            wav_spk_every=args.wav_spk_every,
            wav_spk_weight=args.wav_spk_weight,
            utmos_weight=args.utmos_weight,
            f0_spk_weight=args.f0_spk_weight,
            infonce_temp=args.infonce_temp,
            export_mid_train=args.export_mid_train,
            threads=args.threads,
            seed=args.seed,
            no_upload=args.no_upload,
            smoke_test=args.smoke_test,
        )
    )


if __name__ == "__main__":
    main()


__all__ = ["V06TrainConfig", "masked_speaker_infonce_loss", "train_v06_12h", "main"]
