"""3-Stage Replan trainer for Chotu TTS v0.5 (1.12M d_dec=192 zero-shot streaming TTS).

Refactored from `tiny/train_chotu_v05_replan.py`:
  - Stage 0: Clean Multi-Speaker GT Vocoder pretrain (`voc` + `pred.shared_film`, `lat=None`,
             Mel80 + STFT + Multi-Res GAN + UTMOS every 4 steps `w=1.4`).
  - Stage 1: Frozen-vocoder Sharp Predictor training (`pred` + `MASAligner` + `spk_aux_head`,
             50% per-sample `lat` dropout + `1e-3` lat L2 + heavy direct acoustic supervision).
  - Stage 2: 50% GT-anchored Joint E2E + Multi-Res GAN + staggered UTMOS (`step % 4 == 0`, `w=1.4`)
             + differentiable WavWeSpeaker (`step % 4 == 2`, `w=1.5`).
"""

from __future__ import annotations

import argparse
import math
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chotu_tts.core.aligner import MASAligner
from chotu_tts.train.data import (
    FS,
    HOP,
    N_BAP,
    N_MCEP,
    VOICE_DIM,
    WESPEAKER_FILE,
    V04Dataset,
    build_crop_tensors,
    prepare_full_batch,
    sample_gt_voc_batch,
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
from chotu_tts.train.v04 import evaluate_both_splits, save_v04_ckpt


@dataclass
class V05TrainConfig:
    """Configuration for Chotu TTS v0.5 3-Stage Replan training."""

    data_dir: Path = Path("data/v04_data")
    ckpt_dir: Path = Path("checkpoints/v05")
    v03_ckpt: Path | None = None
    max_hours: float = 12.0
    s0_hours: float = 1.5
    s1_hours: float = 2.5
    s2_hours: float = 8.0
    s0_max_steps: int = 10_000_000
    s1_max_steps: int = 10_000_000
    s2_max_steps: int = 10_000_000
    batch_size: int = 4
    crop_frames: int = 64
    eval_every: int = 2000
    smoke_test: bool = False
    threads: int = 2
    seed: int = 42


def compute_speaker_lf0_means(ds: V04Dataset, global_lf0_mean: float) -> np.ndarray:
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


def warmstart_voc_exact(voc: nn.Module, v03_voc_sd: dict[str, torch.Tensor]) -> tuple[int, int]:
    """Copy exact-shape tensors from a v0.3 vocoder state_dict."""
    own_sd = voc.state_dict()
    loaded = 0
    with torch.no_grad():
        for k, dst in own_sd.items():
            if k in v03_voc_sd and v03_voc_sd[k].shape == dst.shape:
                dst.copy_(v03_voc_sd[k])
                loaded += 1
    return loaded, len(own_sd)


@torch.no_grad()
def evaluate_gt_vocoder(
    pred: nn.Module,
    voc: nn.Module,
    ds: V04Dataset,
    criterion: OvernightLoss,
    utmos: nn.Module | None = None,
    max_clips: int = 12,
) -> dict[str, float]:
    """Evaluate GT copy-synth (lat=0) across seen + unseen eval clips."""
    pred.eval()
    voc.eval()
    half = max(1, max_clips // 2)
    eval_ids = np.concatenate([ds.seen_eval_idx[:half], ds.unseen_eval_idx[:half]])
    utmos_l, rms_l, peak_l, mel_l = [], [], [], []

    for ci in eval_ids:
        c = ds.get_clip(int(ci))
        vv_t = torch.from_numpy(c["spk_emb"]).unsqueeze(0)
        _, _, _, voc_film, _, _ = pred.shared_film(vv_t)
        lf0_t = torch.from_numpy(c["lf0"].copy()).unsqueeze(0)
        v_t = torch.from_numpy(c["v"].copy()).unsqueeze(0)
        mcep_t = torch.from_numpy(c["mcep"].copy()).unsqueeze(0)
        bap_t = torch.from_numpy(c["bap"].copy()).unsqueeze(0)

        wav_p = voc(lf0_t, v_t, mcep_t, bap_t, None, voc_film)
        wav_np = wav_p.squeeze(0).cpu().numpy()
        rms_l.append(float(np.sqrt(np.mean(wav_np**2))))
        peak_l.append(float(np.max(np.abs(wav_np))))

        n_s = len(wav_np)
        gt_np = ds.read_pcm_slice(c["a_off"], c["a_len"], 0, min(n_s, c["pcm_len"]))
        n_min = min(len(gt_np), n_s)
        if n_min >= HOP * 4:
            _, _, mel80, _, _, _, _, _ = criterion(wav_p[:, :n_min], torch.from_numpy(gt_np[:n_min]).unsqueeze(0))
            mel_l.append(float(mel80.item()))
        if utmos is not None and n_s >= 8000:
            utmos_l.append(float(score_utmos_full_24k(utmos, wav_p)))

    trim_memory()
    return {
        "gt_utmos": round(float(np.mean(utmos_l)) if utmos_l else 0.0, 4),
        "gt_mel80": round(float(np.mean(mel_l)) if mel_l else 0.0, 4),
        "gt_rms": round(float(np.mean(rms_l)) if rms_l else 0.0, 4),
        "gt_peak": round(float(np.max(peak_l)) if peak_l else 0.0, 4),
    }


def train_v05(cfg: V05TrainConfig) -> dict[str, Any]:
    """Run Chotu TTS v0.5 3-Stage Replan training (Stage 0 -> Stage 1 -> Stage 2)."""
    from chotu_tts.models.v05 import ChotuV05Config, ChotuV05Model

    stop_requested = False

    def _on_sig(signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    try:
        signal.signal(signal.SIGTERM, _on_sig)
        signal.signal(signal.SIGINT, _on_sig)
    except ValueError:
        pass

    torch.set_num_threads(max(1, cfg.threads))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    t_global = time.perf_counter()

    ds = V04Dataset(cfg.data_dir)
    gstats = ds.meta["global_stats"]
    lf0_mean = float(gstats["log_f0_mean"])
    lf0_std = float(gstats["log_f0_std"])
    mcep_mean = np.asarray(gstats["mcep_mean"], dtype=np.float32)
    mcep_std = np.asarray(gstats["mcep_std"], dtype=np.float32)
    spk_lf0_means = compute_speaker_lf0_means(ds, lf0_mean)

    model = ChotuV05Model(ChotuV05Config())
    pred = model.predictor
    voc = model.vocoder
    mas = MASAligner(enc_dim=96, feat_dim=N_MCEP + 2, align_dim=64, prior_scaling=1.0)
    spk_aux_head = nn.Sequential(nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, VOICE_DIM))

    if cfg.v03_ckpt and cfg.v03_ckpt.is_file():
        v03_ck = torch.load(cfg.v03_ckpt, map_location="cpu", weights_only=False)
        if "vocoder_state_dict" in v03_ck:
            loaded, total = warmstart_voc_exact(voc, v03_ck["vocoder_state_dict"])
            print(f"[v0.5 init] Warm-started vocoder {loaded}/{total} tensors from {cfg.v03_ckpt}", flush=True)
        del v03_ck
        trim_memory()

    # Copy v04 meta.json stats AFTER any warm-start
    with torch.no_grad():
        if hasattr(pred, "lf0_mean"):
            pred.lf0_mean.fill_(lf0_mean)
        if hasattr(pred, "lf0_std"):
            pred.lf0_std.fill_(lf0_std)
        if hasattr(pred, "mcep_mean"):
            pred.mcep_mean.copy_(torch.from_numpy(mcep_mean))
        if hasattr(pred, "mcep_std"):
            pred.mcep_std.copy_(torch.from_numpy(mcep_std))

    ws_pt: nn.Module | None = None
    ws_onnx = cfg.data_dir / WESPEAKER_FILE
    if ws_onnx.is_file():
        try:
            from chotu_tts.core.wespeaker import WeSpeakerResNet34PT

            ws_pt = WeSpeakerResNet34PT(ws_onnx, orig_sr=FS)
        except Exception:
            ws_pt = None

    utmos = load_utmos_bf16()
    disc = CombinedDiscriminators()
    criterion = OvernightLoss()

    cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = cfg.ckpt_dir / "v05r_best.pt"
    latest_ckpt = cfg.ckpt_dir / "v05r_latest.pt"
    pad_id = int(getattr(pred, "pad_id", 178))

    if cfg.smoke_test:
        s0_budget_s = s1_budget_s = s2_budget_s = 1e9
        s0_max, s1_max, s2_max = 12, 12, 12
        eval_every = 12
        eval_max_clips = 4
    else:
        total_h = cfg.s0_hours + cfg.s1_hours + cfg.s2_hours
        scale = min(1.0, cfg.max_hours / max(total_h, 1e-6))
        s0_budget_s = cfg.s0_hours * scale * 3600.0
        s1_budget_s = cfg.s1_hours * scale * 3600.0
        s2_budget_s = cfg.s2_hours * scale * 3600.0
        s0_max, s1_max, s2_max = cfg.s0_max_steps, cfg.s1_max_steps, cfg.s2_max_steps
        eval_every = cfg.eval_every
        eval_max_clips = 20

    bs = min(cfg.batch_size, len(ds.train_idx))
    crop_f = cfg.crop_frames
    opt_d = torch.optim.AdamW(disc.parameters(), lr=1.5e-4, betas=(0.8, 0.99), weight_decay=1e-4)
    best_score = -1e9
    best_metrics: dict[str, Any] = {}

    try:
        # =====================================================================
        # STAGE 0: Clean Multi-Speaker GT Vocoder Pretrain (lat=None)
        # =====================================================================
        for p in pred.parameters():
            p.requires_grad_(False)
        for p in pred.shared_film.parameters():
            p.requires_grad_(True)
        for p in voc.parameters():
            p.requires_grad_(True)
        for p in mas.parameters():
            p.requires_grad_(False)
        for p in spk_aux_head.parameters():
            p.requires_grad_(False)

        s0_g_params = list(voc.parameters()) + list(pred.shared_film.parameters())
        opt_s0 = torch.optim.AdamW(
            [{"params": list(voc.parameters()), "lr": 1.0e-4}, {"params": list(pred.shared_film.parameters()), "lr": 2.0e-4}],
            betas=(0.8, 0.99),
            weight_decay=1e-4,
        )
        voc.train()
        pred.shared_film.train()
        disc.train()
        t_s0 = time.perf_counter()
        s0_step = 0
        while s0_step < s0_max and not stop_requested:
            if not cfg.smoke_test and (time.perf_counter() - t_s0) >= s0_budget_s:
                break
            s0_step += 1
            prog = (s0_step / s0_max) if cfg.smoke_test else min(1.0, (time.perf_counter() - t_s0) / max(s0_budget_s, 1.0))
            cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_s0.param_groups[0]["lr"] = 2.0e-5 + (1.0e-4 - 2.0e-5) * cos_f
            opt_s0.param_groups[1]["lr"] = 4.0e-5 + (2.0e-4 - 4.0e-5) * cos_f
            opt_d.param_groups[0]["lr"] = 3.0e-5 + (1.5e-4 - 3.0e-5) * cos_f

            cids = rng.choice(ds.train_idx, size=bs, replace=False, p=ds.balanced_probs)
            gb = sample_gt_voc_batch(ds, cids, crop_f=crop_f, lf0_mean=lf0_mean, rng=rng, noise_std=0.03)
            _, _, _, voc_film, _, _ = pred.shared_film(gb["voice_vec"])

            wav_pred = voc(gb["lf0"], gb["v"], gb["mcep"], gb["bap"], None, voc_film)
            wav_gt = gb["wav"]
            sc, mag, mel80, band, lm512_p, lm512_t, lm1024_p, lm1024_t = criterion(wav_pred, wav_gt)

            if s0_step % 2 == 1:
                opt_d.zero_grad(set_to_none=True)
                dr_o, _ = disc(wav_gt, lm512_t.detach(), lm1024_t.detach())
                df_o, _ = disc(wav_pred.detach(), lm512_p.detach(), lm1024_p.detach())
                d_loss = 0.5 * sum(torch.mean((r - 1.0) ** 2) + torch.mean(f**2) for r, f in zip(dr_o, df_o)) / len(dr_o)
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
                opt_d.step()

            opt_s0.zero_grad(set_to_none=True)
            with torch.no_grad():
                _, r_feats = disc(wav_gt, lm512_t.detach(), lm1024_t.detach())
            f_outs, f_feats = disc(wav_pred, lm512_p, lm1024_p)
            adv = sum(torch.mean((fo - 1.0) ** 2) for fo in f_outs) / len(f_outs)
            fm_l = sum(F.l1_loss(ff, rf.detach()) for ff, rf in zip(f_feats, r_feats)) / len(f_feats)
            gan_w = min(1.0, s0_step / 100.0)
            g_loss = sc + mag + 2.0 * mel80 + 0.5 * band + 0.5 * F.l1_loss(wav_pred, wav_gt) + gan_w * (0.15 * adv + 0.5 * fm_l)
            if utmos is not None and s0_step % 4 == 0:
                bi = int(rng.integers(0, bs))
                mos = forward_utmos_diff(utmos, wav_pred[bi : bi + 1], 16000)
                g_loss = g_loss + 1.4 * F.relu(4.5 - mos)

            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(s0_g_params, 2.0)
            opt_s0.step()
            if s0_step % 25 == 0:
                trim_memory()
            if s0_step % eval_every == 0 or s0_step == s0_max:
                ev0 = evaluate_gt_vocoder(pred, voc, ds, criterion, utmos=utmos, max_clips=eval_max_clips)
                save_v04_ckpt(latest_ckpt, pred, voc, mas, ev0, "stage0", s0_step, time.perf_counter() - t_global, spk_aux_head=spk_aux_head, disc=disc)
                voc.train()
                pred.shared_film.train()
                disc.train()
        del opt_s0
        trim_memory()

        # =====================================================================
        # STAGE 1: Frozen-Vocoder Sharp Predictor + MASAligner + 50% Lat Dropout
        # =====================================================================
        for p in voc.parameters():
            p.requires_grad_(False)
        voc.eval()
        for p in pred.parameters():
            p.requires_grad_(True)
        for p in mas.parameters():
            p.requires_grad_(True)
        for p in spk_aux_head.parameters():
            p.requires_grad_(True)

        pred_params = list(pred.parameters())
        mas_params = list(mas.parameters())
        aux_params = list(spk_aux_head.parameters())
        opt_s1 = torch.optim.AdamW(
            [{"params": pred_params, "lr": 3.0e-4}, {"params": mas_params, "lr": 5.0e-4}, {"params": aux_params, "lr": 3.0e-4}],
            betas=(0.9, 0.98),
            weight_decay=1e-4,
        )
        pred.train()
        mas.train()
        spk_aux_head.train()
        t_s1 = time.perf_counter()
        s1_step = 0
        while s1_step < s1_max and not stop_requested:
            if not cfg.smoke_test and (time.perf_counter() - t_s1) >= s1_budget_s:
                break
            s1_step += 1
            prog = (s1_step / s1_max) if cfg.smoke_test else min(1.0, (time.perf_counter() - t_s1) / max(s1_budget_s, 1.0))
            cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_s1.param_groups[0]["lr"] = 5.0e-5 + (3.0e-4 - 5.0e-5) * cos_f
            opt_s1.param_groups[1]["lr"] = 8.0e-5 + (5.0e-4 - 8.0e-5) * cos_f
            opt_s1.param_groups[2]["lr"] = 5.0e-5 + (3.0e-4 - 5.0e-5) * cos_f

            cids = rng.choice(ds.train_idx, size=bs, replace=False, p=ds.balanced_probs)
            fb = prepare_full_batch(ds, cids, pad_id, lf0_mean, lf0_std, mcep_mean, mcep_std, rng, noise_std=0.03)
            lf0_spk_tgt = torch.tensor([spk_lf0_means[c["speaker_id"]] for c in fb["clips"]], dtype=torch.float32)

            enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = pred.shared_film(fb["voice_vec"])
            enc, log_dur_p = pred.encode_phonemes(fb["ids"], enc_spk, p_mask=fb["p_mask"], dur_bias=dur_bias)

            log_p = mas.log_prob_matrix(enc, fb["ac_feats"], p_lens=fb["p_lens"], f_lens=fb["f_lens"], prior_weight=1.0)
            l_mas = mas.forward_sum_loss(log_p, fb["p_lens"], fb["f_lens"])
            with torch.no_grad():
                durs_list = mas.viterbi_mas(log_p, fb["p_lens"], fb["f_lens"])

            pm = fb["p_mask"]
            d_gt = torch.ones_like(log_dur_p)
            for bi, d_arr in enumerate(durs_list):
                d_gt[bi, : len(d_arr)] = torch.from_numpy(d_arr.astype(np.float32))
            l_dur = (((log_dur_p - torch.log(d_gt.clamp(min=1.0))) ** 2) * pm).sum() / pm.sum().clamp(min=1.0)

            cb = build_crop_tensors(ds, fb["clips"], durs_list, crop_f=crop_f, lf0_mean=lf0_mean, rng=rng)
            b_idx = torch.arange(bs).unsqueeze(1)
            exp_enc = enc[b_idx, cb["p2f"], :]
            lf0_p, v_log_p, mcep_p, bap_p, lat_p, h_dec = pred.decode_frames(
                exp_enc, cb["pos"], dec_spk, dec_film, lf0_bias=lf0_bias, f_mask=cb["f_mask"]
            )

            fm = cb["f_mask"]
            fm3 = fm.unsqueeze(-1)
            fm_sum = fm.sum().clamp(min=1.0)
            vm = (cb["v"] > 0.5).float() * fm

            # 50% per-sample latent dropout + 1e-3 L2 penalty
            lat_mask = (torch.rand((bs, 1, 1), device=lat_p.device) > 0.5).float()
            lat_used = lat_p * lat_mask
            l_lat_l2 = lat_p.pow(2).mean()

            l_mcep = (torch.abs(mcep_p - cb["mcep"]) * fm3).sum() / (fm_sum * N_MCEP)
            l_c0 = (torch.abs(mcep_p[:, :, 0] - cb["mcep"][:, :, 0]) * fm).sum() / fm_sum
            l_f0 = (torch.abs(lf0_p - cb["lf0"]) * vm).sum() / vm.sum().clamp(min=1.0)
            l_bap = (torch.abs(bap_p - cb["bap"]) * fm3).sum() / (fm_sum * N_BAP)
            l_voi = (F.binary_cross_entropy_with_logits(v_log_p, cb["v"], reduction="none") * fm).sum() / fm_sum
            l_f0_spk = F.l1_loss(pred.lf0_mean + lf0_bias.squeeze(-1), lf0_spk_tgt)

            h_pool = (h_dec * fm3).sum(dim=1) / fm.sum(dim=1, keepdim=True).clamp(min=1.0)
            spk_pred = F.normalize(spk_aux_head(h_pool), dim=-1)
            l_spk = (1.0 - (spk_pred * fb["voice_vec"]).sum(dim=-1)).mean()

            wav_pred = voc(torch.clamp(lf0_p, 3.85, 6.2).detach(), torch.sigmoid(v_log_p).detach(), mcep_p, bap_p, lat_used, voc_film)
            _, _, mel80, _, _, _, _, _ = criterion(wav_pred, cb["wav"])

            loss = (
                3.0 * l_mcep
                + 2.0 * l_c0
                + 3.0 * l_f0
                + 0.5 * l_bap
                + 0.8 * l_f0_spk
                + 0.5 * l_dur
                + 1.0 * l_mas
                + 1.5 * mel80
                + 0.5 * l_voi
                + 0.5 * l_spk
                + 1e-3 * l_lat_l2
            )
            opt_s1.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pred_params + mas_params + aux_params, 2.0)
            opt_s1.step()
            if s1_step % 25 == 0:
                trim_memory()
            if s1_step % eval_every == 0 or s1_step == s1_max:
                ev1 = evaluate_both_splits(pred, voc, ds, criterion, ws_pt=ws_pt, utmos=utmos, max_clips=eval_max_clips)
                save_v04_ckpt(latest_ckpt, pred, voc, mas, ev1, "stage1", s1_step, time.perf_counter() - t_global, spk_aux_head=spk_aux_head, disc=disc)
                pred.train()
                mas.train()
                spk_aux_head.train()
                voc.eval()
        del opt_s1
        trim_memory()

        # =====================================================================
        # STAGE 2: 50% GT-Anchored Joint E2E + GAN + Staggered UTMOS & WeSpeaker
        # =====================================================================
        for p in mas.parameters():
            p.requires_grad_(False)
        mas.eval()
        for p in voc.parameters():
            p.requires_grad_(True)
        for p in pred.parameters():
            p.requires_grad_(True)
        for p in spk_aux_head.parameters():
            p.requires_grad_(True)

        voc_params = list(voc.parameters())
        opt_g = torch.optim.AdamW(
            [{"params": voc_params, "lr": 6.0e-5}, {"params": pred_params, "lr": 4.0e-5}, {"params": aux_params, "lr": 8.0e-5}],
            betas=(0.8, 0.99),
            weight_decay=1e-4,
        )
        pred.train()
        voc.train()
        spk_aux_head.train()
        disc.train()
        t_s2 = time.perf_counter()
        s2_step = 0
        while s2_step < s2_max and not stop_requested:
            if not cfg.smoke_test and (time.perf_counter() - t_s2) >= s2_budget_s:
                break
            s2_step += 1
            prog = (s2_step / s2_max) if cfg.smoke_test else min(1.0, (time.perf_counter() - t_s2) / max(s2_budget_s, 1.0))
            cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_g.param_groups[0]["lr"] = 8.0e-6 + (6.0e-5 - 8.0e-6) * cos_f
            opt_g.param_groups[1]["lr"] = 5.0e-6 + (4.0e-5 - 5.0e-6) * cos_f
            opt_g.param_groups[2]["lr"] = 1.0e-5 + (8.0e-5 - 1.0e-5) * cos_f
            opt_d.param_groups[0]["lr"] = 2.0e-5 + (1.2e-4 - 2.0e-5) * cos_f

            cids = rng.choice(ds.train_idx, size=bs, replace=False, p=ds.balanced_probs)
            fb = prepare_full_batch(ds, cids, pad_id, lf0_mean, lf0_std, mcep_mean, mcep_std, rng, noise_std=0.03)
            lf0_spk_tgt = torch.tensor([spk_lf0_means[c["speaker_id"]] for c in fb["clips"]], dtype=torch.float32)

            enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = pred.shared_film(fb["voice_vec"])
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
            b_idx = torch.arange(bs).unsqueeze(1)
            exp_enc = enc[b_idx, cb["p2f"], :]
            lf0_p, v_log_p, mcep_p, bap_p, lat_p, h_dec = pred.decode_frames(
                exp_enc, cb["pos"], dec_spk, dec_film, lf0_bias=lf0_bias, f_mask=cb["f_mask"]
            )

            fm = cb["f_mask"]
            fm3 = fm.unsqueeze(-1)
            fm_sum = fm.sum().clamp(min=1.0)
            vm = (cb["v"] > 0.5).float() * fm

            lat_mask = (torch.rand((bs, 1, 1), device=lat_p.device) > 0.5).float()
            lat_used = lat_p * lat_mask
            l_lat_l2 = lat_p.pow(2).mean()

            l_mcep = (torch.abs(mcep_p - cb["mcep"]) * fm3).sum() / (fm_sum * N_MCEP)
            l_c0 = (torch.abs(mcep_p[:, :, 0] - cb["mcep"][:, :, 0]) * fm).sum() / fm_sum
            l_f0 = (torch.abs(lf0_p - cb["lf0"]) * vm).sum() / vm.sum().clamp(min=1.0)
            l_bap = (torch.abs(bap_p - cb["bap"]) * fm3).sum() / (fm_sum * N_BAP)
            l_voi = (F.binary_cross_entropy_with_logits(v_log_p, cb["v"], reduction="none") * fm).sum() / fm_sum
            l_f0_spk = F.l1_loss(pred.lf0_mean + lf0_bias.squeeze(-1), lf0_spk_tgt)

            h_pool = (h_dec * fm3).sum(dim=1) / fm.sum(dim=1, keepdim=True).clamp(min=1.0)
            spk_pred = F.normalize(spk_aux_head(h_pool), dim=-1)
            l_spk = (1.0 - (spk_pred * fb["voice_vec"]).sum(dim=-1)).mean()

            wav_pred = voc(torch.clamp(lf0_p, 3.85, 6.2).detach(), torch.sigmoid(v_log_p).detach(), mcep_p, bap_p, lat_used, voc_film)
            wav_gt = cb["wav"]
            sc, mag, mel80, band, lm512_p, lm512_t, lm1024_p, lm1024_t = criterion(wav_pred, wav_gt)

            # 50% GT-feature Vocoder anchoring every step
            wav_gt_voc = voc(cb["lf0"], cb["v"], cb["mcep"], cb["bap"], None, voc_film)
            sc_gt, mag_gt, mel80_gt, _, _, _, _, _ = criterion(wav_gt_voc, wav_gt)
            l_gt_anchor = 0.5 * mel80_gt + 0.5 * (sc_gt + mag_gt)

            if s2_step % 2 == 1:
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
            gan_w = min(1.0, s2_step / 100.0)

            g_loss = (
                sc + mag + 2.0 * mel80 + 0.5 * band + 0.5 * F.l1_loss(wav_pred, wav_gt)
                + l_gt_anchor
                + 1.5 * l_mcep
                + 1.0 * l_c0
                + 1.5 * l_f0
                + 0.5 * l_f0_spk
                + 0.3 * l_bap
                + 0.2 * l_voi
                + 0.3 * l_dur
                + 0.5 * l_spk
                + 1e-3 * l_lat_l2
                + gan_w * (0.15 * adv + 0.5 * fm_l)
            )

            # Staggered WavWeSpeaker (every 4, offset=2, w=1.5) & UTMOS (every 4, offset=0, w=1.4)
            if ws_pt is not None and s2_step % 4 == 2:
                emb_pred = ws_pt(wav_pred)
                l_wav_spk = (1.0 - (emb_pred * fb["voice_vec"]).sum(dim=-1)).mean()
                g_loss = g_loss + 1.5 * l_wav_spk
            elif utmos is not None and s2_step % 4 == 0:
                bi = int(rng.integers(0, bs))
                mos = forward_utmos_diff(utmos, wav_pred[bi : bi + 1], 16000)
                g_loss = g_loss + 1.4 * F.relu(4.5 - mos)

            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(voc_params + pred_params + aux_params, 2.0)
            opt_g.step()

            if s2_step % 25 == 0:
                trim_memory()
            if s2_step % eval_every == 0 or s2_step == s2_max:
                ev2 = evaluate_both_splits(pred, voc, ds, criterion, ws_pt=ws_pt, utmos=utmos, max_clips=eval_max_clips)
                ev2["rss_mb"] = round(get_rss_mb(), 1)
                score = 0.45 * ev2["utmos_seen"] + 0.45 * ev2["utmos_unseen"] + 0.50 * ev2["spk_cos_unseen"]
                save_v04_ckpt(latest_ckpt, pred, voc, mas, ev2, "stage2", s2_step, time.perf_counter() - t_global, spk_aux_head=spk_aux_head, disc=disc)
                if score > best_score:
                    best_score = score
                    best_metrics = ev2
                    save_v04_ckpt(best_ckpt, pred, voc, mas, ev2, "stage2", s2_step, time.perf_counter() - t_global, spk_aux_head=spk_aux_head, disc=disc)
                pred.train()
                voc.train()
                spk_aux_head.train()
                disc.train()
                print(
                    f"[v0.5 S2 step {s2_step:05d}] seen_utmos={ev2['utmos_seen']:.3f} "
                    f"unseen_utmos={ev2['utmos_unseen']:.3f} unseen_cos={ev2['spk_cos_unseen']:.3f} score={score:.3f}",
                    flush=True,
                )
    finally:
        ds.close()

    return {
        "best_ckpt": str(best_ckpt),
        "latest_ckpt": str(latest_ckpt),
        "best_metrics": best_metrics,
        "elapsed_s": round(time.perf_counter() - t_global, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Chotu TTS v0.5 (3-Stage Replan 1.12M zero-shot).")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/v05"))
    ap.add_argument("--v03-ckpt", type=Path, default=None, help="Optional v0.3 checkpoint for 59/59 vocoder warm-start.")
    ap.add_argument("--max-hours", type=float, default=12.0)
    ap.add_argument("--s0-hours", type=float, default=1.5)
    ap.add_argument("--s1-hours", type=float, default=2.5)
    ap.add_argument("--s2-hours", type=float, default=8.0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--crop-frames", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    train_v05(
        V05TrainConfig(
            data_dir=args.data_dir,
            ckpt_dir=args.ckpt_dir,
            v03_ckpt=args.v03_ckpt,
            max_hours=args.max_hours,
            s0_hours=args.s0_hours,
            s1_hours=args.s1_hours,
            s2_hours=args.s2_hours,
            batch_size=args.batch_size,
            crop_frames=args.crop_frames,
            eval_every=args.eval_every,
            smoke_test=args.smoke_test,
            threads=args.threads,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
