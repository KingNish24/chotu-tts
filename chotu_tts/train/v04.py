"""Training module for Chotu TTS v0.4 (520-Speaker WeSpeaker 256-d Zero-Shot Overnight Pipeline).

Refactored from `tiny/train_chotu_v04_overnight.py` with dataclass config (`V04TrainConfig`),
`train_v04(cfg)`, and `main()` CLI (zero hardcoded `/root/` paths).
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
    extract_dataset,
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


@dataclass
class V04TrainConfig:
    """Configuration for Chotu TTS v0.4 3-stage multi-speaker training."""

    data_dir: Path = Path("data/v04_data")
    ckpt_dir: Path = Path("checkpoints/v04")
    warm_start: Path | None = None
    max_hours: float = 11.0
    s1_steps: int = 3000
    s2_steps: int = 3000
    s3_steps: int = 4000
    batch_size: int = 4
    crop_frames: int = 64
    eval_every: int = 1000
    film_hidden: int = 40
    lora_rank: int = 16
    voc_mid_dim: int = 128
    spk_weight: float = 0.5
    utmos_weight: float = 0.25
    auto_extract: bool = False
    smoke_test: bool = False
    threads: int = 2
    seed: int = 42


def save_v04_ckpt(
    path: Path,
    pred: nn.Module,
    voc: nn.Module,
    mas: MASAligner,
    metrics: dict[str, Any],
    stage: str,
    step: int,
    elapsed_s: float,
    spk_aux_head: nn.Module | None = None,
    disc: nn.Module | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    payload: dict[str, Any] = {
        "predictor_config": pred.get_config() if hasattr(pred, "get_config") else {},
        "vocoder_config": voc.get_config() if hasattr(voc, "get_config") else {},
        "pred_state_dict": {k: v.detach().cpu().clone() for k, v in pred.state_dict().items()},
        "vocoder_state_dict": {k: v.detach().cpu().clone() for k, v in voc.state_dict().items()},
        "mas_state_dict": {k: v.detach().cpu().clone() for k, v in mas.state_dict().items()},
        "eval_metrics": metrics,
        "stage": stage,
        "step": step,
        "train_seconds": elapsed_s,
    }
    if spk_aux_head is not None:
        payload["spk_aux_head_state_dict"] = {k: v.detach().cpu().clone() for k, v in spk_aux_head.state_dict().items()}
    if disc is not None:
        payload["disc_state_dict"] = {k: v.detach().cpu().clone() for k, v in disc.state_dict().items()}
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.no_grad()
def evaluate_v04_split(
    pred: nn.Module,
    voc: nn.Module,
    ds: V04Dataset,
    indices: np.ndarray,
    criterion: OvernightLoss,
    ws_pt: nn.Module | None = None,
    utmos: nn.Module | None = None,
    max_clips: int = 10,
) -> dict[str, float]:
    """Evaluate free-running duration synthesis on seen or unseen held-out speakers."""
    pred.eval()
    voc.eval()
    mel_l, cos_l, utmos_l, durs_all = [], [], [], []
    eval_list = indices[:max_clips] if max_clips > 0 else indices

    for ci in eval_list:
        c = ds.get_clip(int(ci))
        ids_t = torch.from_numpy(c["ids"]).long().unsqueeze(0)
        vv_t = torch.from_numpy(c["spk_emb"]).unsqueeze(0)

        durs_p, lf0, voi, mcep, bap, lat, voc_film = pred.infer_single(ids_t, vv_t, gt_durs_1=None)
        durs_all.append(durs_p.detach().cpu().numpy())
        wav_p = voc(lf0, voi, mcep, bap, lat, voc_film)
        wav_np = wav_p.squeeze(0).cpu().numpy()
        n_s = int(wav_p.shape[1])

        gt_np = ds.read_pcm_slice(c["a_off"], c["a_len"], 0, min(n_s, c["pcm_len"]))
        n_min = min(len(gt_np), len(wav_np))
        if n_min >= HOP * 4:
            _, _, mel80, _, _, _, _, _ = criterion(wav_p[:, :n_min], torch.from_numpy(gt_np[:n_min]).unsqueeze(0))
            mel_l.append(float(mel80.item()))
        if ws_pt is not None and len(wav_np) >= 8000:
            emb_p = ws_pt(wav_p)[0].detach().cpu().numpy()
            cos_l.append(float(np.dot(emb_p, c["spk_emb"])))
        if utmos is not None and len(wav_np) >= 8000:
            utmos_l.append(float(score_utmos_full_24k(utmos, wav_p)))

    trim_memory()
    ds_st = MASAligner.dur_stats(durs_all)
    return {
        "utmos": float(np.mean(utmos_l)) if utmos_l else 0.0,
        "spk_cos": float(np.mean(cos_l)) if cos_l else 0.0,
        "mel80": float(np.mean(mel_l)) if mel_l else 0.0,
        "max_dur": int(ds_st["max_dur"]),
        "pct_dur1": float(ds_st["pct_dur1"]),
        "mean_dur": float(ds_st["mean_dur"]),
    }


def evaluate_both_splits(
    pred: nn.Module,
    voc: nn.Module,
    ds: V04Dataset,
    criterion: OvernightLoss,
    ws_pt: nn.Module | None = None,
    utmos: nn.Module | None = None,
    max_clips: int = 10,
) -> dict[str, float]:
    s_m = evaluate_v04_split(pred, voc, ds, ds.seen_eval_idx, criterion, ws_pt=ws_pt, utmos=utmos, max_clips=max_clips)
    u_m = evaluate_v04_split(pred, voc, ds, ds.unseen_eval_idx, criterion, ws_pt=ws_pt, utmos=utmos, max_clips=max_clips)
    return {
        "utmos_seen": round(s_m["utmos"], 4),
        "utmos_unseen": round(u_m["utmos"], 4),
        "spk_cos_seen": round(s_m["spk_cos"], 4),
        "spk_cos_unseen": round(u_m["spk_cos"], 4),
        "mel80_seen": round(s_m["mel80"], 4),
        "mel80_unseen": round(u_m["mel80"], 4),
        "max_dur_seen": int(s_m["max_dur"]),
        "pct_dur1_seen": round(s_m["pct_dur1"], 1),
        "max_dur_unseen": int(u_m["max_dur"]),
        "pct_dur1_unseen": round(u_m["pct_dur1"], 1),
    }


def train_v04(cfg: V04TrainConfig) -> dict[str, Any]:
    """Run Chotu TTS v0.4 3-stage multi-speaker + zero-shot training pipeline."""
    from chotu_tts.models.v04 import ChotuV04Config, ChotuV04Model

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

    if not (cfg.data_dir / "meta.json").is_file():
        if cfg.auto_extract:
            extract_dataset(cfg.data_dir, smoke_test=cfg.smoke_test)
        else:
            raise FileNotFoundError(f"Dataset meta.json not found at {cfg.data_dir}; run chotu_tts.train.data first.")

    ds = V04Dataset(cfg.data_dir)
    gstats = ds.meta["global_stats"]
    lf0_mean = float(gstats["log_f0_mean"])
    lf0_std = float(gstats["log_f0_std"])
    mcep_mean = np.asarray(gstats["mcep_mean"], dtype=np.float32)
    mcep_std = np.asarray(gstats["mcep_std"], dtype=np.float32)

    model_cfg = ChotuV04Config(
        film_hidden=cfg.film_hidden,
        lora_rank=cfg.lora_rank,
        voc_mid_dim=cfg.voc_mid_dim,
    )
    model = ChotuV04Model(model_cfg)
    pred = model.predictor
    voc = model.vocoder
    mas = MASAligner(enc_dim=96, feat_dim=N_MCEP + 2, align_dim=64, prior_scaling=1.0)
    dec_dim = int(getattr(pred, "dec_dim", 160))
    spk_aux_head = nn.Sequential(nn.Linear(dec_dim, 128), nn.SiLU(), nn.Linear(128, VOICE_DIM))

    if cfg.warm_start and cfg.warm_start.is_file():
        ws = torch.load(cfg.warm_start, map_location="cpu", weights_only=False)
        for target, key in ((pred, "pred_state_dict"), (voc, "vocoder_state_dict")):
            if key in ws:
                own = target.state_dict()
                matched = {k: v for k, v in ws[key].items() if k in own and own[k].shape == v.shape}
                own.update(matched)
                target.load_state_dict(own, strict=False)

    # Apply dataset acoustic normalization stats after any warm-start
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
    best_ckpt = cfg.ckpt_dir / "v04_best.pt"
    latest_ckpt = cfg.ckpt_dir / "v04_latest.pt"
    t_global = time.perf_counter()
    deadline = t_global + cfg.max_hours * 3600.0
    pad_id = int(getattr(pred, "pad_id", 178))

    s1_steps = 8 if cfg.smoke_test else cfg.s1_steps
    s2_steps = 8 if cfg.smoke_test else cfg.s2_steps
    s3_steps = 8 if cfg.smoke_test else cfg.s3_steps
    eval_every = 8 if cfg.smoke_test else cfg.eval_every

    best_score = -1e9
    best_metrics: dict[str, Any] = {}

    try:
        # Stage 1: Frozen Vocoder + MASAligner + SharedSpeakerFiLM + Predictor
        for p in voc.parameters():
            p.requires_grad_(False)
        voc.eval()
        opt_s1 = torch.optim.AdamW(
            [
                {"params": pred.parameters(), "lr": 3e-4},
                {"params": mas.parameters(), "lr": 5e-4},
                {"params": spk_aux_head.parameters(), "lr": 3e-4},
            ],
            betas=(0.9, 0.98),
            weight_decay=1e-4,
        )
        pred.train()
        mas.train()
        spk_aux_head.train()
        for step in range(1, s1_steps + 1):
            if stop_requested or time.perf_counter() >= deadline:
                break
            cids = rng.choice(ds.train_idx, size=min(cfg.batch_size, len(ds.train_idx)), replace=False, p=ds.balanced_probs)
            fb = prepare_full_batch(ds, cids, pad_id, lf0_mean, lf0_std, mcep_mean, mcep_std, rng, noise_std=0.03)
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

            cb = build_crop_tensors(ds, fb["clips"], durs_list, crop_f=cfg.crop_frames, lf0_mean=lf0_mean, rng=rng)
            b_idx = torch.arange(len(cids)).unsqueeze(1)
            exp_enc = enc[b_idx, cb["p2f"], :]
            lf0_p, v_log_p, mcep_p, bap_p, lat_p, h_dec = pred.decode_frames(
                exp_enc, cb["pos"], dec_spk, dec_film, lf0_bias=lf0_bias, f_mask=cb["f_mask"]
            )

            fm = cb["f_mask"]
            fm3 = fm.unsqueeze(-1)
            fm_sum = fm.sum().clamp(min=1.0)
            vm = (cb["v"] > 0.5).float() * fm
            l_mcep = (torch.abs(mcep_p - cb["mcep"]) * fm3).sum() / (fm_sum * N_MCEP)
            l_f0 = (torch.abs(lf0_p - cb["lf0"]) * vm).sum() / vm.sum().clamp(min=1.0)
            l_bap = (torch.abs(bap_p - cb["bap"]) * fm3).sum() / (fm_sum * N_BAP)
            l_voi = (F.binary_cross_entropy_with_logits(v_log_p, cb["v"], reduction="none") * fm).sum() / fm_sum

            h_pool = (h_dec * fm3).sum(dim=1) / fm.sum(dim=1, keepdim=True).clamp(min=1.0)
            spk_pred = F.normalize(spk_aux_head(h_pool), dim=-1)
            l_spk = (1.0 - (spk_pred * fb["voice_vec"]).sum(dim=-1)).mean()

            wav_pred = voc(torch.clamp(lf0_p, 3.85, 6.2).detach(), torch.sigmoid(v_log_p).detach(), mcep_p, bap_p, lat_p, voc_film)
            _, _, mel80, _, _, _, _, _ = criterion(wav_pred, cb["wav"])
            loss = 2.0 * l_mcep + 2.0 * l_f0 + 0.5 * l_bap + 0.5 * l_voi + 0.5 * l_dur + l_mas + mel80 + cfg.spk_weight * l_spk

            opt_s1.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(pred.parameters()) + list(mas.parameters()) + list(spk_aux_head.parameters()), 2.0)
            opt_s1.step()
            if step % 25 == 0:
                trim_memory()

        save_v04_ckpt(latest_ckpt, pred, voc, mas, {}, "stage1", s1_steps, time.perf_counter() - t_global, spk_aux_head=spk_aux_head)

        # Stage 2 + Stage 3: Joint E2E -> GAN + UTMOS
        for p in voc.parameters():
            p.requires_grad_(True)
        for p in mas.parameters():
            p.requires_grad_(False)
        mas.eval()
        pred.train()
        voc.train()
        disc.train()

        opt_g = torch.optim.AdamW(
            [
                {"params": voc.parameters(), "lr": 8e-5},
                {"params": pred.parameters(), "lr": 5e-5},
                {"params": spk_aux_head.parameters(), "lr": 1e-4},
            ],
            betas=(0.8, 0.99),
            weight_decay=1e-4,
        )
        opt_d = torch.optim.AdamW(disc.parameters(), lr=1.5e-4, betas=(0.8, 0.99), weight_decay=1e-4)

        total_joint = s2_steps + s3_steps
        for step in range(1, total_joint + 1):
            if stop_requested or time.perf_counter() >= deadline:
                break
            use_gan = step > s2_steps
            prog = (step - 1) / max(1, total_joint)
            cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_g.param_groups[0]["lr"] = 1e-5 + (8e-5 - 1e-5) * cos_f
            opt_g.param_groups[1]["lr"] = 6e-6 + (5e-5 - 6e-6) * cos_f

            cids = rng.choice(ds.train_idx, size=min(cfg.batch_size, len(ds.train_idx)), replace=False, p=ds.balanced_probs)
            fb = prepare_full_batch(ds, cids, pad_id, lf0_mean, lf0_std, mcep_mean, mcep_std, rng, noise_std=0.03)
            enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = pred.shared_film(fb["voice_vec"])
            enc, log_dur_p = pred.encode_phonemes(fb["ids"], enc_spk, p_mask=fb["p_mask"], dur_bias=dur_bias)

            with torch.no_grad():
                log_p = mas.log_prob_matrix(enc, fb["ac_feats"], p_lens=fb["p_lens"], f_lens=fb["f_lens"], prior_weight=1.0)
                durs_list = mas.viterbi_mas(log_p, fb["p_lens"], fb["f_lens"])

            cb = build_crop_tensors(ds, fb["clips"], durs_list, crop_f=cfg.crop_frames, lf0_mean=lf0_mean, rng=rng)
            b_idx = torch.arange(len(cids)).unsqueeze(1)
            exp_enc = enc[b_idx, cb["p2f"], :]
            lf0_p, v_log_p, mcep_p, bap_p, lat_p, h_dec = pred.decode_frames(
                exp_enc, cb["pos"], dec_spk, dec_film, lf0_bias=lf0_bias, f_mask=cb["f_mask"]
            )
            fm = cb["f_mask"]
            fm3 = fm.unsqueeze(-1)
            h_pool = (h_dec * fm3).sum(dim=1) / fm.sum(dim=1, keepdim=True).clamp(min=1.0)
            spk_pred = F.normalize(spk_aux_head(h_pool), dim=-1)
            l_spk = (1.0 - (spk_pred * fb["voice_vec"]).sum(dim=-1)).mean()

            wav_pred = voc(torch.clamp(lf0_p, 3.85, 6.2).detach(), torch.sigmoid(v_log_p).detach(), mcep_p, bap_p, lat_p, voc_film)
            sc, mag, mel80, band, lm512_p, lm512_t, lm1024_p, lm1024_t = criterion(wav_pred, cb["wav"])

            if use_gan and step % 2 == 1:
                opt_d.zero_grad(set_to_none=True)
                dr_o, _ = disc(cb["wav"], lm512_t.detach(), lm1024_t.detach())
                df_o, _ = disc(wav_pred.detach(), lm512_p.detach(), lm1024_p.detach())
                d_loss = 0.5 * sum(torch.mean((r - 1.0) ** 2) + torch.mean(f**2) for r, f in zip(dr_o, df_o)) / len(dr_o)
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
                opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            g_loss = sc + mag + 2.0 * mel80 + 0.5 * band + 0.5 * F.l1_loss(wav_pred, cb["wav"]) + cfg.spk_weight * l_spk
            if use_gan:
                with torch.no_grad():
                    _, r_feats = disc(cb["wav"], lm512_t.detach(), lm1024_t.detach())
                f_outs, f_feats = disc(wav_pred, lm512_p, lm1024_p)
                adv = sum(torch.mean((fo - 1.0) ** 2) for fo in f_outs) / len(f_outs)
                fm_l = sum(F.l1_loss(ff, rf.detach()) for ff, rf in zip(f_feats, r_feats)) / len(f_feats)
                g_loss = g_loss + 0.15 * adv + 0.5 * fm_l
                if utmos is not None and step % 4 == 0:
                    mos = forward_utmos_diff(utmos, wav_pred[:1], 16000)
                    g_loss = g_loss + cfg.utmos_weight * F.relu(4.5 - mos)

            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(voc.parameters()) + list(pred.parameters()) + list(spk_aux_head.parameters()), 2.0)
            opt_g.step()

            if step % 25 == 0:
                trim_memory()
            if step % eval_every == 0 or step == total_joint:
                ev = evaluate_both_splits(pred, voc, ds, criterion, ws_pt=ws_pt, utmos=utmos, max_clips=4 if cfg.smoke_test else 10)
                ev["rss_mb"] = round(get_rss_mb(), 1)
                score = 0.45 * ev["utmos_seen"] + 0.45 * ev["utmos_unseen"] + 0.50 * ev["spk_cos_unseen"] - 0.1 * ev["mel80_unseen"]
                save_v04_ckpt(latest_ckpt, pred, voc, mas, ev, "stage3" if use_gan else "stage2", step, time.perf_counter() - t_global, spk_aux_head=spk_aux_head, disc=disc)
                if score > best_score:
                    best_score = score
                    best_metrics = ev
                    save_v04_ckpt(best_ckpt, pred, voc, mas, ev, "stage3" if use_gan else "stage2", step, time.perf_counter() - t_global, spk_aux_head=spk_aux_head, disc=disc)
                pred.train()
                voc.train()
                disc.train()
                print(
                    f"[v0.4 step {step:05d}/{total_joint}] seen_utmos={ev['utmos_seen']:.3f} "
                    f"unseen_utmos={ev['utmos_unseen']:.3f} unseen_cos={ev['spk_cos_unseen']:.3f}",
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
    ap = argparse.ArgumentParser(description="Train Chotu TTS v0.4 (520-speaker WeSpeaker zero-shot).")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/v04"))
    ap.add_argument("--warm-start", type=Path, default=None)
    ap.add_argument("--max-hours", type=float, default=11.0)
    ap.add_argument("--s1-steps", type=int, default=3000)
    ap.add_argument("--s2-steps", type=int, default=3000)
    ap.add_argument("--s3-steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--crop-frames", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--film-hidden", type=int, default=40)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--voc-mid-dim", type=int, default=128)
    ap.add_argument("--auto-extract", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    train_v04(
        V04TrainConfig(
            data_dir=args.data_dir,
            ckpt_dir=args.ckpt_dir,
            warm_start=args.warm_start,
            max_hours=args.max_hours,
            s1_steps=args.s1_steps,
            s2_steps=args.s2_steps,
            s3_steps=args.s3_steps,
            batch_size=args.batch_size,
            crop_frames=args.crop_frames,
            eval_every=args.eval_every,
            film_hidden=args.film_hidden,
            lora_rank=args.lora_rank,
            voc_mid_dim=args.voc_mid_dim,
            auto_extract=args.auto_extract,
            smoke_test=args.smoke_test,
            threads=args.threads,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
