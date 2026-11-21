"""Training module for Chotu TTS v0.3 (8-Voice 792K Overnight 3-Stage GAN + UTMOS Pipeline).

Refactored from `tiny/train_chotu_v03_overnight.py` with dataclass config (`V03TrainConfig`),
`train_v03(cfg)`, and `main()` CLI (zero hardcoded `/root/` paths).
"""

from __future__ import annotations

import argparse
import math
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from chotu_tts.train.data import HOP, N_BAP, N_MCEP, FeatureMemmapDataset, build_pos_from_durs
from chotu_tts.train.losses import (
    CombinedDiscriminators,
    OvernightLoss,
    forward_utmos_diff,
    get_rss_mb,
    load_utmos_bf16,
    score_utmos_full_24k,
    trim_memory,
)

DEFAULT_VOICES = [
    "af_heart",
    "af_bella",
    "af_nicole",
    "am_adam",
    "am_fenrir",
    "am_michael",
    "bf_emma",
    "bm_lewis",
]


@dataclass
class V03TrainConfig:
    """Configuration for Chotu TTS v0.3 3-stage training."""

    data_dir: Path = Path("data/kokoro_8v")
    ckpt_dir: Path = Path("checkpoints/v03")
    warm_start: Path | None = None
    max_hours: float = 10.0
    s1_steps: int = 2000
    s2_steps: int = 2000
    s3_steps: int = 4000
    batch_size: int = 3
    crop_frames: int = 96
    eval_every: int = 500
    dur_cal_steps: int = 300
    threads: int = 2
    seed: int = 42
    voices: list[str] = field(default_factory=lambda: list(DEFAULT_VOICES))


def _sample_v03_batch(
    ds: FeatureMemmapDataset,
    cids: np.ndarray,
    pad_id: int,
    crop_f: int,
    rng: np.random.Generator,
) -> dict[str, torch.Tensor]:
    clips = [ds.get_clip(int(ci)) for ci in cids]
    bsz = len(clips)
    l_max = max(len(c["ids"]) for c in clips)

    ids = torch.full((bsz, l_max), pad_id, dtype=torch.long)
    p_mask = torch.zeros((bsz, l_max), dtype=torch.float32)
    durs_gt = torch.ones((bsz, l_max), dtype=torch.float32)
    spk = torch.zeros((bsz,), dtype=torch.long)

    p2f = torch.zeros((bsz, crop_f), dtype=torch.long)
    pos = torch.zeros((bsz, crop_f, 6), dtype=torch.float32)
    f_mask = torch.zeros((bsz, crop_f), dtype=torch.float32)
    lf0 = torch.full((bsz, crop_f), 5.2, dtype=torch.float32)
    voi = torch.zeros((bsz, crop_f), dtype=torch.float32)
    mcep = torch.zeros((bsz, crop_f, N_MCEP), dtype=torch.float32)
    bap = torch.full((bsz, crop_f, N_BAP), 0.5, dtype=torch.float32)
    wav = torch.zeros((bsz, crop_f * HOP), dtype=torch.float32)

    for bi, c in enumerate(clips):
        l_i = len(c["ids"])
        t_i = len(c["lf0"])
        ids[bi, :l_i] = torch.from_numpy(c["ids"])
        p_mask[bi, :l_i] = 1.0
        durs_gt[bi, :l_i] = torch.from_numpy(c["durs"].astype(np.float32))
        spk[bi] = c["voice_id"]

        s = int(rng.integers(0, t_i - crop_f + 1)) if t_i > crop_f else 0
        avail = min(crop_f, t_i - s)
        p2f_i, pos_i = build_pos_from_durs(c["durs"], s, crop_f)
        p2f[bi] = torch.from_numpy(p2f_i)
        pos[bi] = torch.from_numpy(pos_i)
        f_mask[bi, :avail] = 1.0
        lf0[bi, :avail] = torch.from_numpy(c["lf0"][s : s + avail])
        voi[bi, :avail] = torch.from_numpy(c["v"][s : s + avail])
        mcep[bi, :avail] = torch.from_numpy(c["mcep"][s : s + avail])
        bap[bi, :avail] = torch.from_numpy(c["bap"][s : s + avail])
        wav[bi] = torch.from_numpy(ds.read_pcm(c["pcm_offset"], c["pcm_len"], s * HOP, crop_f * HOP))

    return {
        "ids": ids,
        "p_mask": p_mask,
        "durs_gt": durs_gt,
        "spk": spk,
        "p2f": p2f,
        "pos": pos,
        "f_mask": f_mask,
        "lf0": lf0,
        "v": voi,
        "mcep": mcep,
        "bap": bap,
        "wav": wav,
    }


def save_v03_ckpt(
    path: Path,
    pred: torch.nn.Module,
    voc: torch.nn.Module,
    voices: list[str],
    metrics: dict[str, Any],
    stage: str,
    step: int,
    elapsed_s: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.pt")
    torch.save(
        {
            "predictor_config": pred.get_config() if hasattr(pred, "get_config") else {},
            "vocoder_config": voc.get_config() if hasattr(voc, "get_config") else {},
            "pred_state_dict": {k: v.detach().cpu().clone() for k, v in pred.state_dict().items()},
            "vocoder_state_dict": {k: v.detach().cpu().clone() for k, v in voc.state_dict().items()},
            "voices": voices,
            "eval_metrics": metrics,
            "stage": stage,
            "step": step,
            "train_seconds": elapsed_s,
        },
        tmp,
    )
    tmp.replace(path)


def train_v03(cfg: V03TrainConfig) -> dict[str, Any]:
    """Run Chotu TTS v0.3 3-stage training (Warmup -> Joint E2E -> Speaker-Balanced GAN + UTMOS)."""
    from chotu_tts.models.v03 import ChotuV03Config, ChotuV03Model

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

    ds = FeatureMemmapDataset(cfg.data_dir)
    model = ChotuV03Model(ChotuV03Config())
    pred = model.predictor
    voc = model.vocoder
    disc = CombinedDiscriminators()
    criterion = OvernightLoss()
    utmos = load_utmos_bf16()

    if cfg.warm_start and cfg.warm_start.is_file():
        ws = torch.load(cfg.warm_start, map_location="cpu", weights_only=False)
        for target, key in ((pred, "pred_state_dict"), (voc, "vocoder_state_dict")):
            if key in ws:
                own = target.state_dict()
                matched = {k: v for k, v in ws[key].items() if k in own and own[k].shape == v.shape}
                own.update(matched)
                target.load_state_dict(own, strict=False)

    cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = cfg.ckpt_dir / "v03_best.pt"
    latest_ckpt = cfg.ckpt_dir / "v03_latest.pt"
    t_global = time.perf_counter()
    deadline = t_global + cfg.max_hours * 3600.0
    pad_id = int(getattr(pred, "pad_id", 178))

    try:
        # Stage 1: Acoustic + Vocoder Warmup
        opt_s1 = torch.optim.AdamW(
            [{"params": pred.parameters(), "lr": 3e-4}, {"params": voc.parameters(), "lr": 3e-4}],
            betas=(0.8, 0.99),
            weight_decay=1e-4,
        )
        pred.train()
        voc.train()
        for step in range(1, cfg.s1_steps + 1):
            if stop_requested or time.perf_counter() >= deadline:
                break
            cids = rng.choice(ds.train_idx, size=min(cfg.batch_size, len(ds.train_idx)), replace=False)
            b = _sample_v03_batch(ds, cids, pad_id, cfg.crop_frames, rng)

            enc, log_dur_p = pred.encode_phonemes(b["ids"], b["spk"], p_mask=b["p_mask"])
            b_idx = torch.arange(b["ids"].shape[0]).unsqueeze(1)
            exp_enc = enc[b_idx, b["p2f"], :]
            lf0_p, v_log_p, mcep_p, bap_p, lat_p = pred.decode_frames(exp_enc, b["pos"], b["spk"], f_mask=b["f_mask"])

            fm = b["f_mask"]
            fm_sum = fm.sum().clamp(min=1.0)
            l_mcep = (torch.abs(mcep_p - b["mcep"]) * fm.unsqueeze(-1)).sum() / (fm_sum * N_MCEP)
            l_f0 = (torch.abs(lf0_p - b["lf0"]) * (b["v"] > 0.5).float() * fm).sum() / (((b["v"] > 0.5).float() * fm).sum().clamp(min=1.0))
            l_voi = (F.binary_cross_entropy_with_logits(v_log_p, b["v"], reduction="none") * fm).sum() / fm_sum
            l_dur = (((log_dur_p - torch.log(b["durs_gt"].clamp(min=1.0))) ** 2) * b["p_mask"]).sum() / b["p_mask"].sum().clamp(min=1.0)

            dec_spk = pred.get_dec_spk(b["spk"])
            wav_gt_voc = voc(b["lf0"], b["v"], b["mcep"], b["bap"], None, dec_spk)
            sc, mag, mel80, band, _, _, _, _ = criterion(wav_gt_voc, b["wav"])
            loss = l_mcep + l_f0 + 0.5 * l_voi + 0.5 * l_dur + sc + mag + 2.0 * mel80 + 0.5 * band

            opt_s1.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(pred.parameters()) + list(voc.parameters()), 2.0)
            opt_s1.step()
            if step % 25 == 0:
                trim_memory()

        save_v03_ckpt(latest_ckpt, pred, voc, cfg.voices, {}, "stage1", cfg.s1_steps, time.perf_counter() - t_global)

        # Stage 2 & 3: Joint E2E + Speaker-Balanced GAN + UTMOS
        opt_g = torch.optim.AdamW(
            [{"params": voc.parameters(), "lr": 1.2e-4}, {"params": pred.parameters(), "lr": 4e-5}],
            betas=(0.8, 0.99),
            weight_decay=1e-4,
        )
        opt_d = torch.optim.AdamW(disc.parameters(), lr=1.5e-4, betas=(0.8, 0.99), weight_decay=1e-4)
        total_joint = cfg.s2_steps + cfg.s3_steps
        best_score = -1e9

        for step in range(1, total_joint + 1):
            if stop_requested or time.perf_counter() >= deadline:
                break
            use_gan = step > cfg.s2_steps
            prog = (step - 1) / max(1, total_joint)
            cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_g.param_groups[0]["lr"] = 1.5e-5 + (1.2e-4 - 1.5e-5) * cos_f
            opt_g.param_groups[1]["lr"] = 5e-6 + (4e-5 - 5e-6) * cos_f

            cids = rng.choice(ds.train_idx, size=min(cfg.batch_size, len(ds.train_idx)), replace=False)
            b = _sample_v03_batch(ds, cids, pad_id, cfg.crop_frames, rng)

            enc, _ = pred.encode_phonemes(b["ids"], b["spk"], p_mask=b["p_mask"])
            b_idx = torch.arange(b["ids"].shape[0]).unsqueeze(1)
            exp_enc = enc[b_idx, b["p2f"], :]
            lf0_p, v_log_p, mcep_p, bap_p, lat_p = pred.decode_frames(exp_enc, b["pos"], b["spk"], f_mask=b["f_mask"])
            dec_spk = pred.get_dec_spk(b["spk"])

            wav_pred = voc(torch.clamp(lf0_p, 3.85, 6.2).detach(), torch.sigmoid(v_log_p).detach(), mcep_p, bap_p, lat_p, dec_spk)
            sc, mag, mel80, band, lm512_p, lm512_t, lm1024_p, lm1024_t = criterion(wav_pred, b["wav"])

            if use_gan and step % 2 == 1:
                opt_d.zero_grad(set_to_none=True)
                dr_o, _ = disc(b["wav"], lm512_t.detach(), lm1024_t.detach())
                df_o, _ = disc(wav_pred.detach(), lm512_p.detach(), lm1024_p.detach())
                d_loss = 0.5 * sum(torch.mean((r - 1.0) ** 2) + torch.mean(f**2) for r, f in zip(dr_o, df_o)) / len(dr_o)
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
                opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            g_loss = sc + mag + 2.0 * mel80 + 0.5 * band + 0.5 * F.l1_loss(wav_pred, b["wav"])
            if use_gan:
                with torch.no_grad():
                    _, r_feats = disc(b["wav"], lm512_t.detach(), lm1024_t.detach())
                f_outs, f_feats = disc(wav_pred, lm512_p, lm1024_p)
                adv = sum(torch.mean((fo - 1.0) ** 2) for fo in f_outs) / len(f_outs)
                fm_l = sum(F.l1_loss(ff, rf.detach()) for ff, rf in zip(f_feats, r_feats)) / len(f_feats)
                g_loss = g_loss + 0.15 * adv + 0.5 * fm_l
                if utmos is not None and step % 4 == 0:
                    mos = forward_utmos_diff(utmos, wav_pred[:1], 16000)
                    g_loss = g_loss + 0.5 * F.relu(4.5 - mos)

            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(pred.parameters()) + list(voc.parameters()), 2.0)
            opt_g.step()

            if step % 25 == 0:
                trim_memory()
            if step % cfg.eval_every == 0 or step == total_joint:
                metrics = {"loss": float(g_loss.item()), "mel80": float(mel80.item()), "rss_mb": round(get_rss_mb(), 1)}
                score = -float(mel80.item())
                if utmos is not None:
                    score += score_utmos_full_24k(utmos, wav_pred[:1])
                save_v03_ckpt(latest_ckpt, pred, voc, cfg.voices, metrics, "stage3" if use_gan else "stage2", step, time.perf_counter() - t_global)
                if score > best_score:
                    best_score = score
                    save_v03_ckpt(best_ckpt, pred, voc, cfg.voices, metrics, "stage3" if use_gan else "stage2", step, time.perf_counter() - t_global)
                print(f"[v0.3 step {step:05d}/{total_joint}] g={g_loss.item():.3f} mel80={mel80.item():.3f} score={score:.3f}", flush=True)
    finally:
        ds.close()

    return {
        "best_ckpt": str(best_ckpt),
        "latest_ckpt": str(latest_ckpt),
        "elapsed_s": round(time.perf_counter() - t_global, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Chotu TTS v0.3 (8-voice 792K streaming model).")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/v03"))
    ap.add_argument("--warm-start", type=Path, default=None)
    ap.add_argument("--max-hours", type=float, default=10.0)
    ap.add_argument("--s1-steps", type=int, default=2000)
    ap.add_argument("--s2-steps", type=int, default=2000)
    ap.add_argument("--s3-steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=3)
    ap.add_argument("--crop-frames", type=int, default=96)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    train_v03(
        V03TrainConfig(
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
            threads=args.threads,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
