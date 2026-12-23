"""Chotu-TTS v0.3 end-to-end training (stage 3).

3-stage recipe:
  1: duration path   (training/train.py --stage 1)
  2: decoder path    (training/train.py --stage 2)
  3: end-to-end      (this script) - predictor + vocoder, nothing frozen:
     predictor feature/duration loss + GAN (hinge, MPD+MRD, feature matching)
     + mel/STFT reconstruction + optional WSS and UTMOS.

Usage:
    python training/train_vocoder.py --manifest out/manifest_with_feats.jsonl \
        --out-dir runs/v03_s3 --stage 3 --steps 5000 \
        --init-predictor runs/v03_s2/checkpoints/v03_s2_latest.pt \
        --init-ckpt runs/v03_voc/checkpoints/voc_latest.pt \
        --w-wss 2.0 --wss-every 4 --w-utmos 1.0 --utmos-every 4
"""
from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from chotu_tts.models.v03 import ChotuV03Predictor, ChotuV03Vocoder
from training.config import TrainConfig, lr_scale
from training.dataset import HOP_80HZ, build_vocoder_batch, load_manifest, prefetch
from training.discriminators import (
    CombinedDiscriminators,
    disc_hinge_loss,
    feature_matching_loss,
    gen_hinge_loss,
)
from training.eval import audio_metrics, duration_eval
from training.perceptual import PerceptualLosses
from training.train import (
    _loss_from_outputs,
    _maybe_init_feature_stats,
    _resolve_amp,
    floats,
    _split,
    predictor_outputs,
)

FS = 24000


def _mel_basis(n_mels: int = 80, n_fft: int = 1024, sr: int = FS) -> torch.Tensor:
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mels = np.linspace(hz_to_mel(0), hz_to_mel(sr / 2), n_mels + 2)
    hz = mel_to_hz(mels)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, ce, hi = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.clip(np.minimum((freqs - lo) / (ce - lo + 1e-8), (hi - freqs) / (hi - ce + 1e-8)), 0, None)
    return torch.from_numpy(fb)


_MEL = _mel_basis()
_WIN_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def _hann_window(n_fft: int, device: torch.device) -> torch.Tensor:
    key = (n_fft, device)
    win = _WIN_CACHE.get(key)
    if win is None:
        win = torch.hann_window(n_fft, device=device)
        _WIN_CACHE[key] = win
    return win


def _stft_mag(x: torch.Tensor, n_fft: int, hop: int) -> torch.Tensor:
    win = _hann_window(n_fft, x.device)
    spec = torch.stft(x, n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
    return torch.sqrt(spec.real.square() + spec.imag.square() + 1e-9)


def _mel_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    pred_mag: torch.Tensor | None = None,
    target_mag: torch.Tensor | None = None,
) -> torch.Tensor:
    mel = _MEL.to(pred.device)
    if pred_mag is None:
        pred_mag = _stft_mag(pred, 1024, 256)
    if target_mag is None:
        target_mag = _stft_mag(target, 1024, 256)

    def _logmel(mag: torch.Tensor) -> torch.Tensor:
        power = (mag ** 2).transpose(1, 2)  # [B, T, F]
        return torch.log(power @ mel.T + 1e-6)  # [B, T, n_mels]

    return F.l1_loss(_logmel(pred_mag), _logmel(target_mag))


def _spectral_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    pred_mag_1024: torch.Tensor | None = None,
    target_mag_1024: torch.Tensor | None = None,
) -> torch.Tensor:
    loss = 0.0
    for n_fft, hop in ((512, 128), (1024, 256), (2048, 512)):
        if n_fft == 1024 and pred_mag_1024 is not None and target_mag_1024 is not None:
            p_mag, t_mag = pred_mag_1024, target_mag_1024
        else:
            p_mag = _stft_mag(pred, n_fft, hop)
            t_mag = _stft_mag(target, n_fft, hop)
        loss = loss + F.l1_loss(p_mag, t_mag)
    return loss / 3


def _mel_and_spectral_l1(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pred_mag_1024 = _stft_mag(pred, 1024, 256)
    target_mag_1024 = _stft_mag(target, 1024, 256)
    return (
        _mel_l1(pred, target, pred_mag=pred_mag_1024, target_mag=target_mag_1024),
        _spectral_l1(pred, target, pred_mag_1024=pred_mag_1024, target_mag_1024=target_mag_1024),
    )


def _save(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def _init_voice_table_from_spk_emb(predictor, ck: dict) -> tuple[int, int] | None:
    """Copy a trained speaker table into the decoder half of voice_table."""
    sd = ck.get("spk_emb_state_dict")
    if not sd or "weight" not in sd:
        return None
    w = sd["weight"]
    vt = predictor.voice_table
    enc_dim = predictor.enc_dim
    n = min(w.shape[0], vt.shape[0])
    d = min(w.shape[1], vt.shape[1] - enc_dim)
    with torch.no_grad():
        vt[:n, enc_dim : enc_dim + d] = w[:n, :d].to(vt.device, vt.dtype)
    return n, d


def _predictor_loss_cfg(args, out_dir: Path) -> TrainConfig:
    return TrainConfig(
        manifest=Path(args.manifest),
        out_dir=out_dir,
        stage=3,
        dur_loss="mse",
        w_latent=args.pred_w_latent,
    )


def _e2e_features(predictor, batch, pred_cfg, amp_ctx=None):
    ctx = amp_ctx() if amp_ctx is not None else nullcontext()
    with ctx:
        out = predictor_outputs(predictor, batch)
    out = {k: v.float() if torch.is_floating_point(v) else v for k, v in out.items()}
    p_loss, p_parts = _loss_from_outputs(out, batch, pred_cfg, mcep_std=predictor.mcep_std)
    return out, p_loss, p_parts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Chotu-TTS v0.3 end-to-end (stage 3)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stage", type=int, choices=[3], default=3)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--crop-frames", type=int, default=64)
    ap.add_argument("--lr-g", type=float, default=1e-4)
    ap.add_argument("--lr-d", type=float, default=None,
                    help="Discriminator LR (default: min(lr_g, 1e-4) from scratch, 2e-4 with --init-ckpt)")
    ap.add_argument("--lr-voc-mult", type=float, default=None,
                    help="Vocoder LR multiplier (default: 1.0 from scratch, 0.25 with --init-ckpt)")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lr-schedule", choices=["constant", "cosine"], default="cosine")
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--max-minutes", type=float, default=0.0,
                    help="Stop (and save) after this wall-clock budget; 0 = no limit")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp", choices=["none", "fp16", "bf16"], default="none",
                    help="Mixed precision mode (fp16 uses GradScaler on CUDA; bf16 needs no scaler)")
    ap.add_argument("--threads", type=int, default=2, help="torch.set_num_threads value")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-ckpt", default=None, help="Optional .pt with vocoder_state_dict to initialize")
    ap.add_argument("--init-predictor", default=None,
                    help="Predictor checkpoint (e.g. runs/v03_s2/checkpoints/v03_s2_latest.pt)")
    ap.add_argument("--init-voice-table", action=argparse.BooleanOptionalAction, default=True,
                    help="Copy --init-ckpt speaker vectors into voice_table[:, enc_dim:]")
    ap.add_argument("--disc-size", choices=["full", "medium", "fast", "small"], default="medium",
                    help="Discriminator size preset (default: medium)")
    ap.add_argument("--w-adv", type=float, default=1.0)
    ap.add_argument("--w-fm", type=float, default=2.0)
    ap.add_argument("--w-mel", type=float, default=15.0)
    ap.add_argument("--w-spec", type=float, default=1.0)
    ap.add_argument("--w-pred", type=float, default=1.0, help="Predictor feature/duration loss weight")
    ap.add_argument("--freeze-pred-steps", type=int, default=0,
                    help="Freeze predictor and feed GT features to vocoder for the first N steps")
    ap.add_argument("--freeze-predictor", action="store_true",
                    help="Train only the vocoder, on the frozen predictor's own features. Use when "
                         "adversarial training would damage a predictor that is already intelligible")
    ap.add_argument("--pred-w-latent", type=float, default=0.0,
                    help="Weight of the latent->0 regularizer (default 0: latent feeds the vocoder)")
    ap.add_argument("--w-wss", type=float, default=0.0, help="Speaker-similarity loss weight (0 = off)")
    ap.add_argument("--wss-every", type=int, default=1,
                    help="Apply the WSS loss every N steps (1 = every step)")
    ap.add_argument("--w-utmos", type=float, default=0.0, help="UTMOS loss weight (0 = off)")
    ap.add_argument("--utmos-every", type=int, default=1,
                    help="Apply the UTMOS loss every N steps (1 = every step)")
    ap.add_argument("--eval-every", type=int, default=100, help="Held-out eval interval (0 = off)")
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--eval-wss", action="store_true", help="Load WeSpeaker for eval even if not a training loss")
    ap.add_argument("--eval-utmos", action="store_true", help="Load UTMOS for eval even if not a training loss")
    ap.add_argument("--perceptual-device", default=None,
                    help="Device for WSS/UTMOS models (default: --device; 'cpu' saves GPU memory)")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    rows = load_manifest(args.manifest)
    train_rows, val_rows = _split(rows, args.val_fraction, args.seed)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    log_path = out_dir / "train_log.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    init_ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False) if args.init_ckpt else None
    init_pred_ck = torch.load(args.init_predictor, map_location="cpu", weights_only=False) if args.init_predictor else None
    resume_ck = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None

    pred_model_cfg = (
        (resume_ck.get("predictor_config") or resume_ck.get("model_config")) if resume_ck else None
    ) or (
        (init_pred_ck.get("model_config") or init_pred_ck.get("predictor_config")) if init_pred_ck else None
    ) or {}
    voc_model_cfg = (
        (resume_ck.get("vocoder_config") if resume_ck else None)
        or (init_ck.get("vocoder_config") if init_ck else None)
        or {}
    )

    predictor = ChotuV03Predictor(pred_model_cfg).to(args.device).train()
    voc = ChotuV03Vocoder(voc_model_cfg).to(args.device).train()
    if args.disc_size == "small":
        disc = CombinedDiscriminators(
            periods=(2, 3),
            mpd_channels=(8, 16),
            resolutions=((512, 128, 256),),
            mrd_channels=(8, 16),
        ).to(args.device).train()
    elif args.disc_size in ("medium", "fast") and hasattr(CombinedDiscriminators, "from_preset"):
        disc = CombinedDiscriminators.from_preset(args.disc_size).to(args.device).train()
    else:
        disc = CombinedDiscriminators().to(args.device).train()

    lr_d = args.lr_d if args.lr_d is not None else (2e-4 if args.init_ckpt else min(args.lr_g, 1e-4))
    voc_mult = args.lr_voc_mult if args.lr_voc_mult is not None else (0.25 if args.init_ckpt else 1.0)
    gen_groups = [
        {"params": list(predictor.parameters()), "lr": args.lr_g},
        {"params": list(voc.parameters()), "lr": args.lr_g * voc_mult},
    ]
    opt_g = torch.optim.AdamW(gen_groups, betas=(0.8, 0.99), weight_decay=args.weight_decay)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=lr_d, betas=(0.8, 0.99), weight_decay=args.weight_decay)
    for group in list(opt_g.param_groups) + list(opt_d.param_groups):
        group["base_lr"] = group["lr"]
    gen_params = [p for g in opt_g.param_groups for p in g["params"]]
    n_gen = sum(p.numel() for p in gen_params)
    n_disc = sum(p.numel() for p in disc.parameters())
    print(
        f"[stage 3 E2E] trainable: generator {n_gen:,} params "
        f"(vocoder lr x{voc_mult:g}), discriminator {n_disc:,} params (lr_d={lr_d:g})",
        flush=True,
    )
    start_step = 0

    if init_ck is not None:
        sd = init_ck.get("vocoder_state_dict")
        if sd is None:
            raise KeyError(f"{args.init_ckpt}: no vocoder_state_dict")
        missing, unexpected = voc.load_state_dict(sd, strict=False)
        print(f"[init] {args.init_ckpt}: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
        if args.init_voice_table:
            res = _init_voice_table_from_spk_emb(predictor, init_ck)
            if res is not None:
                print(
                    f"[init] voice_table[:, {predictor.enc_dim}:] <- spk_emb "
                    f"({res[0]} rows, {res[1]} dims)",
                    flush=True,
                )

    if init_pred_ck is not None:
        sd = init_pred_ck.get("model_state_dict") or init_pred_ck.get("predictor_state_dict")
        if sd is None:
            raise KeyError(f"{args.init_predictor}: no model_state_dict/predictor_state_dict")
        missing, unexpected = predictor.load_state_dict(sd, strict=False)
        print(
            f"[init-predictor] {args.init_predictor}: missing={len(missing)} unexpected={len(unexpected)}",
            flush=True,
        )

    if resume_ck is not None:
        voc.load_state_dict(resume_ck["vocoder_state_dict"])
        if "predictor_state_dict" in resume_ck:
            predictor.load_state_dict(resume_ck["predictor_state_dict"])
        disc.load_state_dict(resume_ck["disc_state_dict"])
        for name, opt, key in (("opt_g", opt_g, "opt_g_state_dict"), ("opt_d", opt_d, "opt_d_state_dict")):
            try:
                opt.load_state_dict(resume_ck[key])
            except Exception as e:  # param groups changed between runs
                print(f"[resume] {name} state skipped: {e}", flush=True)
        bases_g = [args.lr_g] + [args.lr_g * voc_mult] * (len(opt_g.param_groups) - 1)
        for group, base in zip(opt_g.param_groups, bases_g):
            group["base_lr"] = base
        for group in opt_d.param_groups:
            group["base_lr"] = lr_d
        start_step = int(resume_ck.get("step", 0))
        print(f"[resume] {args.resume} @ step {start_step}", flush=True)
        if start_step >= args.steps:
            print(
                f"[resume] checkpoint is at step {start_step} >= --steps {args.steps}; "
                "nothing to train. --steps is the TOTAL step count, not additional.",
                flush=True,
            )
    elif not args.init_predictor:
        _maybe_init_feature_stats(predictor, train_rows)

    perceptual = None
    if args.w_wss > 0 or args.w_utmos > 0 or args.eval_wss or args.eval_utmos:
        perceptual = PerceptualLosses(
            device=args.perceptual_device or args.device,
            wss=args.w_wss > 0 or args.eval_wss,
            utmos=args.w_utmos > 0 or args.eval_utmos,
        )
        print(
            f"[perceptual] device={args.perceptual_device or args.device} "
            f"wss={args.w_wss > 0 or args.eval_wss} "
            f"utmos={args.w_utmos > 0 or args.eval_utmos}",
            flush=True,
        )

    pred_cfg = _predictor_loss_cfg(args, out_dir)
    cfg = vars(args).copy()
    cfg["manifest"] = str(cfg["manifest"])
    cfg["out_dir"] = str(cfg["out_dir"])

    amp_enabled, amp_dtype, dev_type, use_scaler = _resolve_amp(args.device, args.amp)
    scaler_d = torch.amp.GradScaler(dev_type, enabled=True) if use_scaler else None
    scaler_g = torch.amp.GradScaler(dev_type, enabled=True) if use_scaler else None
    if amp_enabled:
        print(f"[amp] mode={args.amp} device={dev_type} scaler={use_scaler}", flush=True)

    def _amp_ctx():
        return torch.amp.autocast(device_type=dev_type, dtype=amp_dtype) if amp_enabled else nullcontext()

    batches = prefetch(lambda: build_vocoder_batch(
        [train_rows[int(rng.integers(0, len(train_rows)))] for _ in range(args.batch_size)],
        args.crop_frames, rng,
    ))
    t0 = time.perf_counter()
    pred_frozen: bool | None = None
    for step in range(start_step, args.steps):
        freeze_pred = step < args.freeze_pred_steps
        if freeze_pred and pred_frozen is not True:
            for p in predictor.parameters():
                p.requires_grad_(False)
            predictor.eval()
            pred_frozen = True
        elif not freeze_pred and pred_frozen is not False:
            for p in predictor.parameters():
                p.requires_grad_(not args.freeze_predictor)
            predictor.train(not args.freeze_predictor)
            pred_frozen = False

        scale = lr_scale(step, args.steps, args.warmup_steps, args.min_lr_ratio, args.lr_schedule)
        for group in opt_g.param_groups:
            group["lr"] = group["base_lr"] * scale
        for group in opt_d.param_groups:
            group["lr"] = group["base_lr"] * scale

        b = next(batches)
        t_use = int(b["f_mask"].sum(dim=1).min().item())  # read before moving to the GPU
        b = {k: v.to(args.device) for k, v in b.items()}
        wav_gt = b["wav"]
        if t_use <= 2:
            continue
        t_use = min(t_use, args.crop_frames)
        wav_gt = wav_gt[:, : t_use * HOP_80HZ]

        if freeze_pred:
            lf0 = b["lf0"][:, :t_use]
            voi = b["voi"][:, :t_use]
            mcep = b["mcep"][:, :t_use]
            bap = b["bap"][:, :t_use]
            energy = b["energy"][:, :t_use]
            lat = torch.zeros(
                lf0.shape[0], t_use, predictor.n_latent,
                device=lf0.device, dtype=lf0.dtype,
            )
            with torch.no_grad():
                dec_spk = predictor.get_dec_spk(b["spk"])
            p_loss = None
        else:
            with torch.set_grad_enabled(not args.freeze_predictor):
                out, p_loss, p_parts = _e2e_features(predictor, b, pred_cfg, amp_ctx=_amp_ctx)
            lf0 = out["lf0"][:, :t_use]
            voi = out["voi"][:, :t_use]
            mcep = out["mcep"][:, :t_use]
            bap = out["bap"][:, :t_use]
            energy = out["energy"][:, :t_use]
            lat = out["latent"][:, :t_use]
            dec_spk = out["dec_spk"]

        # ---- Discriminator step ----
        # Keep vocoder synthesis in float32 (rfft/irfft/complex/phase cumsum).
        wav_fake = voc(lf0, voi, mcep, bap, lat, energy, dec_spk).float()
        with _amp_ctx():
            real_outs, _ = disc(wav_gt)
            fake_outs, _ = disc(wav_fake.detach())
        d_loss = disc_hinge_loss(
            [r.float() for r in real_outs],
            [f.float() for f in fake_outs],
        )
        opt_d.zero_grad(set_to_none=True)
        if scaler_d is not None:
            scaler_d.scale(d_loss).backward()
            scaler_d.unscale_(opt_d)
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            scaler_d.step(opt_d)
            scaler_d.update()
        else:
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()

        # ---- Generator step ----
        for p in disc.parameters():
            p.requires_grad_(False)
        try:
            with _amp_ctx():
                fake_outs, fake_fmaps = disc(wav_fake)
                with torch.no_grad():
                    _, real_fmaps = disc(wav_gt)
            l_adv = gen_hinge_loss([f.float() for f in fake_outs])
            l_fm = feature_matching_loss(
                [[t.float() for t in fm] for fm in fake_fmaps],
                [[t.float() for t in fm] for fm in real_fmaps],
            )
            l_mel, l_spec = _mel_and_spectral_l1(wav_fake.float(), wav_gt.float())
            g_loss = (
                args.w_adv * l_adv
                + args.w_fm * l_fm
                + args.w_mel * l_mel
                + args.w_spec * l_spec
            )
            if p_loss is not None:
                g_loss = g_loss + args.w_pred * p_loss
                parts = {"pred": p_loss.detach()}
            else:
                parts = {"pred": 0.0}
            if perceptual is not None:
                use_wss = args.w_wss > 0 and (step + 1) % max(args.wss_every, 1) == 0
                use_utmos = args.w_utmos > 0 and (step + 1) % max(args.utmos_every, 1) == 0
                if use_wss or use_utmos:
                    perc = perceptual(wav_fake.float(), wav_gt.float(), FS, use_wss=use_wss, use_utmos=use_utmos)
                    if "wss" in perc:
                        g_loss = g_loss + args.w_wss * perc["wss"].to(g_loss.device, torch.float32)
                        parts["wss"] = perc["wss"].detach()
                    if "utmos" in perc:
                        g_loss = g_loss + args.w_utmos * perc["utmos"].to(g_loss.device, torch.float32)
                        parts["utmos"] = perc["utmos"].detach()

            opt_g.zero_grad(set_to_none=True)
            if scaler_g is not None:
                scaler_g.scale(g_loss).backward()
            else:
                g_loss.backward()
        finally:
            for p in disc.parameters():
                p.requires_grad_(True)
        if scaler_g is not None:
            scaler_g.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(gen_params, 1.0)
            scaler_g.step(opt_g)
            scaler_g.update()
        else:
            torch.nn.utils.clip_grad_norm_(gen_params, 1.0)
            opt_g.step()

        if (step + 1) % args.log_every == 0:
            parts = floats(parts)
            v = lambda x: round(x.detach().item(), 4)  # noqa: E731
            rec = {
                "step": step + 1,
                "stage": 3,
                "g": v(g_loss),
                "d": v(d_loss),
                "adv": v(l_adv),
                "fm": v(l_fm),
                "mel": v(l_mel),
                "spec": v(l_spec),
                **parts,
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            extra = " ".join(f"{k}={val:.4f}" for k, val in parts.items())
            print(
                f"[step {step + 1:5d}] g={rec['g']:.4f} d={rec['d']:.4f} adv={rec['adv']:.4f} "
                f"fm={rec['fm']:.4f} mel={rec['mel']:.4f} spec={rec['spec']:.4f} {extra}",
                flush=True,
            )

        if args.eval_every and (step + 1) % args.eval_every == 0:
            predictor.eval()
            voc.eval()
            with torch.inference_mode():
                eb = build_vocoder_batch(val_rows, args.crop_frames, np.random.default_rng(1234))
                eb = {k: v.to(args.device) for k, v in eb.items()}
                wav_gt_e = eb["wav"]
                fm_e = eb["f_mask"]
                t_e = int(fm_e.sum(dim=1).min().item())
                if t_e > 2:
                    t_e = min(t_e, args.crop_frames)
                    wav_gt_e = wav_gt_e[:, : t_e * HOP_80HZ]
                    out_e = predictor_outputs(predictor, eb)
                    wav_fake_e = voc(
                        out_e["lf0"][:, :t_e],
                        out_e["voi"][:, :t_e],
                        out_e["mcep"][:, :t_e],
                        out_e["bap"][:, :t_e],
                        out_e["latent"][:, :t_e],
                        out_e["energy"][:, :t_e],
                        out_e["dec_spk"],
                    )
                    metrics = audio_metrics(wav_fake_e, wav_gt_e, FS, perceptual)
                    metrics.update(duration_eval(predictor, eb))
                else:
                    metrics = None
            if not freeze_pred:
                predictor.train(not args.freeze_predictor)
            voc.train()
            if metrics is not None:
                rec_e = {"step": step + 1, "stage": 3,
                         **{k: round(v, 4) for k, v in metrics.items()}}
                with (out_dir / "eval_log.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec_e) + "\n")
                print(
                    f"[eval {step + 1:5d}] " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()),
                    flush=True,
                )

        budget_hit = bool(args.max_minutes) and (time.perf_counter() - t0 >= args.max_minutes * 60)
        if (step + 1) % args.save_every == 0 or (step + 1) == args.steps or budget_hit:
            state = {
                "stage": 3,
                "step": step + 1,
                "vocoder_config": voc.config() if hasattr(voc, "config") else {},
                "vocoder_state_dict": voc.state_dict(),
                "predictor_config": predictor.config(),
                "predictor_state_dict": predictor.state_dict(),
                "disc_state_dict": disc.state_dict(),
                "opt_g_state_dict": opt_g.state_dict(),
                "opt_d_state_dict": opt_d.state_dict(),
                "train_config": cfg,
            }
            path = ckpt_dir / f"v03_s3_step{step + 1}.pt"
            _save(path, state)
            _save(ckpt_dir / "v03_s3_latest.pt", state)
            print(f"[save] {ckpt_dir / 'v03_s3_latest.pt'}", flush=True)

        if budget_hit:
            print(f"[budget] {args.max_minutes} min reached at step {step + 1}; saved", flush=True)
            break

    print(f"[done] steps={args.steps} elapsed={time.perf_counter() - t0:.1f}s out={out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
