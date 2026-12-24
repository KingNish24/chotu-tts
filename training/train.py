"""Chotu-TTS v0.3 predictor training entrypoint.

Usage:
    python training/train.py --manifest out/manifest.jsonl --out-dir runs/v03_s1 --steps 1000

Checkpoints are written to <out-dir>/checkpoints/*.pt and can be resumed with
--resume <ckpt>.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from chotu_tts.models.v03 import ChotuV03Predictor, ChotuV03Vocoder
from training.config import TrainConfig, lr_scale
from training.dataset import HOP_80HZ, build_batch, build_vocoder_batch, load_manifest, load_sample, prefetch
from training.eval import audio_metrics, duration_eval
from training.losses import (
    delta_std_loss,
    duration_loss,
    duration_metrics,
    masked_bce_logits,
    masked_l1,
    masked_mse,
)


def _split(rows: list[dict], val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    if val_fraction <= 0 or len(rows) < 2:
        return rows, rows
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    n_val = max(1, int(len(rows) * val_fraction))
    val = [rows[i] for i in idx[:n_val]]
    train = [rows[i] for i in idx[n_val:]] or val
    return train, val


def _apply_stage_freezing(
    model: ChotuV03Predictor, stage: int, stage1_scope: str = "encoder"
) -> list[str]:
    """Train only the components assigned to a stage.

    Stage 1: duration path (A1-4: emb, voice table, encoder, dur head).
    Stage 2: predictor decoder path (A6-10).
    Stage 3: whole predictor except the voice table (legacy/full).
    """
    s1 = ("dur_head", "encoder", "emb.", "voice_table")
    s2 = ("dec_in", "dec_spk_proj", "dec_film", "decoder", "out_head")
    for name, p in model.named_parameters():
        if stage == 1:
            if stage1_scope == "head":
                p.requires_grad_(name.startswith("dur_head"))
            else:
                p.requires_grad_(name.startswith(s1))
        elif stage == 2:
            p.requires_grad_(name.startswith(s2))
        else:
            p.requires_grad_(not name.startswith("voice_table"))
    return [n for n, p in model.named_parameters() if p.requires_grad]


def predictor_outputs(model: ChotuV03Predictor, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Run the predictor up to frame-level acoustic outputs (shared by the predictor and end-to-end stages)."""
    enc, log_dur = model.encode_phonemes(
        batch["ids"], batch["spk"], p_mask=batch["p_mask"]
    )
    exp_enc = torch.gather(
        enc, 1, batch["p2f"].unsqueeze(-1).expand(-1, -1, enc.shape[-1])
    )
    dec_spk = model.get_dec_spk(batch["spk"])
    lf0, voi, mcep, bap, lat, energy = model.decode_frames_voice(
        exp_enc, batch["pos"], dec_spk, f_mask=batch["f_mask"]
    )
    return {
        "log_dur": log_dur,
        "lf0": lf0,
        "voi": voi,
        "mcep": mcep,
        "bap": bap,
        "latent": lat,
        "energy": energy,
        "dec_spk": dec_spk,
    }


def _bap_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """BAP is a probability (sigmoid-squashed), so L1 is the right objective.

    BCE-with-logits on the squashed value has a large irreducible floor
    (best case ~0.31 for a target of 1.0) and vanishing gradients.
    """
    return masked_l1(pred, target, mask)


def _maybe_init_feature_stats(predictor: ChotuV03Predictor, rows: list[dict]) -> None:
    """Populate default mcep/lf0 normalization buffers from the dataset."""
    mcep_is_default = (
        torch.allclose(predictor.mcep_mean, torch.zeros_like(predictor.mcep_mean))
        and torch.allclose(predictor.mcep_std, torch.ones_like(predictor.mcep_std))
    )
    lf0_is_default = (
        torch.allclose(predictor.lf0_mean, torch.tensor(5.0, device=predictor.lf0_mean.device))
        and torch.allclose(predictor.lf0_std, torch.tensor(0.35, device=predictor.lf0_std.device))
    )
    if not (mcep_is_default or lf0_is_default):
        return
    mcep_list = []
    lf0_list = []
    for r in rows:
        s = load_sample(r)
        if mcep_is_default and len(s.mcep):
            mcep_list.append(s.mcep)
        if lf0_is_default and len(s.log_f0):
            v = s.log_f0[s.voicing > 0.5]
            if len(v):
                lf0_list.append(v)
    with torch.no_grad():
        if mcep_is_default and mcep_list:
            m = np.concatenate(mcep_list, axis=0)
            predictor.mcep_mean.copy_(torch.from_numpy(m.mean(axis=0).astype(np.float32)).to(predictor.mcep_mean.device))
            predictor.mcep_std.copy_(torch.from_numpy(np.maximum(m.std(axis=0), 1e-3).astype(np.float32)).to(predictor.mcep_std.device))
        if lf0_is_default and lf0_list:
            f = np.concatenate(lf0_list, axis=0)
            predictor.lf0_mean.fill_(float(f.mean()))
            predictor.lf0_std.fill_(float(max(f.std(), 1e-3)))


def _resolve_amp(device: str, amp: str) -> tuple[bool, torch.dtype | None, str, bool]:
    """Return (autocast_enabled, dtype, device_type, use_grad_scaler)."""
    if amp == "none":
        return False, None, torch.device(device).type, False
    dev_type = torch.device(device).type
    if amp == "fp16":
        if dev_type != "cuda":
            print(f"[amp] fp16 is only supported on CUDA; falling back to none on {dev_type}", flush=True)
            return False, None, dev_type, False
        return True, torch.float16, dev_type, True
    if amp == "bf16":
        return True, torch.bfloat16, dev_type, False
    raise ValueError(f"Unsupported --amp value: {amp!r}")


def floats(parts: dict) -> dict[str, float]:
    """Read loss terms back from the device. Slow on GPUs, so only call when logging."""
    return {k: float(v) for k, v in parts.items()}


def _loss_from_outputs(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: TrainConfig,
    mcep_std: torch.Tensor | None = None,
):
    out = {k: v.float() if torch.is_floating_point(v) else v for k, v in out.items()}
    f_mask = batch["f_mask"]
    l_dur = duration_loss(out["log_dur"], batch["durs"].long(), batch["p_mask"], cfg.dur_loss)
    if mcep_std is not None:
        scale = mcep_std.detach().to(out["mcep"].device, out["mcep"].dtype).clamp(min=1e-3)
        l_mcep = masked_l1((out["mcep"] - batch["mcep"]) / scale, torch.zeros_like(out["mcep"]), f_mask)
    else:
        l_mcep = masked_l1(out["mcep"], batch["mcep"], f_mask)
    l_lf0 = delta_std_loss(out["lf0"], batch["lf0"], f_mask * (batch["voi"] > 0.5).float())
    l_energy = delta_std_loss(out["energy"], batch["energy"], f_mask)
    l_bap = _bap_loss(out["bap"], batch["bap"], f_mask)
    l_voi = masked_bce_logits(
        out["voi"].clamp(1e-4, 1 - 1e-4).logit(), batch["voi"], f_mask
    )
    l_latent = masked_mse(out["latent"], torch.zeros_like(out["latent"]), f_mask)

    total = (
        cfg.w_dur * l_dur
        + cfg.w_mcep * l_mcep
        + cfg.w_lf0 * l_lf0
        + cfg.w_energy * l_energy
        + cfg.w_bap * l_bap
        + cfg.w_voi * l_voi
        + cfg.w_latent * l_latent
    )
    parts = {
        "dur": l_dur.detach(),
        "mcep": l_mcep.detach(),
        "lf0": l_lf0.detach(),
        "energy": l_energy.detach(),
        "bap": l_bap.detach(),
        "voi": l_voi.detach(),
        "latent": l_latent.detach(),
    }
    return total, parts


def _forward_loss(
    model: ChotuV03Predictor,
    batch: dict[str, torch.Tensor],
    cfg: TrainConfig,
    amp_ctx=None,
):
    ctx = amp_ctx() if amp_ctx is not None else nullcontext()
    if cfg.stage == 1:
        # Duration head only: no need to run the decoder.
        with ctx:
            _, log_dur = model.encode_phonemes(
                batch["ids"], batch["spk"], p_mask=batch["p_mask"]
            )
        l_dur = duration_loss(log_dur.float(), batch["durs"].long(), batch["p_mask"], cfg.dur_loss)
        return cfg.w_dur * l_dur, {"dur": l_dur.detach()}
    with ctx:
        out = predictor_outputs(model, batch)
    return _loss_from_outputs(out, batch, cfg, mcep_std=model.mcep_std)


def _val_metrics(model: ChotuV03Predictor, batch: dict[str, torch.Tensor], cfg: TrainConfig):
    """Stage 1 reports alignment similarity; other stages report the loss."""
    if cfg.stage == 1:
        _, log_dur = model.encode_phonemes(batch["ids"], batch["spk"], p_mask=batch["p_mask"])
        return duration_metrics(log_dur, batch["durs"].long(), batch["p_mask"])
    loss, parts = _forward_loss(model, batch, cfg)
    return {"loss": float(loss), **floats(parts)}


def _save_ckpt(path: Path, model, opt, step: int, cfg: TrainConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model_config": model.config(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict() if opt else None,
            "train_config": {k: str(v) if isinstance(v, Path) else v for k, v in cfg.__dict__.items()},
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Chotu-TTS v0.3 predictor")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--crop-frames", type=int, default=96)
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], default=3,
                    help="1: duration path; 2: predictor decoder path; 3: full predictor (voice table frozen)")
    ap.add_argument("--stage1-scope", choices=["head", "encoder"], default="encoder",
                    help="Stage 1: 'encoder' trains emb+voice_table+encoder+dur_head (default); "
                         "'head' trains dur_head only (needs a trained encoder)")
    ap.add_argument("--dur-loss", choices=["mse", "l1"], default="mse")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lr-schedule", choices=["constant", "cosine"], default="cosine")
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--max-minutes", type=float, default=0.0,
                    help="Stop (and save) after this wall-clock budget; 0 = no limit")
    ap.add_argument("--eval-vocoder", default=None,
                    help="Vocoder checkpoint used for audio eval (mel/WSS/UTMOS) in stage 3")
    ap.add_argument("--eval-wss", action="store_true")
    ap.add_argument("--eval-utmos", action="store_true")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp", choices=["none", "fp16", "bf16"], default="none",
                    help="Mixed precision mode (fp16 uses GradScaler on CUDA; bf16 needs no scaler)")
    ap.add_argument("--threads", type=int, default=4, help="torch.set_num_threads value")
    ap.add_argument("--w-latent", type=float, default=TrainConfig.w_latent,
                    help="Latent->0 regularizer; use 0 when warm-starting with a trained vocoder")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args(argv)

    cfg = TrainConfig(
        manifest=Path(args.manifest),
        out_dir=Path(args.out_dir),
        steps=args.steps,
        batch_size=args.batch_size,
        crop_frames=args.crop_frames,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lr_schedule=args.lr_schedule,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
        max_minutes=args.max_minutes,
        stage=args.stage,
        stage1_scope=args.stage1_scope,
        dur_loss=args.dur_loss,
        save_every=args.save_every,
        log_every=args.log_every,
        val_every=args.val_every,
        val_fraction=args.val_fraction,
        device=args.device,
        seed=args.seed,
        w_latent=args.w_latent,
        resume=Path(args.resume) if args.resume else None,
    )

    torch.manual_seed(cfg.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(cfg.seed)
    rows = load_manifest(cfg.manifest)
    train_rows, val_rows = _split(rows, cfg.val_fraction, cfg.seed)

    if cfg.resume is not None and not cfg.model_cfg:
        # Follow the checkpoint's shape (e.g. its number of voices).
        cfg.model_cfg = torch.load(cfg.resume, map_location="cpu", weights_only=False).get("model_config") or {}
    model = ChotuV03Predictor(cfg.model_cfg).to(cfg.device).train()
    trainable = _apply_stage_freezing(model, cfg.stage, cfg.stage1_scope)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"[stage {cfg.stage}] trainable: {len(trainable)} tensors, "
        f"{n_train:,} params ({n_train / n_total:.1%} of {n_total:,}) "
        f"({', '.join(sorted({n.split('.')[0] for n in trainable}))})",
        flush=True,
    )
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    start_step = 0
    lr_step_offset = 0

    if cfg.resume is not None:
        ck = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        if ck.get("optimizer_state_dict"):
            try:
                opt.load_state_dict(ck["optimizer_state_dict"])
            except Exception as e:  # param groups changed between stages
                print(f"[resume] optimizer state skipped: {e}", flush=True)
        start_step = int(ck.get("step", 0))
        prev_stage = ck.get("train_config", {}).get("stage") if isinstance(ck.get("train_config"), dict) else None
        if prev_stage is not None and int(prev_stage) != cfg.stage:
            lr_step_offset = start_step
        print(f"[resume] {cfg.resume} @ step {start_step}", flush=True)
        if start_step >= cfg.steps:
            print(
                f"[resume] checkpoint is at step {start_step} >= --steps {cfg.steps}; "
                "nothing to train. --steps is the TOTAL step count, not additional.",
                flush=True,
            )

    if cfg.stage in (2, 3):
        _maybe_init_feature_stats(model, train_rows)

    ckpt_dir = cfg.out_dir / "checkpoints"
    log_path = cfg.out_dir / "train_log.jsonl"
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    eval_voc = None
    eval_spk_emb = None
    eval_perceptual = None
    if args.eval_vocoder:
        vck = torch.load(args.eval_vocoder, map_location="cpu", weights_only=False)
        eval_voc = ChotuV03Vocoder(vck.get("vocoder_config") or {}).to(cfg.device).eval()
        eval_voc.load_state_dict(vck["vocoder_state_dict"])
        for p in eval_voc.parameters():
            p.requires_grad_(False)
        if vck.get("spk_emb_state_dict"):
            w = vck["spk_emb_state_dict"]["weight"]
            eval_spk_emb = torch.nn.Embedding(w.shape[0], w.shape[1]).to(cfg.device)
            eval_spk_emb.load_state_dict(vck["spk_emb_state_dict"])
            eval_spk_emb.eval()
        if args.eval_wss or args.eval_utmos:
            from training.perceptual import PerceptualLosses

            eval_perceptual = PerceptualLosses(
                device=cfg.device, wss=args.eval_wss, utmos=args.eval_utmos
            )
        print(f"[eval] audio metrics via {args.eval_vocoder}", flush=True)

    amp_enabled, amp_dtype, dev_type, use_scaler = _resolve_amp(cfg.device, args.amp)
    scaler = torch.amp.GradScaler(dev_type, enabled=True) if use_scaler else None
    if amp_enabled:
        print(f"[amp] mode={args.amp} device={dev_type} scaler={use_scaler}", flush=True)

    def _amp_ctx():
        return torch.amp.autocast(device_type=dev_type, dtype=amp_dtype) if amp_enabled else nullcontext()

    batches = prefetch(lambda: build_batch(
        [train_rows[int(rng.integers(0, len(train_rows)))] for _ in range(cfg.batch_size)],
        cfg.crop_frames, rng,
    ))
    t0 = time.perf_counter()
    for step in range(start_step, cfg.steps):
        scale = lr_scale(
            step - lr_step_offset,
            cfg.steps - lr_step_offset,
            cfg.warmup_steps,
            cfg.min_lr_ratio,
            cfg.lr_schedule,
        )
        for group in opt.param_groups:
            group["lr"] = cfg.lr * scale
        batch = next(batches)
        batch = {k: v.to(cfg.device) for k, v in batch.items()}
        loss, parts = _forward_loss(model, batch, cfg, amp_ctx=_amp_ctx)

        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

        if (step + 1) % cfg.log_every == 0:
            parts = floats(parts)
            el = time.perf_counter() - t0
            rec = {"step": step + 1, "loss": loss.detach().item(), "elapsed_s": round(el, 1), **parts}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            detail = " ".join(f"{k}={val:.4f}" for k, val in parts.items())
            print(f"[step {step + 1:5d}] loss={rec['loss']:.4f} {detail}", flush=True)

        if (step + 1) % cfg.save_every == 0 or (step + 1) == cfg.steps:
            path = ckpt_dir / f"v03_s{cfg.stage}_step{step + 1}.pt"
            _save_ckpt(path, model, opt, step + 1, cfg)
            _save_ckpt(ckpt_dir / f"v03_s{cfg.stage}_latest.pt", model, opt, step + 1, cfg)
            print(f"[save] {path}", flush=True)

        if (step + 1) % cfg.val_every == 0:
            model.eval()
            with torch.inference_mode():
                if eval_voc is None:
                    vb = build_batch(val_rows, cfg.crop_frames, np.random.default_rng(0))
                    vb = {k: v.to(cfg.device) for k, v in vb.items()}
                    v = _val_metrics(model, vb, cfg)
                else:
                    vb = build_vocoder_batch(val_rows, cfg.crop_frames, np.random.default_rng(0))
                    vb = {k: v.to(cfg.device) for k, v in vb.items()}
                    out = predictor_outputs(model, vb)
                    t_use = int(vb["f_mask"].sum(dim=1).min().item()) or cfg.crop_frames
                    t_use = min(max(t_use, 1), cfg.crop_frames)
                    dec_spk = (
                        eval_spk_emb(vb["spk"].to(cfg.device))
                        if eval_spk_emb is not None
                        else out["dec_spk"]
                    )
                    wav = eval_voc(
                        out["lf0"][:, :t_use],
                        out["voi"][:, :t_use],
                        out["mcep"][:, :t_use],
                        out["bap"][:, :t_use],
                        out["latent"][:, :t_use],
                        out["energy"][:, :t_use],
                        dec_spk,
                    )
                    v = duration_eval(model, vb)
                    v.update(
                        audio_metrics(
                            wav,
                            vb["wav"][:, : t_use * HOP_80HZ].to(cfg.device),
                            24000,
                            eval_perceptual,
                        )
                    )
            model.train()
            metrics = " ".join(f"{k}={v_:.4f}" for k, v_ in v.items())
            print(f"[val {step + 1:5d}] {metrics}", flush=True)

        if cfg.max_minutes and time.perf_counter() - t0 >= cfg.max_minutes * 60:
            _save_ckpt(ckpt_dir / f"v03_s{cfg.stage}_latest.pt", model, opt, step + 1, cfg)
            print(f"[budget] {cfg.max_minutes} min reached at step {step + 1}; saved", flush=True)
            break

    print(
        f"[done] steps={cfg.steps} elapsed={time.perf_counter() - t0:.1f}s "
        f"out={cfg.out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
