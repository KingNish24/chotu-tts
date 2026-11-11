"""Training module for Chotu TTS v0.1 (Paradee-derived 40 Hz fast streaming distillation).

Refactored from `paradee/train_40hz_fast_5k.py` with dataclass config (`V01TrainConfig`),
`train_v01(cfg)`, and `main()` CLI (zero hardcoded `/root/` paths).
"""

from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from chotu_tts.train.losses import (
    NorMuon,
    load_utmos_bf16,
    multi_res_stft_loss,
    score_utmos_full_24k,
    trim_memory,
)


@dataclass
class V01TrainConfig:
    """Configuration for Chotu TTS v0.1 distillation training."""

    cache_path: Path = Path("data/teacher_v5_cache.pt")
    ckpt_dir: Path = Path("checkpoints/v01")
    warm_start: Path | None = None
    resume: Path | None = None
    steps: int = 5000
    warmup: int = 100
    eval_every: int = 500
    accum: int = 2
    seg_frames: int = 32
    lr_base: float = 1.5e-4
    lr_min: float = 1.0e-5
    threads: int = 4
    seed: int = 42
    device: str = "cpu"


def _compute_cosine_lr(step_i: int, base_lr: float, min_lr: float, warmup: int, total_steps: int) -> float:
    if step_i < warmup:
        return min_lr + (base_lr - min_lr) * (float(step_i) / max(1.0, float(warmup)))
    progress = float(step_i - warmup) / max(1.0, float(max(1, total_steps - warmup)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _split_optimizer_params(model: torch.nn.Module) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Split 2D hidden weight matrices for NorMuon vs embeddings/norms/biases for AdamW."""
    muon_params: list[torch.nn.Parameter] = []
    adam_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim == 2 and "emb" not in name.lower() and min(param.shape) > 1:
            muon_params.append(param)
        else:
            adam_params.append(param)
    return muon_params, adam_params


def train_v01(cfg: V01TrainConfig) -> dict[str, Any]:
    """Run Chotu TTS v0.1 40 Hz fast streaming training."""
    from chotu_tts.models.v01 import ChotuV01Config, ChotuV01Model

    torch.set_num_threads(max(1, cfg.threads))
    device = torch.device(cfg.device)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)
    if not cfg.cache_path.is_file():
        raise FileNotFoundError(f"Teacher cache not found at {cfg.cache_path}")

    cache_obj = torch.load(cfg.cache_path, map_location="cpu", weights_only=False)
    trn_items = cache_obj["trn_cache"]
    held_items = cache_obj.get("held_cache", [])
    utmos = load_utmos_bf16()

    model_cfg = ChotuV01Config()
    model = ChotuV01Model(model_cfg).to(device)

    muon_params, adam_params = _split_optimizer_params(model)
    opt_muon = NorMuon(muon_params, lr=cfg.lr_base, beta1=0.95, beta2=0.95, nesterov=True, ns_steps=5, weight_decay=0.01)
    opt_adam = torch.optim.AdamW(adam_params, lr=cfg.lr_base, betas=(0.9, 0.98), weight_decay=0.01)

    start_step = 1
    best_loss = float("inf")
    latest_path = cfg.ckpt_dir / "latest.pt"
    best_path = cfg.ckpt_dir / "best.pt"

    if cfg.resume and cfg.resume.is_file():
        ck = torch.load(cfg.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        if "opt_muon" in ck:
            opt_muon.load_state_dict(ck["opt_muon"])
        if "opt_adam" in ck:
            opt_adam.load_state_dict(ck["opt_adam"])
        start_step = int(ck.get("step", 0)) + 1
        best_loss = float(ck.get("best_loss", best_loss))
    elif cfg.warm_start and cfg.warm_start.is_file():
        ck = torch.load(cfg.warm_start, map_location=device, weights_only=False)
        sd = ck.get("model", ck)
        own = model.state_dict()
        loaded = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        own.update(loaded)
        model.load_state_dict(own, strict=False)

    t0 = time.perf_counter()
    last_loss = 0.0
    model.train()
    for step in range(start_step, cfg.steps + 1):
        lr = _compute_cosine_lr(step, cfg.lr_base, cfg.lr_min, cfg.warmup, cfg.steps)
        for pg in opt_muon.param_groups:
            pg["lr"] = lr
        for pg in opt_adam.param_groups:
            pg["lr"] = lr

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)

        step_loss = 0.0
        for _ in range(max(1, cfg.accum)):
            item = trn_items[random.randrange(len(trn_items))]
            ids = torch.as_tensor(item["ids"], dtype=torch.long, device=device)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
            target_wav = torch.as_tensor(item["w_t"], dtype=torch.float32, device=device)
            if target_wav.ndim == 1:
                target_wav = target_wav.unsqueeze(0)

            out = model(ids)
            pred_wav = out["waveform"] if isinstance(out, dict) else (out[0] if isinstance(out, tuple) else out)
            n = min(pred_wav.shape[-1], target_wav.shape[-1])
            loss = (multi_res_stft_loss(pred_wav[..., :n], target_wav[..., :n]) + 0.5 * F.l1_loss(pred_wav[..., :n], target_wav[..., :n])) / max(1, cfg.accum)
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt_muon.step()
        opt_adam.step()
        last_loss = step_loss

        if step % 25 == 0:
            trim_memory()

        if step % cfg.eval_every == 0 or step == cfg.steps:
            eval_utmos = 0.0
            if held_items and utmos is not None:
                model.eval()
                scores = []
                with torch.no_grad():
                    for h in held_items[:4]:
                        h_ids = torch.as_tensor(h["ids"], dtype=torch.long, device=device)
                        if h_ids.ndim == 1:
                            h_ids = h_ids.unsqueeze(0)
                        h_out = model(h_ids)
                        h_wav = h_out["waveform"] if isinstance(h_out, dict) else (h_out[0] if isinstance(h_out, tuple) else h_out)
                        scores.append(score_utmos_full_24k(utmos, h_wav))
                eval_utmos = float(np.mean(scores)) if scores else 0.0
                model.train()

            payload = {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "opt_muon": opt_muon.state_dict(),
                "opt_adam": opt_adam.state_dict(),
                "step": step,
                "best_loss": min(best_loss, last_loss),
                "eval_utmos": eval_utmos,
            }
            torch.save(payload, latest_path)
            if last_loss < best_loss:
                best_loss = last_loss
                torch.save(payload, best_path)
            print(
                f"[v0.1 step {step:05d}/{cfg.steps}] loss={last_loss:.4f} lr={lr:.2e} utmos={eval_utmos:.3f}",
                flush=True,
            )

    return {
        "steps": cfg.steps,
        "best_loss": best_loss,
        "latest_ckpt": str(latest_path),
        "best_ckpt": str(best_path),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Chotu TTS v0.1 (Paradee 40 Hz fast streaming).")
    ap.add_argument("--cache-path", type=Path, required=True, help="Path to precomputed teacher cache .pt")
    ap.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/v01"))
    ap.add_argument("--warm-start", type=Path, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--seg-frames", type=int, default=32)
    ap.add_argument("--lr-base", type=float, default=1.5e-4)
    ap.add_argument("--lr-min", type=float, default=1.0e-5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    cfg = V01TrainConfig(
        cache_path=args.cache_path,
        ckpt_dir=args.ckpt_dir,
        warm_start=args.warm_start,
        resume=args.resume,
        steps=args.steps,
        warmup=args.warmup,
        eval_every=args.eval_every,
        accum=args.accum,
        seg_frames=args.seg_frames,
        lr_base=args.lr_base,
        lr_min=args.lr_min,
        threads=args.threads,
        seed=args.seed,
    )
    train_v01(cfg)


if __name__ == "__main__":
    main()
