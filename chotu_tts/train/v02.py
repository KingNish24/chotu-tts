"""Training module for Chotu TTS v0.2 (V2.5-FAST O(1) BLIT + Folded Min-Phase Vocoder & E2E).

Refactored from `tiny/ablate_v25_fast.py` with dataclass config (`V02TrainConfig`),
`train_v02(cfg)`, and `main()` CLI (zero hardcoded `/root/` paths).
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from chotu_tts.train.data import HOP, FeatureMemmapDataset
from chotu_tts.train.losses import OvernightLoss, trim_memory


@dataclass
class V02TrainConfig:
    """Configuration for Chotu TTS v0.2 training."""

    data_dir: Path = Path("data/kokoro_8v")
    ckpt_dir: Path = Path("checkpoints/v02")
    steps: int = 450
    batch_size: int = 3
    crop_frames: int = 96
    lr_max: float = 6e-4
    lr_min: float = 6e-5
    lookahead: int = 1
    threads: int = 2
    seed: int = 42
    device: str = "cpu"


def _sample_vocoder_batch(
    ds: FeatureMemmapDataset,
    cids: np.ndarray,
    crop_f: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(cids)
    lf0 = torch.full((bsz, crop_f), 5.2, dtype=torch.float32)
    voi = torch.zeros((bsz, crop_f), dtype=torch.float32)
    mcep = torch.zeros((bsz, crop_f, 36), dtype=torch.float32)
    bap = torch.full((bsz, crop_f, 5), 0.5, dtype=torch.float32)
    wav = torch.zeros((bsz, crop_f * HOP), dtype=torch.float32)

    for bi, ci in enumerate(cids):
        c = ds.get_clip(int(ci))
        t_len = len(c["lf0"])
        s = int(rng.integers(0, t_len - crop_f + 1)) if t_len > crop_f else 0
        avail = min(crop_f, t_len - s)
        lf0[bi, :avail] = torch.from_numpy(c["lf0"][s : s + avail])
        voi[bi, :avail] = torch.from_numpy(c["v"][s : s + avail])
        mcep[bi, :avail] = torch.from_numpy(c["mcep"][s : s + avail])
        bap[bi, :avail] = torch.from_numpy(c["bap"][s : s + avail])
        pcm = ds.read_pcm(c["pcm_offset"], c["pcm_len"], s * HOP, crop_f * HOP)
        wav[bi] = torch.from_numpy(pcm)
    return lf0, voi, mcep, bap, wav


def train_v02(cfg: V02TrainConfig) -> dict[str, Any]:
    """Train Chotu TTS v0.2 (V2.5-FAST O(1) BLIT + Folded Minimum-Phase vocoder)."""
    from chotu_tts.models.v02 import ChotuV02Config, ChotuV02Model

    torch.set_num_threads(max(1, cfg.threads))
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device(cfg.device)

    cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)
    ds = FeatureMemmapDataset(cfg.data_dir)
    criterion = OvernightLoss().to(device)

    model_cfg = ChotuV02Config(lookahead=cfg.lookahead)
    model = ChotuV02Model(model_cfg).to(device)
    voc = getattr(model, "vocoder", model)

    opt = torch.optim.AdamW(voc.parameters(), lr=cfg.lr_max, betas=(0.8, 0.99), weight_decay=1e-4)
    voc.train()
    t0 = time.perf_counter()
    last_loss = 0.0

    try:
        for step in range(1, cfg.steps + 1):
            lr = cfg.lr_min + 0.5 * (cfg.lr_max - cfg.lr_min) * (1.0 + math.cos(math.pi * (step - 1) / max(1, cfg.steps)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            cids = rng.choice(ds.train_idx, size=min(cfg.batch_size, len(ds.train_idx)), replace=False)
            lf0_t, v_t, mc_t, bap_t, gt_t = [x.to(device) for x in _sample_vocoder_batch(ds, cids, cfg.crop_frames, rng)]

            opt.zero_grad(set_to_none=True)
            pred_w = voc(lf0_t, v_t, mc_t, bap_t)
            sc, mag, mel80, band, _, _, _, _ = criterion(pred_w, gt_t)
            loss = sc + mag + 2.0 * mel80 + 0.5 * band + 0.5 * F.l1_loss(pred_w, gt_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(voc.parameters(), 2.0)
            opt.step()
            last_loss = float(loss.item())

            if step % 150 == 0 or step == cfg.steps:
                trim_memory()
                print(
                    f"[v0.2 step {step:04d}/{cfg.steps}] loss={last_loss:.4f} mel80={mel80.item():.4f} lr={lr:.2e}",
                    flush=True,
                )

        ckpt_path = cfg.ckpt_dir / "v02_best.pt"
        torch.save(
            {
                "config": model_cfg.__dict__,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "vocoder_state_dict": {k: v.detach().cpu() for k, v in voc.state_dict().items()},
                "step": cfg.steps,
                "loss": last_loss,
            },
            ckpt_path,
        )
    finally:
        ds.close()

    return {
        "steps": cfg.steps,
        "loss": last_loss,
        "ckpt_path": str(cfg.ckpt_dir / "v02_best.pt"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Chotu TTS v0.2 (V2.5-FAST hybrid DSP vocoder).")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/v02"))
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--batch-size", type=int, default=3)
    ap.add_argument("--crop-frames", type=int, default=96)
    ap.add_argument("--lr-max", type=float, default=6e-4)
    ap.add_argument("--lr-min", type=float, default=6e-5)
    ap.add_argument("--lookahead", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    train_v02(
        V02TrainConfig(
            data_dir=args.data_dir,
            ckpt_dir=args.ckpt_dir,
            steps=args.steps,
            batch_size=args.batch_size,
            crop_frames=args.crop_frames,
            lr_max=args.lr_max,
            lr_min=args.lr_min,
            lookahead=args.lookahead,
            threads=args.threads,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
