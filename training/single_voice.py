"""Reduce a multi-voice predictor checkpoint to one voice row for fine-tuning.

The new row starts from an existing voice (or the mean of all) and is then
trained on the new speaker's data.

Usage:
  python training/single_voice.py --ckpt runs/vi/main/s2/checkpoints/v03_s2_latest.pt \
      --seed-voice 0 --out runs/vi/clone/init.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seed-voice", type=int, default=-1, help="Row to start from; -1 averages all rows")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = dict(ck["model_state_dict"])
    table = sd["voice_table"]
    row = table.mean(0, keepdim=True) if args.seed_voice < 0 else table[args.seed_voice : args.seed_voice + 1]
    sd["voice_table"] = row.clone()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"step": 0, "model_config": {**ck["model_config"], "num_speakers": 1}, "model_state_dict": sd}, out)
    print(f"[ok] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
