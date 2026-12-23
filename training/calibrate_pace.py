"""Correct speaking pace: shift predicted log-durations so held-out clips keep their length.

A log-duration MSE loss predicts the geometric mean, which is always too short.

Usage:
  python training/calibrate_pace.py --ckpt s2.pt --manifest manifest_with_feats.jsonl \
      --vocoder runs/vi/init/vocoder.pt --voices vn_clone --out paced.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from chotu_tts.models.v03 import ChotuV03Predictor
from training.dataset import load_manifest, load_sample
from training.train import _split


def pace_shift(log_dur: np.ndarray, durs: np.ndarray) -> float:
    def ratio(s: float) -> float:
        return np.maximum(np.round(np.exp(np.clip(log_dur + s, 0, 4.5))), 1).sum() / durs.sum()

    return float(min(np.arange(-0.4, 0.4, 0.005), key=lambda s: abs(ratio(s) - 1)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--vocoder", help="Checkpoint to take the vocoder from (default: --ckpt)")
    ap.add_argument("--voices", required=True, help="Comma-separated names, in voice table order")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    voc = torch.load(args.vocoder, map_location="cpu", weights_only=False) if args.vocoder else ck
    cfg = ck.get("predictor_config") or ck["model_config"]
    sd = ck.get("predictor_state_dict") or ck["model_state_dict"]
    model = ChotuV03Predictor(cfg).eval()
    model.load_state_dict(sd)
    pred, true = [], []
    with torch.inference_mode():
        for row in _split(load_manifest(args.manifest), 0.05, 0)[1]:
            s = load_sample(row)
            pred.append(model.encode_phonemes(torch.from_numpy(s.ids)[None], torch.tensor([s.spk_id]))[1][0].numpy())
            true.append(s.durs)
    shift = pace_shift(np.concatenate(pred), np.concatenate(true))
    sd = {k: v.clone() for k, v in sd.items()}
    sd["dur_head.2.bias"] += shift
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_config": cfg, "predictor_config": cfg, "model_state_dict": sd, "predictor_state_dict": sd,
                "vocoder_config": voc["vocoder_config"], "vocoder_state_dict": voc["vocoder_state_dict"],
                "voices": args.voices.split(",")}, args.out)
    print(f"[ok] log-duration shift {shift:+.3f} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
