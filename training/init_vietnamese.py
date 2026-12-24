"""Turn the released English v0.3 checkpoint into a Vietnamese starting point.

The model shape is unchanged: tones and implosives use unused embedding rows, and
the voice table keeps four rows, each seeded from an English voice of that gender.

Usage:
  python training/init_vietnamese.py --out-dir runs/vi/init
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from chotu_tts.cli.hub import get_pt_model_path
from chotu_tts.cli.vi_g2p import VI_EXTRA_VOCAB, VI_TONES

SEED_VOICES = {
    "vn_trucly": "af_heart", "vn_minhquan": "am_michael",
    "vs_thuydung": "af_bella", "vs_adam": "am_adam",
}
STRESS_ID, D_ID, B_ID = 156, 46, 44


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="Defaults to the Hugging Face v0.3 checkpoint")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    torch.manual_seed(0)
    src = torch.load(args.ckpt or get_pt_model_path(), map_location="cpu", weights_only=True)
    sd = {k: v.clone() for k, v in src["pred_state_dict"].items()}
    emb = sd["emb.weight"]
    scale = emb.std() * 0.3
    for t in VI_TONES:
        emb[VI_EXTRA_VOCAB[t]] = emb[STRESS_ID] + torch.randn(emb.shape[1]) * scale
    emb[VI_EXTRA_VOCAB["ɗ"]], emb[VI_EXTRA_VOCAB["ɓ"]] = emb[D_ID].clone(), emb[B_ID].clone()
    sd["voice_table"] = sd["voice_table"][[src["voices"].index(v) for v in SEED_VOICES.values()]]

    cfg = {**src["predictor_config"], "num_speakers": len(SEED_VOICES)}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"step": 0, "model_config": cfg, "model_state_dict": sd}, out / "predictor.pt")
    torch.save({"vocoder_config": src["vocoder_config"],
                "vocoder_state_dict": src["vocoder_state_dict"]}, out / "vocoder.pt")
    print(f"[ok] {out}/predictor.pt and vocoder.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
