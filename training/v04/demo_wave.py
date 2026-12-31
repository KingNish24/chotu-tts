"""Synthesize a demo WAV from a v04-12k checkpoint + report seam clicks.

    python -m training.v04.demo_wave --ckpt runs/v04_12k_s2/checkpoints/ckpt_best.pt \
        --text "hello world from chotu" --out demo.wav
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from chotu_tts.models.v04.predictor import ChotuV04Predictor, seam_click_energy
from training.v04.dataset12k import ipa_to_ids, load_vocab, phonemize_ipa


def main() -> None:
    ap = argparse.ArgumentParser(description="v04-12k waveform demo")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--text", default="hello world from chotu")
    ap.add_argument("--speaker", type=int, default=0)
    ap.add_argument("--lang", default="en-us")
    ap.add_argument("--out", default="demo_12k.wav")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    ck = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    model = ChotuV04Predictor(ck["predictor_config"]).to(args.device)
    model.load_state_dict(ck["pred_state_dict"], strict=True)
    model.eval()

    vocab = load_vocab()
    ipa = phonemize_ipa(args.text, args.lang)
    ids, stress, tone, _kept = ipa_to_ids(ipa, vocab)
    ids_t = torch.tensor([ids], dtype=torch.long, device=args.device)
    stress_t = torch.tensor([stress], dtype=torch.long, device=args.device)
    tone_t = torch.tensor([tone], dtype=torch.long, device=args.device)
    spk_t = torch.tensor([args.speaker], dtype=torch.long, device=args.device)
    with torch.no_grad():
        durs, wav, frames = model.infer_single(ids_t, spk_t, stress=stress_t, tone=tone_t)
    wav_np = wav[0].detach().cpu().numpy()
    rms = float(np.sqrt(np.mean(wav_np ** 2))) if wav_np.size else 0.0
    peak = float(np.max(np.abs(wav_np))) if wav_np.size else 0.0
    clicks = seam_click_energy(wav.detach().cpu())
    print(f"ipa={ipa!r} ids={ids}")
    print(f"durs={durs.tolist()} frames={frames.shape[1]} samples={wav_np.size} dur_s={wav_np.size/12000:.2f}")
    print(f"rms={rms:.4f} peak={peak:.4f}")
    print("clicks: " + " ".join(f"{k}={v:.3f}" for k, v in clicks.items()))
    import soundfile as sf

    sf.write(args.out, np.clip(wav_np, -1.0, 1.0), 12000, subtype="PCM_16")
    print(f"wrote {Path(args.out)} (12 kHz)")


if __name__ == "__main__":
    main()
