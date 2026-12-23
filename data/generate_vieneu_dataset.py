"""Speak prepared Vietnamese lines with VieNeu-TTS v3 Turbo (Apache-2.0 teacher).

Kokoro has no Vietnamese, so this replaces generate_kokoro_dataset.py. Run it in
its own environment: ``pip install vieneu==3.7.1 "tokenizers<1" soundfile soxr``.
Safe to stop and rerun; finished clips are skipped. Use --shard i/n for workers.

Usage:
  python data/generate_vieneu_dataset.py --text out/vi/text.jsonl --out-dir out/vi/wavs --shard 0/3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

SPEAKERS = {
    "vn_trucly": "Trúc Ly", "vn_minhquan": "Minh Quân",
    "vs_thuydung": "Thùy Dung", "vs_adam": "Adam",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ref-audio", help="Speak every line in the voice of this 3-8 s clip. "
                    "Only use a voice that is yours or that you have permission to clone.")
    args = ap.parse_args()

    import soundfile as sf
    import soxr
    from vieneu import Vieneu

    i, n = map(int, args.shard.split("/"))
    rows = [json.loads(x) for x in Path(args.text).read_text(encoding="utf-8").splitlines()][i::n]
    rows = rows[: args.limit or None]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tts = Vieneu(precision="int8")

    def who(row: dict) -> dict:
        return {"ref_audio": args.ref_audio} if args.ref_audio else {"voice": SPEAKERS[row["voice"]]}

    t0, secs, bad = time.time(), 0.0, 0
    for k, r in enumerate(rows):
        path = out / f"{r['id']}.wav"
        if path.exists():
            continue
        try:
            wav = np.asarray(tts.infer(r["text"], temperature=0.8, **who(r))).squeeze()
            wav = soxr.resample(wav.astype(np.float32), tts.sample_rate, 24000)
            tmp = path.with_suffix(".tmp")
            sf.write(tmp, wav, 24000, format="WAV", subtype="PCM_16")
            tmp.rename(path)
            secs += len(wav) / 24000
        except Exception as e:  # keep going; the clip is simply absent
            bad += 1
            print(f"[skip] {r['id']}: {e!r}", flush=True)
        if (k + 1) % 50 == 0:
            print(f"[{args.shard}] {k + 1}/{len(rows)} audio={secs / 60:.1f}m "
                  f"speed={secs / (time.time() - t0):.1f}x bad={bad}", flush=True)
    print(f"[done {args.shard}] audio={secs / 60:.1f}m bad={bad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
