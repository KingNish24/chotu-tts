"""Precompute 12 kHz prototype cache: ids/stress/tone/durs/wav per row.

One-time pass (phonemize + eSpeak durations + polyphase resample) writing
``<out>/<stem>.npz`` per utterance so training never repeats DSP/G2P work.

    python -m training.v04.prep12k --manifest hybrid-data/manifest.jsonl \
        --data-dir hybrid-data --voice af_bella --out runs/cache12k_af_bella
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from training.v04.dataset12k import load_manifest, load_sample_12k, load_vocab


def main() -> None:
    ap = argparse.ArgumentParser(description="Cache 12kHz samples for v04 training")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--voice", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang", default="en-us")
    ap.add_argument("--uniform-durations", action="store_true")
    ap.add_argument("--max-rows", type=int, default=0)
    args = ap.parse_args()

    rows = load_manifest(args.manifest)
    if args.voice:
        rows = [r for r in rows if r.get("voice") == args.voice or str(r.get("voice_id", "")) == args.voice]
    if args.max_rows:
        rows = rows[: args.max_rows]
    vocab = load_vocab()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ok = skip = 0
    for i, row in enumerate(rows):
        stem = Path(row.get("file") or row.get("audio_path") or f"row{i}").stem
        dest = out / f"{stem}.npz"
        if dest.exists():
            skip += 1
            continue
        s = load_sample_12k(row, args.data_dir, vocab, lang=args.lang,
                            use_espeak_durations=not args.uniform_durations)
        if s is None:
            skip += 1
            continue
        np.savez_compressed(dest, ids=s.ids, stress=s.stress, tone=s.tone,
                            durs=s.durs, wav=s.wav, spk_id=s.spk_id, frames=s.frames)
        ok += 1
        if ok % 25 == 0:
            print(f"[prep] {ok} done elapsed={time.time()-t0:.0f}s", flush=True)
    print(f"[prep] ok={ok} skip={skip} rows={len(rows)} -> {out} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
