"""Generate additional single-speaker (af_bella) training audio with V03 ONNX.

Reads the espeak text pool, skips texts already in the existing manifest,
synthesizes with the released V03 ONNX backend at 24 kHz, and appends new
rows to an output manifest. Resumable: existing WAVs are skipped.

    python -m training.v04.gen_af_bella --target-hours 1.15 \
        --pool /root/chotu-tts-v04/data/espeak_text_pool.jsonl \
        --existing /root/hybrid-data/manifest.jsonl \
        --out-dir runs/gen_af_bella --voice af_bella
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate af_bella utterances via V03 ONNX")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--existing", default=None, help="Manifest whose texts/seconds count toward the target")
    ap.add_argument("--existing-voice", default="af_bella")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--voice", default="af_bella")
    ap.add_argument("--target-hours", type=float, default=1.15)
    ap.add_argument("--max-new", type=int, default=0, help="0 = until target hours reached")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--repo-id", default="KingNish/Chotu-TTS-v0.3")
    ap.add_argument("--onnx-choice", default="int8_mm")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    wav_dir = out_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    man_path = out_dir / "manifest.jsonl"

    seen_texts: set[str] = set()
    have_seconds = 0.0
    have_n = 0
    if args.existing and Path(args.existing).exists():
        for line in Path(args.existing).open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("voice") == args.existing_voice:
                seen_texts.add(" ".join(str(r.get("text", "")).split()).lower())
                have_seconds += float(r.get("dur", 0.0))
                have_n += 1
    # Resume: count our own output manifest too.
    if man_path.exists():
        for line in man_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            seen_texts.add(" ".join(str(r.get("text", "")).split()).lower())
            have_seconds += float(r.get("dur", 0.0))
            have_n += 1
    target_seconds = args.target_hours * 3600.0
    print(f"[gen] existing voice={args.existing_voice} n={have_n} hours={have_seconds/3600:.3f} target={args.target_hours}h", flush=True)

    import torch  # noqa: F401  (backend import needs it regardless)
    torch.set_num_threads(max(1, args.threads))
    from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path

    tts = OnnxBackend(model_path=get_onnx_model_path(args.onnx_choice, repo_id=args.repo_id),
                      vocab_path=get_vocab_path(repo_id=args.repo_id))
    voice_path = get_voice_path(args.voice, repo_id=args.repo_id)

    pool = []
    for line in Path(args.pool).open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("lang", "en-us") != "en-us":
            continue
        text = " ".join(str(r.get("text", "")).split())
        if not text or len(text) > 300:
            continue
        key = text.lower()
        if key in seen_texts:
            continue
        pool.append((str(r.get("id", "")), text))
    print(f"[gen] pool candidates={len(pool)}", flush=True)

    import soundfile as sf

    man = man_path.open("a", encoding="utf-8")
    t0 = time.time()
    made = 0
    total_sec = have_seconds
    for pid, text in pool:
        if total_sec >= target_seconds:
            break
        if args.max_new and made >= args.max_new:
            break
        idx = have_n + made
        fname = f"{args.voice}_{idx:05d}.wav" if args.voice == args.existing_voice else f"{args.voice}_gen{idx:05d}.wav"
        path = wav_dir / fname
        if path.exists():
            continue
        try:
            audio = tts.synthesize(text, voice=args.voice, voice_path=voice_path)
        except Exception as e:
            print(f"[gen] skip {pid}: {type(e).__name__}: {e}", flush=True)
            continue
        audio = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
        dur = audio.size / 24000.0
        if dur < 0.5 or dur > 25.0:
            continue
        sf.write(str(path), audio, 24000, subtype="PCM_16")
        man.write(json.dumps({"file": fname, "voice": args.voice, "voice_id": 0,
                              "text": text, "dur": round(dur, 2)}) + "\n")
        man.flush()
        made += 1
        total_sec += dur
        if made % 25 == 0:
            el = time.time() - t0
            print(f"[gen] made={made} total={total_sec/3600:.3f}h rate={made/max(el,1e-9):.2f} utt/s elapsed={el:.0f}s", flush=True)
    man.close()
    print(f"[gen] DONE made={made} total_hours={total_sec/3600:.3f} elapsed={time.time()-t0:.0f}s -> {man_path}", flush=True)


if __name__ == "__main__":
    main()
