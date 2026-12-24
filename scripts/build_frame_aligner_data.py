"""Build the frame-level phoneme aligner dataset from eSpeak NG.

Generates 16 kHz audio, 80 Hz MFCC-40 features, per-frame phoneme labels and
boundary labels for a set of languages, plus the aligner vocabulary.

Usage:
    python scripts/build_frame_aligner_data.py \
        --text-pool data/espeak_text_pool.jsonl \
        --langs hi,en-us,ta --per-lang 150 \
        --variants 140:40,175:50,210:60,160:70 \
        --out-dir /root/chotu_work_v04/frame_aligner
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torchaudio

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from chotu_tts.cli.espeak_durations import (  # noqa: E402
    set_parameters,
    shutdown,
    synthesize_with_durations,
)
from training.aligner import _resample_antialiased
from training.augment import augment_clip, labels_from_spans, segments_to_spans

SIL = "_"
FRAME_RATE = 80
SR = 16000
ESPEAK_ALIASES = {"fr": "fr-fr"}


def is_silence(ch: str) -> bool:
    return ch.isspace() or unicodedata.category(ch).startswith("P")


def parse_range(value: str) -> tuple[float, float]:
    lo, hi = value.split(":")
    return float(lo), float(hi)


def load_vocab(path: Path) -> tuple[list[str], dict[str, int]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    syms = {
        k
        for k in raw
        if k not in {"BOS", "EOS", "PAD"}
        and not k.startswith("reserved_")
        and not is_silence(k)
    }
    tokens = [SIL, *sorted(syms)]
    return tokens, {t: i for i, t in enumerate(tokens)}


def build_mfcc() -> torchaudio.transforms.MFCC:
    return torchaudio.transforms.MFCC(
        sample_rate=SR,
        n_mfcc=40,
        melkwargs=dict(n_fft=512, win_length=400, hop_length=200, n_mels=80),
    )


def frame_labels(segs: list[dict], t_len: int, tok_to_id: dict[str, int]):
    pieces: list[tuple[int, int, int]] = []
    unknown: set[str] = set()
    for seg in segs:
        chars = seg["phoneme"]
        if not chars:
            continue
        f0 = int(round(seg["start_ms"] * FRAME_RATE / 1000))
        f1 = int(round(seg["end_ms"] * FRAME_RATE / 1000))
        if f1 <= f0:
            continue
        n = len(chars)
        for k, ch in enumerate(chars):
            a = f0 + (f1 - f0) * k // n
            b = f0 + (f1 - f0) * (k + 1) // n
            cls = 0 if is_silence(ch) else tok_to_id.get(ch, 0)
            if cls == 0 and not is_silence(ch):
                unknown.add(ch)
            pieces.append((a, b, cls))

    merged: list[tuple[int, int, int]] = []
    for a, b, c in pieces:
        a, b = max(0, min(a, t_len)), max(0, min(b, t_len))
        if b <= a:
            continue
        if merged and c == 0 and merged[-1][2] == 0 and a <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]), 0)
        else:
            merged.append((a, b, c))

    full: list[tuple[int, int, int]] = []
    pos = 0
    for a, b, c in merged:
        if a > pos:
            full.append((pos, a, 0))
        a = max(a, pos)
        if b > a:
            full.append((a, b, c))
        pos = max(pos, b)
    if pos < t_len:
        full.append((pos, t_len, 0))

    labels = np.zeros(t_len, dtype=np.int16)
    bnd = np.zeros(t_len, dtype=np.uint8)
    for a, b, c in full:
        labels[a:b] = c
        bnd[max(0, a - 1) : min(t_len, a + 2)] = 1
    token_ids = np.array([c for _, _, c in full], dtype=np.int16)
    starts = np.array([a for a, _, _ in full], dtype=np.int32)
    ends = np.array([b for _, b, _ in full], dtype=np.int32)
    optional = (token_ids == 0).astype(np.uint8)
    return labels, bnd, token_ids, starts, ends, optional, unknown


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-pool", default="data/espeak_text_pool.jsonl")
    ap.add_argument("--vocab", default="data/vocab_v04.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--langs", default="hi,en-us,ta")
    ap.add_argument("--per-lang", type=int, default=150)
    ap.add_argument("--variants", default="140:40,175:50,210:60,160:70")
    ap.add_argument("--augment-per-clip", type=int, default=0, help="Augmented variants per clean clip")
    ap.add_argument("--speed-range", default="0.9:1.1")
    ap.add_argument("--stretch-range", default="0.8:1.5")
    ap.add_argument("--max-stretch", type=int, default=2)
    ap.add_argument("--pause-range", default="0.5:2.0")
    ap.add_argument("--snr-range", default="10:40")
    ap.add_argument("--gain-db", type=float, default=4.0)
    ap.add_argument("--clean-frac", type=float, default=0.1)
    ap.add_argument("--max-seconds", type=float, default=15.0)
    ap.add_argument("--lang-list", default=None, help="Optional JSON list of all language codes")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # MFCC on short clips is dominated by thread overhead.
    torch.set_num_threads(1)
    variants = [tuple(int(v) for v in x.split(":")) for x in args.variants.split(",")]
    speed_range = parse_range(args.speed_range)
    stretch_range = parse_range(args.stretch_range)
    pause_range = parse_range(args.pause_range)
    snr_range = parse_range(args.snr_range)

    out = Path(args.out_dir)
    clips_dir = out / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    tokens, tok_to_id = load_vocab(Path(args.vocab))
    (out / "vocab.json").write_text(
        json.dumps({"tokens": tokens, "token_to_id": tok_to_id}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    pool_all: dict[str, list[str]] = {}
    for line in Path(args.text_pool).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("lang") and row.get("text"):
                pool_all.setdefault(row["lang"], []).append(row["text"])
    if args.langs.strip().lower() == "all":
        langs = sorted(pool_all)
    else:
        langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    pool = {l: pool_all[l] for l in langs if l in pool_all}
    all_langs = (
        json.loads(Path(args.lang_list).read_text(encoding="utf-8"))
        if args.lang_list
        else langs
    )
    lang_to_id = {l: i for i, l in enumerate(all_langs)}

    mfcc = build_mfcc()
    manifest = []
    unknown_all: set[str] = set()
    existing = {p.stem for p in clips_dir.glob("*.npz")}
    reused = 0
    try:
        for lang in langs:
            texts = pool.get(lang, [])[: args.per_lang]
            for ti, text in enumerate(texts):
                for vi, (rate, pitch) in enumerate(variants):
                    cid = f"{lang}_{ti:04d}_{vi}"
                    if cid in existing:
                        with np.load(clips_dir / f"{cid}.npz") as z:
                            t_len = int(z["mfcc"].shape[0])
                            n_tok = int(z["token_ids"].shape[0])
                        manifest.append(
                            {
                                "id": cid,
                                "lang": lang,
                                "text": text,
                                "rate": rate,
                                "pitch": pitch,
                                "feat_path": str(clips_dir / f"{cid}.npz"),
                                "frames": t_len,
                                "tokens": n_tok,
                            }
                        )
                        reused += 1
                        continue
                    set_parameters(rate=rate, pitch=pitch)
                    audio, sr, segs = synthesize_with_durations(
                        text, ESPEAK_ALIASES.get(lang, lang)
                    )
                    if not segs:
                        continue
                    wav = _resample_antialiased(audio, sr, SR)
                    dur = len(wav) / SR
                    if dur > args.max_seconds:
                        continue
                    feat = mfcc(torch.from_numpy(wav)[None])[0].T.numpy().astype(np.float32)
                    feat = (feat - feat.mean(0)) / (feat.std(0) + 1e-5)
                    t_len = feat.shape[0]
                    labels, bnd, token_ids, starts, ends, optional, unknown = frame_labels(
                        segs, t_len, tok_to_id
                    )
                    unknown_all |= unknown
                    path = clips_dir / f"{cid}.npz"
                    np.savez(
                        path,
                        mfcc=feat.astype(np.float16),
                        labels=labels,
                        bnd=bnd,
                        lang_id=np.int64(lang_to_id.get(lang, 0)),
                        token_ids=token_ids,
                        token_starts=starts,
                        token_ends=ends,
                        optional=optional,
                    )
                    manifest.append(
                        {
                            "id": cid,
                            "lang": lang,
                            "text": text,
                            "rate": rate,
                            "pitch": pitch,
                            "feat_path": str(path),
                            "frames": t_len,
                            "tokens": int(len(token_ids)),
                        }
                    )

                    if args.augment_per_clip > 0:
                        wav_t = torch.from_numpy(wav)
                        base_spans, _ = segments_to_spans(segs, tok_to_id, t_len)
                        for k in range(args.augment_per_clip):
                            seed = int(
                                hashlib.md5(f"{cid}_{k}_{args.seed}".encode()).hexdigest()[:8],
                                16,
                            )
                            rng = np.random.default_rng(seed)
                            if rng.random() < args.clean_frac:
                                aug_wav, aug_spans = wav_t, base_spans
                            else:
                                aug_wav, aug_spans = augment_clip(
                                    wav_t,
                                    base_spans,
                                    SR,
                                    rng,
                                    speed_range=speed_range,
                                    stretch_range=stretch_range,
                                    max_stretch=args.max_stretch,
                                    pause_range=pause_range,
                                    snr_range=snr_range,
                                    gain_db=args.gain_db,
                                )
                            aug_feat = mfcc(aug_wav[None])[0].T.numpy().astype(np.float32)
                            aug_feat = (aug_feat - aug_feat.mean(0)) / (aug_feat.std(0) + 1e-5)
                            aug_t = aug_feat.shape[0]
                            la, ba, ta, sa, ea, oa = labels_from_spans(aug_spans, aug_t)
                            aid = f"{cid}_aug{k}"
                            apath = clips_dir / f"{aid}.npz"
                            np.savez(
                                apath,
                                mfcc=aug_feat.astype(np.float16),
                                labels=la,
                                bnd=ba,
                                lang_id=np.int64(lang_to_id.get(lang, 0)),
                                token_ids=ta,
                                token_starts=sa,
                                token_ends=ea,
                                optional=oa,
                            )
                            manifest.append(
                                {
                                    "id": aid,
                                    "base_id": cid,
                                    "aug": k,
                                    "lang": lang,
                                    "text": text,
                                    "rate": rate,
                                    "pitch": pitch,
                                    "feat_path": str(apath),
                                    "frames": aug_t,
                                    "tokens": int(len(ta)),
                                }
                            )
            print(f"{lang}: {sum(1 for m in manifest if m['lang'] == lang)} clips", flush=True)
    finally:
        shutdown()

    (out / "manifest.jsonl").write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in manifest) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {len(manifest)} clips ({reused} reused), {len(tokens)} classes, "
        f"{sum(m['frames'] for m in manifest) / FRAME_RATE / 3600:.2f} h -> {out}",
        flush=True,
    )
    if unknown_all:
        print("unknown symbols (mapped to silence):", "".join(sorted(unknown_all)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
