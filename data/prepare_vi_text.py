"""Select short conversational Vietnamese lines and assign voices.

Input is one or more plain-text files with a sentence per line. Text is stored
already normalized, so the teacher and the phonemizer read the same words.

Usage:
  python data/prepare_vi_text.py --input lines.txt --out out/vi/text.jsonl --count 8000
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from chotu_tts.cli.hub import get_vocab_path
from chotu_tts.cli.vi_g2p import (
    VI_EXTRA_VOCAB,
    is_english_word,
    normalize_vi,
    phonemize_vi,
    region_of,
)

VOICES = ["vn_trucly", "vn_minhquan", "vs_thuydung", "vs_adam"]
ACRONYM = re.compile(r"\b[A-ZĐ]{2,}\b")
WORD = re.compile(r"[^\W\d_]+")


def keep(line: str) -> bool:
    if ACRONYM.search(line) or re.search(r"mô hình ngôn ngữ|trí tuệ nhân tạo|[%:()]", line, re.IGNORECASE):
        return False
    words = WORD.findall(line)
    english = sum(is_english_word(w) for w in words)
    return 2 <= len(words) <= 24 and english <= max(1, len(words) // 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--conversation", default=str(Path(__file__).with_name("vi_conversation.txt")),
                    help="Casual lines; each is spoken by every voice")
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=8000)
    ap.add_argument("--english-share", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--voices", default=",".join(VOICES), help="vn_* is Northern, vs_* Southern")
    args = ap.parse_args()

    voices = args.voices.split(",")
    rng = random.Random(args.seed)
    vocab = set(json.loads(Path(get_vocab_path()).read_text(encoding="utf-8"))) | set(VI_EXTRA_VOCAB)
    lines = sorted({ln.strip() for p in args.input for ln in Path(p).read_text(encoding="utf-8").splitlines()})
    lines = [ln for ln in lines if ln and keep(ln)]
    rng.shuffle(lines)
    # Short lines first within a random order: conversation is mostly short turns.
    lines.sort(key=lambda ln: rng.random() + 0.02 * len(ln.split()))
    mixed = [ln for ln in lines if any(is_english_word(w) for w in WORD.findall(ln))]
    plain = [ln for ln in lines if not any(is_english_word(w) for w in WORD.findall(ln))]
    n_mixed = min(len(mixed), int(args.count * args.english_share))
    chosen = [(ln, voices[i % len(voices)]) for i, ln in enumerate(mixed[:n_mixed] + plain[: args.count - n_mixed])]
    casual = [ln for ln in Path(args.conversation).read_text(encoding="utf-8").splitlines() if ln.strip()]
    chosen = [(ln, v) for ln in casual for v in voices] + chosen

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ln, voice in chosen:
        text = normalize_vi(ln)
        phones = phonemize_vi(text, region_of(voice), normalized=True)
        if set(phones) <= vocab:
            rows.append({"text": text, "voice": voice, "phonemes": phones})
    rng.shuffle(rows)
    with out.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"id": f"vi{i:06d}", **r}, ensure_ascii=False) + "\n")
    print(f"[ok] {len(rows)} lines ({n_mixed} with English) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
