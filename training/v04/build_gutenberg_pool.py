"""Build an English sentence pool from Project Gutenberg plain text.

Lightweight text-only download (no audio streaming, safe on low-RAM boxes).
Filters to clean 40-200 char sentences, NFC-normalized, de-duplicated.

    python -m training.v04.build_gutenberg_pool --id 1342 --out runs/gutenberg_pool.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
import urllib.request
from pathlib import Path

START_MARK = "*** START OF THE PROJECT GUTENBERG EBOOK"
END_MARK = "*** END OF THE PROJECT GUTENBERG EBOOK"


def fetch_text(gutenberg_id: str) -> str:
    url = f"https://www.gutenberg.org/files/{gutenberg_id}/{gutenberg_id}-0.txt"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def extract_sentences(text: str) -> list[str]:
    if START_MARK in text:
        text = text.split(START_MARK, 1)[1]
        # Drop the remainder of the marker line itself.
        text = text.split("\n", 1)[1] if "\n" in text else text
    if END_MARK in text:
        text = text.split(END_MARK, 1)[0]
    text = unicodedata.normalize("NFC", text)
    # Strip illustration captions / editorial brackets and markdown-ish noise.
    text = re.sub(r"\[Illustration:[^\]]*\]", " ", text)
    text = re.sub(r"\[[^\]]{0,120}\]", " ", text)
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    parts = re.split(r"(?<=[.!?])\s+", text)
    out: list[str] = []
    seen: set[str] = set()
    for s in parts:
        s = s.strip().strip('"“”')
        if not (40 <= len(s) <= 200):
            continue
        if not re.search(r"[A-Za-z]", s):
            continue
        if s.count(" ") < 5:
            continue
        # Reject front/back-matter and editorial fragments: must look like
        # narrative prose (capital start, terminal punctuation, no markers).
        low = s.lower()
        if any(w in low for w in ("gutenberg", "chittingham", "chitting ", "publisher", "illustration", "austenians", "janites")):
            continue
        if not re.match(r'^["“\']?[A-Z]', s):
            continue
        if not re.search(r"[.!?]\s*[\"”']?$", s):
            continue
        if "--" in s or "_" in s:
            continue
        key = low
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Gutenberg English sentence pool")
    ap.add_argument("--id", default="1342", help="Gutenberg ebook id (default 1342 = Pride and Prejudice)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max", type=int, default=1500)
    ap.add_argument("--skip", type=int, default=0, help="Skip first N sentences (e.g. editorial introduction)")
    args = ap.parse_args()
    text = fetch_text(args.id)
    sents = extract_sentences(text)[args.skip : args.skip + args.max]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for i, s in enumerate(sents):
            f.write(json.dumps({"id": f"gut{i:05d}", "lang": "en-us", "text": s, "source": f"gutenberg{args.id}"}) + "\n")
    print(f"[pool] wrote {len(sents)} sentences -> {out}", flush=True)
    for s in sents[:3]:
        print(f"  {s[:100]}", flush=True)


if __name__ == "__main__":
    main()
