"""Build a deduplicated multilingual text pool for live eSpeak synthesis.

Downloads only the FLEURS `train.tsv` text files (no audio), filters short/long
lines, deduplicates exact and near-duplicates (MinHash LSH + Jaccard), and
removes overlap with the existing real FLEURS transcripts.

Usage:
    python scripts/build_text_pool.py \
        --manifest data/fleurs_uccharan_manifest.json \
        --existing-labels /root/chotu_work_v04/all_labels_spk.jsonl \
        --out data/espeak_text_pool.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_PRIME = np.uint64(4294967311)  # 2**32 + 15
_NUM_HASH = 64
_A = np.random.default_rng(0).integers(1, int(_PRIME), size=_NUM_HASH, dtype=np.uint64)
_B = np.random.default_rng(1).integers(0, int(_PRIME), size=_NUM_HASH, dtype=np.uint64)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = _PUNCT.sub(" ", text)
    return _WS.sub(" ", text).strip()


def _shingle_hashes(text: str, n: int = 5) -> np.ndarray:
    t = f" {normalize(text)} "
    if len(t) < n:
        return np.zeros(0, dtype=np.uint64)
    hashes = [
        int.from_bytes(hashlib.blake2b(t[i : i + n].encode("utf-8"), digest_size=8).digest(), "little")
        for i in range(len(t) - n + 1)
    ]
    return np.asarray(hashes, dtype=np.uint64)


def signature(text: str) -> np.ndarray:
    hs = _shingle_hashes(text) % _PRIME
    if hs.size == 0:
        return np.zeros(_NUM_HASH, dtype=np.uint64)
    return ((_A[:, None] * hs[None, :] + _B[:, None]) % _PRIME).min(axis=1)


def jaccard(a: str, b: str) -> float:
    sa, sb = set(_shingle_hashes(a).tolist()), set(_shingle_hashes(b).tolist())
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(len(sa | sb), 1)


class Deduper:
    """MinHash LSH index for near-duplicate detection."""

    def __init__(self, bands: int = 16, rows: int = 4, threshold: float = 0.8):
        self.bands = bands
        self.rows = rows
        self.threshold = threshold
        self.buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
        self.texts: list[str] = []

    def _keys(self, sig: np.ndarray):
        for b in range(self.bands):
            chunk = sig[b * self.rows : (b + 1) * self.rows]
            yield (b, tuple(int(x) for x in chunk))

    def add(self, text: str) -> None:
        idx = len(self.texts)
        self.texts.append(text)
        for key in self._keys(signature(text)):
            self.buckets.setdefault(key, []).append(idx)

    def is_duplicate(self, text: str) -> bool:
        candidates: set[int] = set()
        for key in self._keys(signature(text)):
            candidates.update(self.buckets.get(key, ()))
        return any(jaccard(text, self.texts[j]) >= self.threshold for j in candidates)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build a deduplicated text pool for eSpeak.")
    ap.add_argument("--manifest", default="data/fleurs_uccharan_manifest.json")
    ap.add_argument("--existing-labels", default="/root/chotu_work_v04/all_labels_spk.jsonl")
    ap.add_argument("--out", default="data/espeak_text_pool.jsonl")
    ap.add_argument("--langs", default=None, help="Optional comma-separated uccharan codes")
    ap.add_argument("--per-lang", type=int, default=150)
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--max-words", type=int, default=30)
    ap.add_argument("--max-chars", type=int, default=250)
    ap.add_argument("--jaccard", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    entries = manifest["supported"]
    if args.langs:
        wanted = {c.strip() for c in args.langs.split(",") if c.strip()}
        entries = [e for e in entries if e["uccharan_code"] in wanted]

    deduper = Deduper(threshold=args.jaccard)
    existing_path = Path(args.existing_labels)
    if existing_path.is_file():
        for line in existing_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                text = json.loads(line).get("text") or ""
                if text.strip():
                    deduper.add(text)
        print(f"seeded deduper with {len(deduper.texts)} existing transcripts", flush=True)

    selected: list[tuple[str, str]] = []
    for entry in entries:
        lang, cfg = entry["uccharan_code"], entry["fleurs_config"]
        tsv = hf_hub_download("google/fleurs", f"data/{cfg}/train.tsv", repo_type="dataset")
        rows: list[str] = []
        for line in Path(tsv).read_text(encoding="utf-8").splitlines():
            fields = line.split("\t")
            if len(fields) < 4:
                continue
            text = (fields[3] or fields[2]).strip()
            if not (args.min_words <= len(text.split()) <= args.max_words):
                continue
            if not (10 <= len(text) <= args.max_chars):
                continue
            if not normalize(text):
                continue
            rows.append(text)
        random.Random(args.seed + sum(map(ord, lang))).shuffle(rows)

        kept = 0
        for text in rows:
            if kept >= args.per_lang:
                break
            if deduper.is_duplicate(text):
                continue
            deduper.add(text)
            selected.append((lang, text))
            kept += 1
        print(f"{lang:>5}: {kept:3d} kept from {len(rows):5d} train lines", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for i, (lang, text) in enumerate(selected):
            fh.write(
                json.dumps(
                    {"id": f"{lang}_{i:05d}", "lang": lang, "text": text, "source": "fleurs_train"},
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"\nwrote {len(selected)} sentences across {len({l for l, _ in selected})} languages -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
