"""Extract V03 predictor per-phoneme durations and align them to v04 IPA tokens.

V03's duration head emits one duration per phoneme of V03's own (kokoro)
phoneme stream; v04 consumes eSpeak-ipa phonemes with stress split into a
feature. This tool bridges the two: for each manifest row it

  1. loads the released V03 PyTorch checkpoint and reads ``log_dur``,
  2. aligns the V03 phoneme string to the v04 (eSpeak-ipa) phoneme string,
  3. redistributes V03 durations across the aligned v04 tokens.

Usage::

    python scripts/v03_durations.py --manifest runs/manifest_af_bella_1h.jsonl \
        --out runs/v03_durations_50.jsonl --limit 50
"""
from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path

import numpy as np


def _load_v03():
    import torch
    from huggingface_hub import hf_hub_download

    from chotu_tts.models.v03.predictor import ChotuV03Predictor

    pt = hf_hub_download("KingNish/Chotu-TTS-v0.3", "chotu_tts_v0_3.pt")
    ckpt = torch.load(pt, map_location="cpu", weights_only=False)
    m = ChotuV03Predictor(ckpt["predictor_config"])
    m.load_state_dict(ckpt["pred_state_dict"], strict=True)
    m.eval()
    return m


def v03_durations(model, ids: list[int]) -> list[int]:
    """Run V03 encoder + duration head, return integer 80 Hz frame durations."""
    import torch

    ids_t = torch.tensor([ids], dtype=torch.long)
    with torch.inference_mode():
        spk = torch.zeros(1, dtype=torch.long)
        _, log_dur = model.encode_phonemes(ids_t, spk, p_mask=None)
        durs = torch.clamp(torch.round(torch.exp(torch.clamp(log_dur[0], 0.0, 4.5))), min=1.0).long()
    return [int(x) for x in durs.tolist()]


def align_streams(src: str, dst: str) -> list[int]:
    """Map each dst index to a src index (clamped, proportional over gaps).

    Every returned index is a valid ``range(len(src))`` entry so downstream
    sharing is always in bounds.
    """
    n_src = len(src)
    if n_src == 0:
        return [0] * len(dst)
    sm = difflib.SequenceMatcher(a=src, b=dst, autojunk=False)
    out = [0] * len(dst)
    for tag, i0, i1, j0, j1 in sm.get_opcodes():
        if tag == "equal":
            for k in range(j1 - j0):
                out[j0 + k] = min(n_src - 1, i0 + k)
            continue
        # Non-equal span: distribute dst tokens across the src span.
        n_s = max(i1 - i0, 1)
        n_d = max(j1 - j0, 1)
        for k in range(j1 - j0):
            rel = (k * n_s) // n_d if i1 > i0 else 0
            idx = i0 + rel
            if i1 == i0:
                # pure insert: borrow from nearest src neighbour
                idx = min(n_src - 1, max(0, i0 - 1))
            out[j0 + k] = min(n_src - 1, max(0, idx))
    return out


def redistribute(src_durs: list[int], mapping: list[int]) -> list[int]:
    """Give each dst token a share of its mapped src duration."""
    n = len(src_durs)
    cnt = [0] * n
    for i in mapping:
        cnt[i] += 1
    out = []
    for j, i in enumerate(mapping):
        share = cnt[i] if cnt[i] > 0 else 1
        out.append(max(1, int(round(src_durs[i] / share))))
    return out


def rescale_to_total(durs: list[int], total: int) -> list[int]:
    """Scale ``durs`` so they sum exactly to ``total`` (min 1 per token).

    V03's duration head systematically undershoots the real audio length
    (measured ~0.85x), so we stretch the redistributed labels to fill the
    utterance's actual 80 Hz frame count. Proportions between phonemes are
    preserved.
    """
    n = len(durs)
    if n == 0 or total <= 0:
        return durs
    arr = [max(1, int(d)) for d in durs]
    s = sum(arr)
    if s == 0:
        return arr
    scaled = [max(1, int(round(d * total / s))) for d in arr]
    # Fix the rounding drift on the largest token.
    diff = total - sum(scaled)
    if diff != 0:
        idx = max(range(n), key=lambda k: scaled[k])
        scaled[idx] = max(1, scaled[idx] + diff)
    return scaled


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract + align V03 durations to v04 tokens")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--no-rescale", action="store_true",
                    help="Keep raw V03 totals instead of stretching to the audio frame count")
    ap.add_argument("--lang", default="en-us")
    args = ap.parse_args()

    from training.v04.dataset12k import ipa_to_ids, load_vocab, phonemize_ipa

    import uccharan  # kokoro stream for V03

    vocab = load_vocab()
    v3_vocab_dict = v03_vocab()
    v03 = _load_v03()
    rows = [json.loads(l) for l in Path(args.manifest).open(encoding="utf-8") if l.strip()]
    rows = rows[: args.limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats = {"rows": 0, "total_frames_gt": 0, "total_frames_v03": 0, "align_ratio": []}

    with out_path.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            text = r["text"]
            # v04 eSpeak-ipa stream
            e_ipa = phonemize_ipa(text, args.lang)
            v4_ids, v4_stress, _tone, v4_base = ipa_to_ids(e_ipa, vocab)
            # v03 kokoro stream -> ids -> durations
            k_ipa = uccharan.phonemize(text, args.lang, profile="kokoro")
            v3_ids, v3_kept = kokoro_to_v03_ids(k_ipa, v3_vocab_dict)
            all_durs = v03_durations(v03, v3_ids)
            # Drop the BOS/EOS wrapper durations to match ``kept`` chars.
            v3_durs = all_durs[1:-1]

            mapping = align_streams(v3_kept, v4_base)
            mapped = redistribute(v3_durs, mapping)
            gt_total = int(round(float(r.get("dur", 0.0)) * 80))
            if not args.no_rescale and gt_total > 0:
                mapped = rescale_to_total(mapped, gt_total)
            rec = {
                "id": r.get("file"), "text": text,
                "v03_ipa": v3_kept, "v03_durs": v3_durs, "v03_total": int(sum(v3_durs)),
                "v04_ipa": v4_base, "v04_ids": v4_ids, "v04_stress": v4_stress,
                "mapped_durs": mapped, "mapped_total": int(sum(mapped)),
                "gt_total": gt_total,
                "rescaled": not args.no_rescale,
            }
            f.write(json.dumps(rec) + "\n")
            stats["rows"] += 1
            stats["total_frames_gt"] += rec["gt_total"]
            stats["total_frames_v03"] += rec["v03_total"]
            stats["align_ratio"].append(rec["v03_total"] / max(rec["gt_total"], 1))
            if (i + 1) % 10 == 0:
                print(f"[{i+1}/{len(rows)}] ok {r.get('file')}", flush=True)

    arr = np.array(stats["align_ratio"])
    print("rows", stats["rows"], "->", out_path)
    print("gt_frames", stats["total_frames_gt"], "v03_frames", stats["total_frames_v03"])
    print("mean ratio v03/gt", round(float(arr.mean()), 3),
          "median", round(float(np.median(arr)), 3))


def v03_vocab() -> dict[str, int]:
    from huggingface_hub import hf_hub_download

    vpath = hf_hub_download("KingNish/Chotu-TTS-v0.3", "vocab.json")
    return json.loads(Path(vpath).read_text(encoding="utf-8"))


def kokoro_to_v03_ids(k_ipa: str, vocab: dict[str, int]) -> tuple[list[int], str]:
    """Mirror ``textnorm.text_to_phoneme_ids``: BOS 0, keep known chars, EOS 0.

    Returns ``(ids, kept_chars)`` where ``kept_chars`` is the phoneme string
    that actually produced those ids (unknown chars are dropped so the two
    stay in sync for alignment).
    """
    ids = [0]
    kept = []
    for ch in k_ipa:
        if ch in vocab:
            ids.append(int(vocab[ch]))
            kept.append(ch)
    ids.append(0)
    return ids, "".join(kept)


if __name__ == "__main__":
    main()
