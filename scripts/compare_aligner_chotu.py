"""Compare the frame aligner against Chotu-TTS duration-head predictions.

Generates audio with the Chotu v0.4 predictor + vocoder, runs the Looped XSA
frame aligner on that audio, and compares per-phoneme durations.

Usage:
    python scripts/compare_aligner_chotu.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

_REPO = Path(__file__).resolve().parents[1]
_SCRIPTS = Path(__file__).resolve().parent
for _p in (_REPO, _SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bench_v04_pt as bench  # noqa: E402
from chotu_tts.inference.onnx_v04 import text_ipa_to_v04_inputs  # noqa: E402
from chotu_tts.models.v04_ipa.prosody import split_prosody  # noqa: E402
from training.aligner import _resample_antialiased  # noqa: E402
from training.frame_aligner import LoopedXSAFrameAligner, viterbi_align  # noqa: E402

CHOTU_PRED = "/root/chotu_tts_v04/runs/v04_predictor/checkpoints/ckpt_best.pt"
CHOTU_VOC = "/root/chotu_tts_v04/runs/v04_vocoder/checkpoints/voc_best.pt"
FA_CKPT = "/root/chotu_tts_v04/runs/frame_aligner_3lang/ckpt_best.pt"
FA_DATA = Path("/root/chotu_work_v04/frame_aligner_3lang")
LABELS = "/root/chotu_work_v04/all_labels_spk.jsonl"
MANIFEST = "/root/chotu_work_v04/frame_aligner_3lang/manifest.jsonl"
V04_VOCAB = "data/vocab_v04.json"
OUT_DIR = Path("/root/chotu_tts_v04/aligner_check")

CASES = [
    ("en-us", "Hello world, this is Chotu speaking."),
    ("hi", "नमस्ते दुनिया, मैं चोटू हूँ।"),
    ("ta", "வணக்கம் உலகம், நான் சோட்டு."),
]


def is_silence(ch: str) -> bool:
    import unicodedata

    return ch.isspace() or unicodedata.category(ch).startswith("P")


def tokens_for_ipa(ipa: str, tok_to_id: dict[str, int]):
    raw = []
    for ch in ipa:
        raw.append(0 if is_silence(ch) else tok_to_id.get(ch, 0))
    merged: list[int] = []
    for c in raw:
        if merged and c == 0 and merged[-1] == 0:
            continue
        merged.append(c)
    if not merged or merged[0] != 0:
        merged.insert(0, 0)
    if merged[-1] != 0:
        merged.append(0)
    return np.asarray(merged, dtype=np.int64), np.asarray([c == 0 for c in merged])


def lang_ids(langs: set[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in Path(MANIFEST).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["lang"] in langs and row["lang"] not in out:
            with np.load(row["feat_path"]) as z:
                out[row["lang"]] = int(z["lang_id"])
    return out


def pair_phones(a: list[str], b: list[str]) -> list[tuple[int, int]]:
    import difflib

    sm = difflib.SequenceMatcher(a=a, b=b)
    pairs = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            pairs.extend((i1 + k, j1 + k) for k in range(i2 - i1))
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--free",
        action="store_true",
        help="No token sequence: read out the aligner's frame-level phoneme predictions",
    )
    ap.add_argument("--langs", default=None, help="Optional comma-separated filter")
    args = ap.parse_args()

    torch.set_num_threads(4)
    bench._wire_espeakng()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    vocab = json.loads((FA_DATA / "vocab.json").read_text(encoding="utf-8"))
    tok_to_id = vocab["token_to_id"]
    id_to_tok = {i: t for t, i in tok_to_id.items()}

    fa_ck = torch.load(FA_CKPT, map_location="cpu", weights_only=False)
    fa = LoopedXSAFrameAligner(**fa_ck["model_config"])
    fa.load_state_dict(fa_ck["state_dict"])
    fa.eval()

    predictor, vocoder, voc_film = bench.load_models(Path(CHOTU_PRED), Path(CHOTU_VOC))
    voices = bench.lang_to_voice(Path(LABELS))
    lid = lang_ids({c[0] for c in CASES})

    v04_vocab = json.loads(Path(V04_VOCAB).read_text(encoding="utf-8"))
    mfcc = torchaudio.transforms.MFCC(
        sample_rate=16000,
        n_mfcc=40,
        melkwargs=dict(n_fft=512, win_length=400, hop_length=200, n_mels=80),
    )

    wanted = {x.strip() for x in args.langs.split(",")} if args.langs else None
    cases = [c for c in CASES if wanted is None or c[0] in wanted]
    for lang, text in cases:
        ipa = bench.phonemize(text, lang)
        ids_np, stress_np, tone_np = text_ipa_to_v04_inputs(ipa, V04_VOCAB)
        if ids_np.size == 0:
            print(f"[{lang}] no v0.4 phonemes")
            continue
        spk_idx = bench._clamp_voice(voices.get(lang, 0), predictor.num_speakers)
        ids = torch.from_numpy(ids_np)[None]
        stress = torch.from_numpy(stress_np)[None]
        tone = torch.from_numpy(tone_np)[None]
        spk = torch.tensor([spk_idx])

        durs_chotu, *_, wav, _, _ = bench.synth(
            predictor, vocoder, voc_film, ids, stress, tone, spk
        )
        sf.write(str(OUT_DIR / f"chotu_{lang}.wav"), wav.numpy(), 24000)

        wav16 = _resample_antialiased(wav.numpy(), 24000, 16000)
        feat = mfcc(torch.from_numpy(wav16)[None])[0].T.numpy().astype(np.float32)
        feat = (feat - feat.mean(0)) / (feat.std(0) + 1e-5)
        t_len = feat.shape[0]
        tokens, optional = tokens_for_ipa(ipa, tok_to_id)

        with torch.no_grad():
            phone, bnd, _ = fa(
                torch.from_numpy(feat)[None],
                torch.tensor([t_len]),
                torch.tensor([lid.get(lang, 0)]),
            )
            lp = phone[0].log_softmax(-1).numpy()
            bp = torch.sigmoid(bnd[0]).numpy()

        if args.free:
            runs: list[list[int]] = []
            for c in lp.argmax(-1).tolist():
                if runs and runs[-1][0] == c:
                    runs[-1][1] += 1
                else:
                    runs.append([c, 1])
            print(f"\n=== {lang} (free decode, no token sequence) ===\nIPA: {ipa}")
            print("runs:", " ".join(f"{id_to_tok.get(c, '?')}x{n}" for c, n in runs))
            print(
                "free phones:",
                "".join(id_to_tok.get(c, "?") for c, n in runs if c != 0),
            )
            print(
                "espeak phones:",
                "".join(c for c in split_prosody(ipa)[0] if not is_silence(c)),
            )
            continue

        dur_fa = viterbi_align(lp, bp, tokens, optional)

        base, _, _ = split_prosody(ipa)
        chars_v04 = [c for c in base if c in v04_vocab]
        chotu_phones = [
            (c, int(d))
            for c, d in zip(chars_v04, durs_chotu.tolist())
            if not is_silence(c)
        ]
        fa_phones = [
            (id_to_tok.get(int(c), "?"), int(d))
            for c, d in zip(tokens, dur_fa)
            if int(c) != 0
        ]
        pairs = pair_phones([p[0] for p in chotu_phones], [p[0] for p in fa_phones])

        chotu_total = int(durs_chotu.sum())
        chotu_sil = int(
            sum(d for c, d in zip(chars_v04, durs_chotu.tolist()) if is_silence(c))
        )
        fa_total = int(dur_fa.sum())
        fa_sil = int(dur_fa[tokens == 0].sum())

        print(f"\n=== {lang} ===\nIPA: {ipa}")
        print(f"Chotu total phoneme frames: {sum(d for _, d in chotu_phones)}")
        print(f"FA    total phoneme frames: {sum(d for _, d in fa_phones)}")
        print(f"Chotu silence frames: {chotu_sil}  (all tokens: {chotu_total})")
        print(f"FA    silence frames: {fa_sil}  (all tokens: {fa_total} = T)")
        print(f"{'ph':>4} {'chotu':>6} {'fa':>5} {'diff':>6}")
        diffs = []
        for i, j in pairs:
            c, dc = chotu_phones[i]
            _, df = fa_phones[j]
            diffs.append(abs(dc - df))
            print(f"{c:>4} {dc:6d} {df:5d} {dc - df:6d}")
        if diffs:
            print(f"matched={len(diffs)} MAE={np.mean(diffs):.2f} frames "
                  f"({np.mean(diffs) * 12.5:.1f} ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
