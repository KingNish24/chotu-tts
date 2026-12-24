"""Speak unseen lines with a Vietnamese checkpoint and score them with Whisper.

Reports syllable and character error rate per voice. Whisper makes mistakes of
its own, so compare with --wav-dir pointing at the teacher's audio of the same
lines (files named <voice>_<line>.wav). Needs soundfile, soxr and
`mlx-whisper` (Apple) or `faster-whisper` in the environment.

Usage:
  python scripts/eval_vietnamese.py --ckpt runs/vi/main/s3/checkpoints/v03_s3_latest.pt \
      --vocab out/vi/vocab.json --out-dir runs/vi/eval
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VOICES = ["vn_trucly", "vn_minhquan", "vs_thuydung", "vs_adam"]


def words(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", text).lower()).split()


def edits(a, b) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def synthesize(ckpt: str, vocab: str, lines: list[str], out: Path, only: list[str]) -> None:
    import soundfile as sf
    import torch

    sys.path[:0] = [str(ROOT / "src")]
    from chotu_tts.cli.textnorm import text_to_phoneme_ids
    from chotu_tts.models.v03 import ChotuV03Predictor, ChotuV03Vocoder

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    pred = ChotuV03Predictor(ck.get("predictor_config") or ck["model_config"]).eval()
    pred.load_state_dict(ck.get("predictor_state_dict") or ck["model_state_dict"])
    if "vocoder_state_dict" not in ck:  # predictor-only stage: borrow the initial vocoder
        ck = torch.load(ROOT / "runs/vi/init/vocoder.pt", map_location="cpu", weights_only=False)
    voc = ChotuV03Vocoder(ck.get("vocoder_config")).eval()
    voc.load_state_dict(ck["vocoder_state_dict"])
    with torch.inference_mode():
        # A single-voice checkpoint has one row, whatever that voice is called.
        for vi, voice in enumerate(VOICES if pred.num_speakers > 1 else only[:1]):
            if voice not in only:
                continue
            vec = pred.voice_table[vi : vi + 1]
            for i, text in enumerate(lines):
                ids = torch.tensor([text_to_phoneme_ids(text, vocab, voice)])
                _, lf0, voi, mcep, bap, lat, energy = pred.infer_from_voice(ids, vec)
                wav = voc(lf0, voi, mcep, bap, lat, energy, vec[:, pred.enc_dim :])
                sf.write(out / f"{voice}_{i:02d}.wav", wav.squeeze().numpy(), 24000)


def load_asr():
    """Whisper large-v3-turbo: MLX on Apple GPUs, else faster-whisper on CPU."""
    import soundfile as sf
    import soxr

    def audio(path):
        wav, sr = sf.read(path, dtype="float32")
        return soxr.resample(wav, sr, 16000)

    try:
        import mlx_whisper
    except ImportError:
        from faster_whisper import WhisperModel

        model = WhisperModel("deepdml/faster-whisper-large-v3-turbo-ct2", device="cpu", compute_type="int8")
        return lambda p: " ".join(s.text for s in model.transcribe(
            audio(p), language="vi", beam_size=1, condition_on_previous_text=False)[0])
    return lambda p: mlx_whisper.transcribe(
        audio(p), path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language="vi",
        condition_on_previous_text=False, temperature=0.0)["text"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--vocab")
    ap.add_argument("--lines", default=str(ROOT / "data/vi_eval.txt"))
    ap.add_argument("--out-dir")
    ap.add_argument("--wav-dir", help="Score existing audio and skip synthesis")
    ap.add_argument("--voices", default=",".join(VOICES))
    ap.add_argument("--synth-only", action="store_true")
    args = ap.parse_args()

    only = args.voices.split(",")
    lines = Path(args.lines).read_text(encoding="utf-8").splitlines()
    out = Path(args.wav_dir or args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not args.wav_dir:
        synthesize(args.ckpt, args.vocab, lines, out, only)
    if args.synth_only:
        return 0

    transcribe = load_asr()
    rows, tot = [], np.zeros(4)
    for voice in only:
        acc = np.zeros(4)
        for i, text in enumerate(lines):
            hyp = transcribe(out / f"{voice}_{i:02d}.wav")
            r, h = words(text), words(hyp)
            acc += [edits(r, h), len(r), edits(" ".join(r), " ".join(h)), len(" ".join(r))]
            rows.append({"voice": voice, "ref": text, "asr": hyp.strip()})
        tot += acc
        print(f"{voice:12s} syllable_err={acc[0] / acc[1]:.1%} char_err={acc[2] / acc[3]:.1%}", flush=True)
    print(f"{'all':12s} syllable_err={tot[0] / tot[1]:.1%} char_err={tot[2] / tot[3]:.1%}")
    (out / "asr.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
