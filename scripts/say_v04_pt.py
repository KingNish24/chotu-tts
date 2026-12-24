"""Synthesize arbitrary text with the PyTorch v0.4 predictor + vocoder.

Usage:
    python scripts/say_v04_pt.py --text "Hello" --lang en-us --out hello.wav
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import soundfile as sf
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (_REPO_ROOT, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bench_v04_pt as bench  # noqa: E402
from chotu_tts.inference.onnx_v04 import text_ipa_to_v04_inputs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Say arbitrary text with the v0.4 PyTorch models.")
    ap.add_argument("--text", required=True)
    ap.add_argument("--lang", default="en-us")
    ap.add_argument("--spk", type=int, default=None, help="Voice index (default: language voice)")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--vocab", default="data/vocab_v04.json")
    ap.add_argument("--labels", default="/root/chotu_work_v04/all_labels_spk.jsonl")
    ap.add_argument(
        "--predictor-ckpt",
        default="/root/chotu_tts_v04/runs/v04_predictor/checkpoints/ckpt_best.pt",
    )
    ap.add_argument(
        "--vocoder-ckpt",
        default="/root/chotu_tts_v04/runs/v04_vocoder/checkpoints/voc_best.pt",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    bench._wire_espeakng()
    predictor, vocoder, voc_film = bench.load_models(
        Path(args.predictor_ckpt), Path(args.vocoder_ckpt)
    )
    voices = bench.lang_to_voice(Path(args.labels))
    spk_idx = args.spk if args.spk is not None else voices.get(args.lang, 0)
    spk_idx = bench._clamp_voice(spk_idx, predictor.num_speakers)

    ipa = bench.phonemize(args.text, args.lang)
    ids_np, stress_np, tone_np = text_ipa_to_v04_inputs(ipa, args.vocab)
    if ids_np.size == 0:
        raise SystemExit(f"No phonemes for {args.text!r} ({args.lang})")
    ids = torch.from_numpy(ids_np)[None]
    stress = torch.from_numpy(stress_np)[None]
    tone = torch.from_numpy(tone_np)[None]
    spk = torch.tensor([spk_idx])

    *_, wav, t_pred, t_voc = bench.synth(
        predictor, vocoder, voc_film, ids, stress, tone, spk
    )
    wav_n, peak = bench._peak_normalize(wav)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), wav_n.numpy(), 24000)
    print(
        f"ipa={ipa!r} spk={spk_idx} {len(wav) / 24000:.2f}s "
        f"raw_peak={peak:.4f} pred={t_pred:.3f}s voc={t_voc:.3f}s -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
