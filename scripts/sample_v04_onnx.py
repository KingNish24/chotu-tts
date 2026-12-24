"""Synthesize sample WAVs from an exported Chotu-TTS v0.4 ONNX model.

Usage:
    python scripts/sample_v04_onnx.py \
        --export-dir /root/chotu_tts_v04/export_v04 \
        --labels /root/chotu_work_v04/all_labels_spk.jsonl \
        --out-dir samples_v04
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf

from chotu_tts.inference.onnx_v04 import ChotuV04OnnxSession, text_ipa_to_v04_inputs

ESPEAK_ALIASES = {"fr": "fr-fr"}

SAMPLES = [
    ("en-us", "Hello, this is Chotu speaking from the version zero point four model."),
    ("hi", "नमस्ते, मैं चोटू हूँ।"),
    ("es", "Hola, soy Chotu y estoy aprendiendo a hablar."),
    ("de", "Hallo, ich bin Chotu und lerne gerade sprechen."),
    ("fr", "Bonjour, je suis Chotu et j'apprends à parler."),
    ("ru", "Привет, я Чоту и учусь говорить."),
    ("ja", "こんにちは、チョトゥです。"),
    ("cmn", "你好，我是 Chotu。"),
]


def _wire_espeakng() -> None:
    try:
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        if hasattr(EspeakWrapper, "set_data_path"):
            EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    except ImportError:
        pass


def phonemize(text: str, lang: str) -> str:
    from phonemizer.backend import EspeakBackend

    backend = EspeakBackend(language=ESPEAK_ALIASES.get(lang, lang))
    return backend.phonemize([text], strip=True)[0]


def lang_to_voice(labels_path: Path) -> dict[str, int]:
    mapping: dict[str, int] = {}
    if not labels_path.is_file():
        return mapping
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        lang = row.get("lang")
        if lang and lang not in mapping and row.get("spk_id") is not None:
            mapping[str(lang)] = int(row["spk_id"])
    return mapping


def main() -> int:
    ap = argparse.ArgumentParser(description="Sample an exported v0.4 ONNX model.")
    ap.add_argument("--export-dir", default="/root/chotu_tts_v04/export_v04")
    ap.add_argument("--labels", default="/root/chotu_work_v04/all_labels_spk.jsonl")
    ap.add_argument("--vocab", default="data/vocab_v04.json")
    ap.add_argument("--out-dir", default="samples_v04")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--voice", type=int, default=None, help="Force one voice index for all samples")
    args = ap.parse_args()

    _wire_espeakng()
    session = ChotuV04OnnxSession(args.export_dir)
    voices = lang_to_voice(Path(args.labels))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"speakers={session.num_speakers} voice_floats={session.voice_floats} "
        f"sample_rate={session.sample_rate}"
    )
    for i, (lang, text) in enumerate(SAMPLES):
        ipa = phonemize(text, lang)
        ids, stress, tone = text_ipa_to_v04_inputs(ipa, args.vocab)
        if ids.size == 0:
            print(f"[skip] {lang}: no phonemes")
            continue
        voice = args.voice if args.voice is not None else voices.get(lang, i % max(session.num_speakers, 1))
        wav, sr = session.synthesize(ids, stress, tone, voice=voice, speed=args.speed)
        path = out_dir / f"{i:02d}_{lang}_spk{voice:03d}.wav"
        sf.write(str(path), wav, sr)
        print(f"[ok] {lang} spk={voice} {len(wav) / sr:.2f}s -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
