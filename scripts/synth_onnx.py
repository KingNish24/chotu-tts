"""Speak the evaluation lines with an exported ONNX model, exactly as the app does.

Usage: python scripts/synth_onnx.py MODEL.onnx VOCAB.json VOICE.bin OUT_DIR [voice_name]
"""
import sys
from pathlib import Path

import soundfile as sf

from chotu_tts import OnnxBackend

model, vocab, vec, out = sys.argv[1:5]
name = sys.argv[5] if len(sys.argv) > 5 else "vn_clone"
tts = OnnxBackend(model_path=model, vocab_path=vocab)
Path(out).mkdir(parents=True, exist_ok=True)
lines = (Path(__file__).resolve().parents[1] / "data/vi_eval.txt").read_text(encoding="utf-8").splitlines()
for i, text in enumerate(lines):
    sf.write(f"{out}/{name}_{i:02d}.wav", tts.synthesize(text, voice=name, voice_path=vec), 24000)
