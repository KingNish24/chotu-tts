from __future__ import annotations

# Public release version label (hardcoded for now).
VERSION = "v0.3"
HF_REPO_ID = "KingNish/Chotu-TTS-v0.3"

# Default model artifact on Hugging Face.
DEFAULT_CTTS_FILE = "chotu_v0_3_int8.ctts"
CTTS_FILES = {
    "int8": "chotu_v0_3_int8.ctts",
    "fp32": "chotu_v0_3_fp32.ctts",
}
DEFAULT_PT_FILE = "chotu_tts_v0_3.pt"
DEFAULT_ONNX_FILE = "chotu_tts_v0_3_int8_mm.onnx"  # fast default; can be overridden
ONNX_FILES = {
    "fp32": "chotu_tts_v0_3_fp32.onnx",
    "int8_mm": "chotu_tts_v0_3_int8_mm.onnx",
    "int8_all": "chotu_tts_v0_3_int8_all.onnx",
}

DEFAULT_VOICE = "af_bella"
VOICES = [
    "af_heart",
    "am_fenrir",
    "am_michael",
    "af_bella",
    "am_adam",
    "bf_emma",
    "bm_lewis",
    "af_nicole",
]

SAMPLE_RATE = 24000
