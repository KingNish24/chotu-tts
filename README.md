# Chotu-TTS

Ultra-small, fast, streaming text-to-speech built for CPU and edge devices.

[![Hugging Face Model](https://img.shields.io/badge/🤗%20Model-Chotu--TTS--v0.3-yellow)](https://huggingface.co/KingNish/Chotu-TTS-v0.3)
[![Hugging Face Space](https://img.shields.io/badge/🤗%20Space-Live%20Demo-blue)](https://huggingface.co/spaces/KingNish/Chotu-TTS)
[![PyPI](https://img.shields.io/pypi/v/chotu-tts?label=pypi&color=blue)](https://pypi.org/project/chotu-tts/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE)

## Highlights (v0.3)

- **~0.95 MB** (~800K params) — runs locally on CPU or in the browser
- **125x+ realtime** on CPU with **~5 ms TTFA** streaming latency (lookahead phonemes)
- **8 built-in English voices** (US + UK)
- **Weight-tied Transformer predictor** + **ConvNeXt source-filter vocoder**
- **ONNX + PyTorch** inference with auto-download from Hugging Face Hub

Try it right now in the [live browser demo](https://huggingface.co/spaces/KingNish/Chotu-TTS).

**Links:** [Model card](https://huggingface.co/KingNish/Chotu-TTS-v0.3) · [Live demo](https://huggingface.co/spaces/KingNish/Chotu-TTS) · [PyPI](https://pypi.org/project/chotu-tts/) · [License](LICENSE)

## Contents

- [Highlights](#highlights-v03)
- [Performance](#performance)
- [Install](#install)
- [CLI Quickstart](#cli-quickstart)
- [CLI Options](#cli-options)
- [Python API](#python-api)
- [Examples](#examples)
- [Voices (v0.3)](#voices-v03)
- [Data, Training & Scripts](#data-training--scripts)
- [Project Layout](#project-layout)
- [Development](#development)
- [Credits](#credits)
- [Citation](#citation)
- [License](#license)

## Performance

| File | Size | RTF (CPU) | Real-time speed | Notes |
| --- | ---: | ---: | ---: | --- |
| `chotu_tts_v0_3_int8_all.onnx` | **0.973 MB** | `0.0104` | **~96x RT** | Flagship sub-1 MB INT8 all-quantized build |
| `chotu_tts_v0_3_int8_mm.onnx` | **1.282 MB** | `0.0080` | **125x RT** | Fastest MatMul INT8 build |
| `chotu_tts_v0_3_fp32.onnx` | **3.223 MB** | `0.0111` | **~90x RT** | Full FP32 reference build |

| Mean UTMOS | MCD | Mel80 L1 | F0 RMSE | F0 Corr | Dynamic Range |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **4.348** (`4.000-4.469`) | **3.28 dB** | **0.444** | **19.24 Hz** | **0.938** | **74.31 dB** |

## Install

```bash
# ONNX backend (recommended for CPU/edge)
pip install "chotu-tts[onnx]"

# PyTorch backend
pip install "chotu-tts[torch]"

# Or with uv
uv pip install "chotu-tts[onnx]"
```

On Linux, live streaming playback also needs the PortAudio system library, which `pip` does not install:

```bash
sudo apt install libportaudio2  # Debian/Ubuntu
```

Without it, `import sounddevice` fails with `PortAudio library not found`, and `chotu-tts stream` waits for the full audio before playing it through a system player such as `aplay`.

From source (before a PyPI release):

```bash
pip install "chotu-tts[onnx] @ git+https://github.com/KingNish24/chotu-tts.git"
```

## CLI Quickstart

```bash
# List available voices and model variants
chotu-tts voices
chotu-tts models

# Synthesize to a WAV file (default voice: af_bella, default ONNX: int8_mm)
chotu-tts synth "Hello world" --backend onnx --out hello.wav

# Stream audio directly to your speakers (omit --out)
chotu-tts stream "Hello world" --backend onnx

# Choose a quantized model and voice
chotu-tts synth "Hello world" --backend onnx --onnx-model int8_all --voice af_heart --out heart.wav

# PyTorch backend
chotu-tts synth "Hello world" --backend pt --out hello_pt.wav
```

### CLI Options

```text
chotu-tts synth  "text" [--voice af_bella] [--model-version v0.3] [--backend auto|onnx|pt]
                        [--onnx-model fp32|int8_mm|int8_all] [--out out.wav]
                        [--device auto|cpu|cuda|mps] [--threads N] [--log quiet|default|verbose]
chotu-tts stream "text" [same options]
chotu-tts voices
chotu-tts models
```

- If `--out` is omitted, audio plays directly through the system audio backend.
- `--log default` prints end-of-run stats (TTFA, total time, duration, RTF, speed); `--log verbose` logs per chunk.

## Python API

All backends return **24 kHz mono float32** waveforms in `[-1, 1]`. The `voice` name selects the G2P accent (`bf_*` / `bm_*` are British); the timbre comes from the voice vector at `voice_path`.

### ONNX (batch)

```python
import wave
import numpy as np
from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path

tts = OnnxBackend(
    model_path=get_onnx_model_path("int8_mm"),  # fp32 | int8_mm | int8_all
    vocab_path=get_vocab_path(),
)
voice_path = get_voice_path("af_heart")

# Full waveform (float32 mono in [-1, 1], 24 kHz)
audio = tts.synthesize("Hello from Chotu TTS!", voice="af_heart", voice_path=voice_path)

# Save as 16-bit PCM WAV (stdlib only)
pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
with wave.open("hello.wav", "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(tts.sample_rate)
    wf.writeframes(pcm.tobytes())
```

### ONNX (streaming)

Chunks are yielded as they are generated, which is where the low TTFA comes from. `sounddevice` is included in the `[onnx]` extra:

```python
import sounddevice as sd
from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path

tts = OnnxBackend(model_path=get_onnx_model_path("int8_mm"), vocab_path=get_vocab_path())
voice_path = get_voice_path("af_heart")

with sd.OutputStream(samplerate=tts.sample_rate, channels=1, dtype="float32") as out:
    for chunk in tts.stream("Streaming works out of the box.", voice="af_heart", voice_path=voice_path):
        out.write(chunk.reshape(-1, 1))
```

### PyTorch

```python
from chotu_tts import TorchBackend, get_pt_model_path

tts = TorchBackend(model_path=str(get_pt_model_path()), device="cpu")
audio = tts.synthesize("Hello from PyTorch!", voice="af_bella")
```

### Voice blending

All 8 voice vectors share the same 224-dim space, so they can be interpolated:

```python
from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path
from chotu_tts.cli.voices import blend_voices

tts = OnnxBackend(model_path=get_onnx_model_path("int8_mm"), vocab_path=get_vocab_path())
blended = blend_voices(
    [get_voice_path("af_heart"), get_voice_path("am_michael")],
    weights=[0.5, 0.5],
)
blended.tofile("blend.bin")

# `voice` only selects the G2P accent; the timbre comes from blend.bin.
audio = tts.synthesize("A blended voice.", voice="af_heart", voice_path="blend.bin")
```

Token-level duplex (LLM tokens in, audio chunks out) needs the raw ONNX graph; see the [HF model card](https://huggingface.co/KingNish/Chotu-TTS-v0.3) for that snippet and [`examples/llm_duplex.py`](examples/llm_duplex.py) for a sentence-level pattern.

## Examples

| Example | What it shows |
| --- | --- |
| [`examples/quickstart.py`](examples/quickstart.py) | Synthesize one sentence to a WAV file |
| [`examples/streaming.py`](examples/streaming.py) | Stream chunks to the speakers (WAV fallback) |
| [`examples/blend_voices.py`](examples/blend_voices.py) | Blend two voices and synthesize |
| [`examples/llm_duplex.py`](examples/llm_duplex.py) | Sentence-level LLM-to-audio streaming |
| [`examples/train_from_scratch.ipynb`](examples/train_from_scratch.ipynb) | Train v0.3 from scratch (Colab GPU or local CPU) |

## Voices (v0.3)

| Voice | Accent | Style | UTMOS |
| --- | --- | --- | ---: |
| `af_bella` | US | Female (default) | 4.406 |
| `af_heart` | US | Female | 4.469 |
| `af_nicole` | US | Female | 4.000 |
| `am_adam` | US | Male | 4.375 |
| `am_fenrir` | US | Male | 4.469 |
| `am_michael` | US | Male | 4.438 |
| `bf_emma` | UK | Female | 4.312 |
| `bm_lewis` | UK | Male | 4.312 |

## Data, Training & Scripts

The `chotu-tts` wheel ships **inference only**. Data prep, training, and helper scripts live in this repo:

- **[`data/README.md`](data/README.md)** — Kokoro-TTS dataset generation, alignment, 80 Hz feature extraction, and manifest pipeline.
- **[`training/README.md`](training/README.md)** — 3-stage training recipe (duration → decoder → end-to-end with MPD/MRD + optional WSS/UTMOS), held-out eval, streaming ONNX export, and [`scripts/`](training/README.md#helper-scripts) wrappers.
- **[`examples/README.md`](examples/README.md)** — Runnable inference scripts plus the end-to-end Google Colab GPU notebook and local CPU walkthrough.

## Project Layout

```text
src/chotu_tts/  # pip package (`chotu_tts`):
  __init__.py   # public API (OnnxBackend, TorchBackend, get_*_path)
  cli/          # CLI entrypoint (`chotu_tts.cli:main`), hub downloads, audio, textnorm, voices
  inference/    # Backend interface + ONNX and PyTorch runtimes (batch + streaming)
  models/       # Shared v0.3 model definitions (predictor + ConvNeXt source-filter vocoder)
data/           # Dataset generation, alignment, feature extraction (repo only)
training/       # 3-stage training, discriminators, perceptual losses, eval, ONNX export (repo only)
scripts/        # Convenience shell runners + checkpoint audio sampler (repo only)
examples/       # Runnable inference examples + Colab training notebook (repo only)
tests/          # Unit and integration tests
```

## Development

```bash
git clone https://github.com/KingNish24/chotu-tts.git
cd chotu-tts
uv venv .venv
uv pip install -e ".[dev,onnx]"
```

Run tests:

```bash
uv run pytest -q
```

Tests marked `integration` download assets from Hugging Face Hub and run the ONNX model.

## Credits

- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) — synthetic audio and alignment source for the v0.3 dataset.

## Citation

```bibtex
@misc{chotu-tts,
  title        = {Chotu-TTS: Small, Fast, Streaming Text-to-Speech},
  author       = {KingNish},
  year         = {2026},
  howpublished = {\url{https://github.com/KingNish24/chotu-tts}},
  note         = {Model weights: \url{https://huggingface.co/KingNish/Chotu-TTS-v0.3}},
  license      = {Apache-2.0}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE).
