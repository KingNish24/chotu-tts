<div align="center">

<img src="https://huggingface.co/KingNish/Chotu-TTS-v0.3/resolve/main/assets/hero-banner.png" alt="Chotu-TTS v0.3" width="100%">

**Ultra-small, streaming neural text-to-speech for CPUs and edge devices.**

[![Size](https://img.shields.io/badge/INT8_Model-0.95_MB-10b981?style=flat-square)](https://huggingface.co/KingNish/Chotu-TTS-v0.3/blob/main/chotu_tts_v0_3_int8_all.onnx)
[![Params](https://img.shields.io/badge/Params-792K-3b82f6?style=flat-square)](#architecture)
[![TTFA](https://img.shields.io/badge/TTFA-5_ms-ef4444?style=flat-square)](#duplex-streaming)
[![Speed](https://img.shields.io/badge/CPU_Speed-Up_to_125x_RT-f59e0b?style=flat-square)](#model-files--performance)
[![Quality](https://img.shields.io/badge/Mean_UTMOS-4.35-8b5cf6?style=flat-square)](#voices)
[![License](https://img.shields.io/badge/License-Apache_2.0-64748b?style=flat-square)](LICENSE)
[![PyPI](https://img.shields.io/badge/pip-chotu--tts-3775A9?style=flat-square&logo=pypi)](https://pypi.org/project/chotu-tts/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Model_Card-yellow?style=flat-square)](https://huggingface.co/KingNish/Chotu-TTS-v0.3)
[![Live Demo](https://img.shields.io/badge/%F0%9F%94%8A-Live_Demo-ff6b35?style=flat-square)](https://huggingface.co/spaces/KingNish/Chotu-TTS)

🌐 **[Try it in the browser](https://huggingface.co/spaces/KingNish/Chotu-TTS)**

</div>

Chotu-TTS is a **792K-parameter** English text-to-speech model that ships as a **sub-1 MB INT8 ONNX file** and runs on a single CPU core. It streams audio while text is still arriving, so voice agents can start speaking in about **5 ms** instead of waiting for a full sentence.

- **Tiny:** 0.95 MB INT8 ONNX, 792,489 params, 24 kHz output
- **Fast:** up to 125x realtime on CPU (96x for the sub-1 MB build)
- **Streaming:** duplex token-in / audio-out, ~5 ms time-to-first-audio
- **8 voices:** US and UK English, blendable in a shared 224-dim space
- **Two backends:** ONNX Runtime and PyTorch, with automatic download from Hugging Face Hub

## Install

```bash
pip install "chotu-tts[onnx]"    # ONNX backend (recommended for CPU/edge)
pip install "chotu-tts[torch]"   # PyTorch backend

# or with uv
uv pip install "chotu-tts[onnx]"

# from source
pip install "chotu-tts[onnx] @ git+https://github.com/KingNish24/chotu-tts.git"
```

Requires Python 3.10+. The `[onnx]` extra pulls in `onnxruntime`, `uccharan` (G2P) and `sounddevice` for playback.

## Quickstart

```bash
# Speak straight to your speakers
chotu-tts stream "Hello world" --backend onnx

# Or write a WAV file
chotu-tts synth "Hello world" --backend onnx --out hello.wav

# Pick a voice and a quantized build
chotu-tts synth "Hello world" --onnx-model int8_all --voice af_heart --out heart.wav
```

```python
from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path

tts = OnnxBackend(model_path=get_onnx_model_path("int8_mm"), vocab_path=get_vocab_path())
audio = tts.synthesize("Hello from Chotu-TTS!", voice="af_bella", voice_path=get_voice_path("af_bella"))
# audio: float32 mono, 24 kHz, range [-1, 1]
```

More in the [Python API](#python-api) section.

## Local DSP audio playground

The browser playground accepts WAV input and runs a compact, DSP-only feature
codec. It does not call WORLD or a neural audio model. Install the optional UI
dependencies and launch it with:

```bash
uv sync --extra dsp-ui
uv run streamlit run apps/dsp_playground.py
```

It exposes frame rate, MCEP coefficient count and quantization, analysis
window, and output gain. Only MCEP is encoded; pitch and voicing are omitted,
so the decoder uses generated noise excitation. It reports the actual encoded
`.dspc` size and bitrate, and can download the decoded WAV and settings.

## Model files & performance

| File | Size | RTF (CPU) | Real-time speed | Notes |
| --- | ---: | ---: | ---: | --- |
| `chotu_tts_v0_3_int8_all.onnx` | **0.973 MB** | `0.0104` | **~96x RT** | Flagship sub-1 MB INT8 all-quantized build |
| `chotu_tts_v0_3_int8_mm.onnx` | **1.282 MB** | `0.0080` | **125x RT** | Fastest MatMul INT8 build |
| `chotu_tts_v0_3_fp32.onnx` | **3.223 MB** | `0.0111` | **~90x RT** | Full FP32 reference build |

| Mean UTMOS | MCD | Mel80 L1 | F0 RMSE | F0 Corr | Dynamic Range |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **4.348** (`4.000-4.469`) | **3.28 dB** | **0.444** | **19.24 Hz** | **0.938** | **74.31 dB** |

<sub>UTMOS is averaged over the 8 built-in voices (range in parentheses). RTF is measured on CPU at 24 kHz; realtime speed is `1 / RTF`.</sub>

## Voices

8 built-in voices, each a 896 B vector (`224 x float32`). All share one embedding space, so they can be blended.

| Voice | Accent / Gender | UTMOS |
| --- | --- | ---: |
| `af_heart` | US English Female | **4.469** |
| `am_fenrir` | US English Male | **4.469** |
| `am_michael` | US English Male | 4.438 |
| `af_bella` | US English Female | 4.406 |
| `am_adam` | US English Male | 4.375 |
| `bf_emma` | UK English Female | 4.312 |
| `bm_lewis` | UK English Male | 4.312 |
| `af_nicole` | US English Female | 4.000 |

`bf_*` / `bm_*` switch the G2P to British English; the timbre comes from the voice vector.

## Architecture

<div align="center">
  <img src="https://huggingface.co/KingNish/Chotu-TTS-v0.3/resolve/main/assets/architecture.svg" alt="Chotu-TTS v0.3 architecture" width="90%">
</div>

<details>
<summary><strong>Architecture details (792,489 params · ONNX opset 17 · 24 kHz)</strong></summary>

- **Weight-tied Transformer predictor:** phoneme encoder, duration head, and a 4-loop decoder with 2 pinned NoPE attention sinks, RoPE, and a 60-frame sliding window plus 2-frame lookahead.
- **Per-block FiLM speaker conditioning:** injected into every decoder XSA loop (`K=4`) and every vocoder ConvNeXt block (4 blocks, `film_hidden=16`).
- **ConvNeXt source-filter vocoder:** compact streaming FFT (`n_fft=512`, `n_bins=257`, `ola_tail=212`) with an exact COLA sqrt-Tukey window and a 14 KB radix-16x32 Cooley-Tukey RFFT/IRFFT, with no external DSP dependencies.
- **INT8 quantization + ORT graph optimization:** preserves vocoder phase precision inside a single sub-1 MB ONNX file.

</details>

## Duplex streaming

Chotu-TTS accepts streaming text in and yields continuous 24 kHz audio out at the same time. That removes the sentence-buffering gap between an LLM finishing a sentence and a TTS engine starting it.

<div align="center">
  <img src="https://huggingface.co/KingNish/Chotu-TTS-v0.3/resolve/main/assets/duplex-streaming.svg" alt="Duplex streaming timeline" width="90%">
</div>

```python
def stream_llm_to_audio(llm_tokens, tts, voice_path, voice="af_heart"):
    buf = ""
    for token in llm_tokens:
        buf += token
        if token.endswith((".", "!", "?", "\n")):
            yield from tts.stream(buf.strip(), voice=voice, voice_path=voice_path)
            buf = ""
    if buf.strip():
        yield from tts.stream(buf.strip(), voice=voice, voice_path=voice_path)
```

See [`examples/llm_duplex.py`](examples/llm_duplex.py) for a runnable version.

## Comparison

<div align="center">
  <img src="https://huggingface.co/KingNish/Chotu-TTS-v0.3/resolve/main/assets/pareto-chart.svg" alt="Quality vs. size Pareto frontier" width="85%">
</div>

| Model | Parameters | Deployable size | Streaming | Hardware | License |
| --- | ---: | ---: | --- | --- | --- |
| **Chotu-TTS v0.3** | **792K** | **0.95 MB** (INT8 ONNX) | **Duplex (token-in / audio-out, 5 ms TTFA)** | **Single CPU core (up to 125x RT) / WASM** | **Apache 2.0** |
| KittenTTS-nano (v0.8) | ~15M | ~24 MB (quantized ONNX) | Chunk / sentence | CPU / WASM | Apache 2.0 |
| Piper VITS (medium) | ~15M-30M | ~63 MB (per-voice ONNX) | Sentence-level | CPU | GPL-3.0 / MIT + per-voice |
| Kokoro-82M (ONNX) | 82M | ~92 MB (INT8 ONNX) | Sentence-level | CPU / WASM / GPU | Apache 2.0 |
| F5-TTS (v1 Base) | ~335M | ~1.35 GB (safetensors) | Chunked flow-matching | GPU recommended | CC-BY-NC-4.0 |

## Python API

All backends return **24 kHz mono float32** waveforms in `[-1, 1]`.

<details>
<summary><strong>ONNX: batch synthesis</strong></summary>

```python
import wave
import numpy as np
from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path

tts = OnnxBackend(
    model_path=get_onnx_model_path("int8_mm"),  # fp32 | int8_mm | int8_all
    vocab_path=get_vocab_path(),
)
audio = tts.synthesize("Hello from Chotu-TTS!", voice="af_heart", voice_path=get_voice_path("af_heart"))

pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
with wave.open("hello.wav", "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(tts.sample_rate)
    wf.writeframes(pcm.tobytes())
```

</details>

<details>
<summary><strong>ONNX: streaming playback</strong></summary>

```python
import sounddevice as sd
from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path

tts = OnnxBackend(model_path=get_onnx_model_path("int8_mm"), vocab_path=get_vocab_path())
voice_path = get_voice_path("af_heart")

with sd.OutputStream(samplerate=tts.sample_rate, channels=1, dtype="float32") as out:
    for chunk in tts.stream("Streaming works out of the box.", voice="af_heart", voice_path=voice_path):
        out.write(chunk.reshape(-1, 1))
```

</details>

<details>
<summary><strong>PyTorch backend</strong></summary>

```python
from chotu_tts import TorchBackend, get_pt_model_path

tts = TorchBackend(model_path=str(get_pt_model_path()), device="cpu")
audio = tts.synthesize("Hello from PyTorch!", voice="af_bella")
```

</details>

<details>
<summary><strong>Voice blending</strong></summary>

All 8 voice vectors share the same 224-dim space, so they can be interpolated:

```python
from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path
from chotu_tts.cli.voices import blend_voices

tts = OnnxBackend(model_path=get_onnx_model_path("int8_mm"), vocab_path=get_vocab_path())
blended = blend_voices([get_voice_path("af_heart"), get_voice_path("am_michael")], weights=[0.5, 0.5])
blended.tofile("blend.bin")

audio = tts.synthesize("A blended voice.", voice="af_heart", voice_path="blend.bin")
```

</details>

Token-level duplex needs the raw ONNX graph; see the [model card](https://huggingface.co/KingNish/Chotu-TTS-v0.3) for that snippet.

## CLI reference

| Command | What it does |
| --- | --- |
| `chotu-tts synth "text"` | Synthesize to a file (`--out`) or play the result |
| `chotu-tts stream "text"` | Stream audio chunks to the speakers as they are generated |
| `chotu-tts voices` | List the built-in voices |
| `chotu-tts models` | List the available ONNX builds |

| Flag | Values | Default |
| --- | --- | --- |
| `--voice` | any name from `chotu-tts voices` | `af_bella` |
| `--backend` | `auto` · `onnx` · `pt` | `auto` |
| `--onnx-model` | `fp32` · `int8_mm` · `int8_all` | `int8_mm` |
| `--device` | `auto` · `cpu` · `cuda` · `mps` (PyTorch) | `auto` |
| `--out` | WAV path; omit to play | — |
| `--threads` | CPU thread count | runtime default |
| `--log` | `quiet` · `default` · `verbose` | `default` |

`--log default` prints TTFA, total time, audio duration, RTF and realtime speed after each run.

## Training, data & scripts

The `chotu-tts` wheel ships **inference only**. Data preparation, training and helper scripts live in this repo:

- **[`data/README.md`](data/README.md):** dataset generation, alignment, 80 Hz feature extraction and manifest pipeline.
- **[`training/README.md`](training/README.md):** 3-stage training recipe (duration → decoder → end-to-end with MPD/MRD and optional WSS/UTMOS), held-out eval, streaming ONNX export, and `scripts/` wrappers.
- **[`examples/README.md`](examples/README.md):** runnable inference scripts plus the end-to-end Colab notebook and local CPU walkthrough.

## Project layout

```text
src/chotu_tts/   # pip package
  __init__.py    # public API (OnnxBackend, TorchBackend, get_*_path)
  cli/           # CLI entrypoint, hub downloads, audio, textnorm, voices
  inference/     # backend interface + ONNX and PyTorch runtimes (batch + streaming)
  models/        # shared model definitions (predictor + ConvNeXt source-filter vocoder)
data/            # dataset generation, alignment, feature extraction
training/        # 3-stage training, discriminators, perceptual losses, eval, ONNX export
scripts/         # convenience runners + checkpoint audio sampler
examples/        # runnable inference examples + Colab training notebook
tests/           # unit and integration tests
```

## Development

```bash
git clone https://github.com/KingNish24/chotu-tts.git
cd chotu-tts
uv venv .venv
uv pip install -e ".[dev,onnx]"
uv run pytest -q
```

Tests marked `integration` download assets from Hugging Face Hub and run the ONNX model.

## Limitations

- English only (US and UK accents), with 8 fixed voices. Voice blending mixes those voices; it is not cloning an arbitrary speaker.
- Quality is best on short, well-punctuated sentences; numbers and unusual text go through the G2P, so check them.
- RTF and TTFA were measured on CPU; expect different numbers on your hardware.

## Credits

- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M): synthetic audio and alignment source for the v0.3 dataset.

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

[Apache-2.0](LICENSE).
