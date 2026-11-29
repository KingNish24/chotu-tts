# Chotu-TTS

Sub-2 MB streaming neural text-to-speech with zero-shot voice cloning. Runs on CPU and in-browser via ONNX Runtime / WebAssembly with no PyTorch dependency at inference time.

- **Live Demo:** [huggingface.co/spaces/KingNish/Chotu-TTS](https://huggingface.co/spaces/KingNish/Chotu-TTS)
- **Latest Model (`v0.5`):** [KingNish/Chotu-TTS-v0.5](https://huggingface.co/KingNish/Chotu-TTS-v0.5)
- **License:** Apache-2.0

## Evolution & Benchmarks (`v0.1` → `v0.5`)

All models output 24 kHz audio using an 80 Hz DSP-neural vocoder (`n_fft=512`, `hop=300`) and ship as single self-contained ONNX graphs.

| Version | Params | INT8 ONNX | CPU Speed | UTMOS | Speaker Control | Architecture / Key Milestone | Weights |
|---|---:|---:|---:|---:|---|---|---|
| **v0.1** | ~1.0M | ~1.0 MB | Real-time | — | Multi-voice | Paradee-derived streaming baseline (`XSA` + 80 Hz DSP vocoder) | [HF](https://huggingface.co/KingNish/Chotu-TTS-v0.1) |
| **v0.2** | ~774K | **0.91 MB** | **178× RT** | **4.255** | 8 voices | Single-graph streaming ONNX, zero-click OLA, 6 ms first chunk | [HF](https://huggingface.co/KingNish/Chotu-TTS-v0.2) |
| **v0.3** | **792K** | **0.98 MB** | 126–178× RT | **4.348** | 8 voices | Beats 82M Kokoro teacher on UTMOS (`4.348`) via GAN + UTMOS fine-tuning | [HF](https://huggingface.co/KingNish/Chotu-TTS-v0.3) |
| **v0.4** | ~792K | **0.98 MB** | ~120× RT | ~4.2+ | **Zero-shot (256-d)** | 520-speaker training with WeSpeaker ResNet-34 (`256-d` L2-norm) + MAS aligner | [HF](https://huggingface.co/KingNish/Chotu-TTS-v0.4) |
| **v0.5** | **1.12M** | **1.30 MB** | ~100× RT | High | **Zero-shot (256-d)** | Scaled `d_dec=192` decoder, 3-stage replan training, Opt #1 + Opt #4 ONNX | [HF](https://huggingface.co/KingNish/Chotu-TTS-v0.5) |

## Quickstart (`uv`)

```bash
# Install lightweight inference package (numpy + onnxruntime + huggingface-hub)
uv pip install -e .

# Optional extras
uv pip install -e ".[g2p]"            # Misaki English G2P (falls back to built-in rules if omitted)
uv pip install -e ".[train,export]"   # PyTorch training + ONNX export & quantization
uv pip install -e ".[dev]"            # pytest + ruff
```

## CLI

```bash
# List all model versions (v0.1–v0.5) and specs
chotu-tts models

# Synthesize speech (auto-downloads ONNX weights from Hugging Face)
chotu-tts speak "Hello from Chotu TTS." -v v0.5 -o out.wav --quant int8_all --speed 1.0

# Extract a 256-d WeSpeaker voice embedding (.bin) from a reference clip (v0.4 / v0.5)
chotu-tts clone ref.wav -o my_voice.bin
chotu-tts speak "Cloned voice speaking." -v v0.5 --voice my_voice.bin -o cloned.wav

# Benchmark streaming latency and real-time factor
chotu-tts bench -v v0.5 --runs 5

# Export a PyTorch checkpoint to FP32 + INT8 ONNX
chotu-tts export -v v0.5 --ckpt model.pt --out ./onnx_out
```

## Python SDK

```python
from chotu_tts import ChotuTTS

tts = ChotuTTS(version="v0.5", quant="int8_all")
audio, sr = tts.speak("Chotu TTS runs in 1.30 megabytes.", speed=1.0)
tts.save_wav("out.wav", audio, sr=sr)

# Streaming chunk-by-chunk synthesis
for chunk in tts.stream("Low latency streaming audio.", speed=1.0):
    ...  # chunk is float32 numpy array at 24 kHz
```

Zero-shot voice cloning (`v0.4` / `v0.5`):

```python
from chotu_tts import ChotuTTS
from chotu_tts.infer.clone import clone_voice

emb = clone_voice("ref.wav", output_bin="my_voice.bin")  # shape (256,), L2-normalized
tts = ChotuTTS(version="v0.5")
audio, sr = tts.speak("Zero-shot speaker transfer.", voice_path="my_voice.bin")
```

## Architecture & ONNX Engineering

Chotu-TTS pairs a compact Exclusive Self-Attention (`XSA` / GQA + RoPE + SwiGLU) acoustic predictor with an 80 Hz harmonic-plus-noise DSP-neural vocoder (`n_fft=512`, `hop=300`, 24 kHz).

Four graph-level choices keep the exported ONNX under 1.30 MB and fast on both x86/ARM CPUs and browser WASM:

1. **Transpose-free radix-16×32 FFT/iFFT:** Standard ONNX `DFT` ops are unsupported or slow on WASM/mobile backends. The vocoder factors the 512-point FFT into two pure `MatMul` stages (`16 × 32`) with precomputed twiddle matrices — zero `DFT`, `If`, or `Loop` ops.
2. **Opt #1 — FP32-FFT MatMul Exclusion:** Dynamic INT8 quantization degrades phase reconstruction if applied to the radix-16×32 FFT/iFFT `MatMul` nodes. Excluding FFT `MatMul` nodes keeps phase bit-accurate while quantizing all neural linear weights.
3. **Zero `ConvInteger` Policy:** `ConvInteger` has slow fallback kernels on WASM SIMD and several ARM CPUs. Export targets `MatMul`-only INT8 quantization (`op_types_to_quantize=["MatMul"]`), verified by `count_conv_integer(model) == 0`.
4. **Opt #4 — Lossless Graph Surgery:** Post-export optimization deduplicates identical initializers at the raw byte level, strips redundant `value_info` entries, normalizes opset imports to `ai.onnx:17`, and minifies internal tensor/node names with base-62 IDs.

## Training & Export

Training pipelines live in `chotu_tts/train/` (`v0.3` 8-voice distillation + GAN/UTMOS, `v0.4` 520-speaker MAS + WeSpeaker, `v0.5` 3-stage replan with `d_dec=192`).

```bash
# Export any version checkpoint (v0.1–v0.5) to FP32 + INT8 ONNX with Opt #1 and Opt #4
chotu-tts export -v v0.5 --ckpt path/to/v05_best.pt --out ./export_v05
```

Or from Python:

```python
from chotu_tts.export import export_version

export_version(version="v0.5", ckpt_path="v05_best.pt", out_dir="./export_v05")
```

## Browser WASM Demo (`web/`)

The `web/` directory contains a standalone Vite app running Chotu-TTS directly in the browser via `onnxruntime-web` (WASM SIMD, no server required).

```bash
cd web
bun install
bun run dev
```

To build for production:

```bash
bun run build
```

## Model Repositories

- [KingNish/Chotu-TTS-v0.1](https://huggingface.co/KingNish/Chotu-TTS-v0.1)
- [KingNish/Chotu-TTS-v0.2](https://huggingface.co/KingNish/Chotu-TTS-v0.2)
- [KingNish/Chotu-TTS-v0.3](https://huggingface.co/KingNish/Chotu-TTS-v0.3)
- [KingNish/Chotu-TTS-v0.4](https://huggingface.co/KingNish/Chotu-TTS-v0.4)
- [KingNish/Chotu-TTS-v0.5](https://huggingface.co/KingNish/Chotu-TTS-v0.5)
- [KingNish/Chotu-TTS (Live Space)](https://huggingface.co/spaces/KingNish/Chotu-TTS)
