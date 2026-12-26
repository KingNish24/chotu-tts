# Examples

Runnable inference examples plus a from-scratch training walkthrough for Chotu-TTS v0.3 (Google Colab GPU or local CPU).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KingNish24/chotu-tts/blob/main/examples/train_from_scratch.ipynb)

## Inference scripts

Run from the repo root after `uv pip install -e ".[onnx]"`:

| Script | What it does |
| --- | --- |
| [`quickstart.py`](quickstart.py) | Synthesize one sentence to `hello.wav` |
| [`streaming.py`](streaming.py) | Stream chunks to the speakers (WAV fallback) |
| [`blend_voices.py`](blend_voices.py) | Blend two voices and synthesize |
| [`llm_duplex.py`](llm_duplex.py) | Sentence-level LLM-to-audio streaming |

See [`guides/llm-voice-agent.md`](../guides/llm-voice-agent.md) for wiring `llm_duplex.py` to a live OpenAI-compatible streaming LLM endpoint.

```bash
python examples/quickstart.py
```

## Training from scratch

### `train_from_scratch.ipynb`

End-to-end walkthrough:

1. **Setup** — clone repo and install dependencies
2. **Config** — paths, voices, and step counts
3. **Dataset** — generate Kokoro-TTS audio for **4 voices** (`af_heart`, `af_bella`, `am_adam`, `am_michael`), build manifest, and extract 80 Hz features
4. **Stage 1** — train duration path
5. **Stage 2** — train predictor decoder path
6. **Stage 3** — end-to-end training (predictor + vocoder, medium discriminator, optional WSS/UTMOS)
7. **Listen** — synthesize and play audio from each stage checkpoint

## Requirements

- **Colab:** GPU runtime (`Runtime → Change runtime type → GPU`, defaults to Colab T4 with `fp16` mixed precision via `--amp fp16`; use `bf16` on L4/A100, `none` on CPU)
- **Local:** Python 3.10+ and [`uv`](https://docs.astral.sh/uv/) (`--disc-size medium` is default; on low-RAM CPU boxes use `--disc-size small` and `VOC_CROP=16`)

## Running Locally

Every step in the notebook calls standard repo CLIs. See:

- [`data/README.md`](../data/README.md) for dataset generation and feature extraction flags
- [`training/README.md`](../training/README.md) for stage commands, eval metrics, and `scripts/` runners (`run_short.sh`, `run_overnight.sh`, `sample_checkpoints.py`)
