# Chotu-TTS v0.3 Data Pipeline

Scripts to build a training dataset using synthetic audio and token alignments generated with [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M). Code only — generated audio, features, and weights stay out of git.

## Install

```bash
uv pip install -e ".[data,torch]"
```

## Input Format

Prepare a text-only CSV with a `text` header (see [`text.example.csv`](text.example.csv), 1,000 sample rows):

```csv
text
"As of August 2015, there were 169 proposed targets for these goals."
"The first commercially viable process for producing liquid oxygen was developed in 1895."
```

## Quick Run (End-to-End)

```bash
uv run python data/run_pipeline.py \
  --input data/text.example.csv \
  --out-dir out/data \
  --voice af_heart \
  --lang-code a \
  --speed 1.0
```

Add `--dry-run` to write metadata only (no Kokoro download or audio) when testing the pipeline, or `--limit 10` for a quick smoke run.

## Step-by-Step Pipeline

### 1. Generate audio + metadata (`generate_kokoro_dataset.py`)

Uses `kokoro_batch.py` under the hood and saves WAVs + `metadata.jsonl` with per-token `start_ts` / `end_ts` timestamps.

```bash
uv run python data/generate_kokoro_dataset.py \
  --input data/text.example.csv \
  --out-dir out/data \
  --voices af_heart,af_bella,am_adam,am_michael \
  --lang-code a \
  --speed 1.0 \
  --sample-rate 24000 \
  --device auto \
  --batch-size 8 \
  --dtype fp32
```

Useful flags: `--voice` (single voice), `--voices` (comma-separated multi-voice), `--offset` / `--append` (chunked runs), `--workers`, `--io-workers`, `--limit`, `--dry-run`.

### 2. Align durations (`align_kokoro_durations.py`)

Converts/validates Kokoro token timestamps into `alignment.jsonl`.

```bash
uv run python data/align_kokoro_durations.py \
  --meta out/data/metadata.jsonl \
  --out out/data/alignment.jsonl
```

### 3. Build manifest (`build_manifest.py`)

Creates the training manifest JSONL.

```bash
uv run python data/build_manifest.py \
  --meta out/data/metadata.jsonl \
  --out out/data/manifest.jsonl
```

### 4. Extract 80 Hz acoustic features (`extract_features.py`)

Computes `mcep`, `bap`, `log_f0`, `voicing`, `energy`, phoneme `ids`, and frame `durs` using `features.py` to match the training contract in [`../training/README.md`](../training/README.md).

```bash
uv run python data/extract_features.py \
  --manifest out/data/manifest.jsonl \
  --out-dir out/data/feats \
  --workers 4 \
  --resume
```

Optional flags: `--vocab path/to/vocab.json` (defaults to v0.3 vocab from Hub), `--workers N` (parallel worker processes), `--resume` (skip already-extracted clips), `--compress` (use `np.savez_compressed`; off by default for faster writes), `--limit`.

## Vietnamese

Kokoro has no Vietnamese, so speech comes from [VieNeu-TTS v3 Turbo](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo) and durations are learned from the clips. Keep the teacher in its own environment (`pip install vieneu==3.7.1 "tokenizers<1" soundfile soxr`).

```bash
python data/prepare_vi_text.py --input lines.txt --out out/vi/text.jsonl          # project env
python data/generate_vieneu_dataset.py --text out/vi/text.jsonl --out-dir out/vi/wavs   # teacher env
scripts/run_vietnamese.sh                                                        # align, features, train
```

`out/vi/vocab.json` is the released vocab plus `VI_EXTRA_VOCAB` from `src/chotu_tts/cli/vi_g2p.py`. For one cloned voice, generate with `--voices vn_NAME` and `--ref-audio clip.wav`, then run `scripts/finetune_voice.sh`. Only clone a voice that is yours or that you have permission to use.

Score a checkpoint on unseen sentences with `scripts/eval_vietnamese.py`; build the browser page with `scripts/build_web.sh EXPORT_DIR`. Run `scripts/build_ort_web.sh MODEL.onnx` first to ship a small ONNX Runtime with only the kernels this model needs (about 0.8 MB gzipped instead of 3.8 MB). `scripts/build_uccharan_web.sh` does the same for the phonemizer (0.34 MB instead of 1.0 MB); compare a new build with the old one using `scripts/compare_web_g2p.mjs`.

## Files

| File | Purpose |
|---|---|
| `run_pipeline.py` | Runs steps 1–4 in one command |
| `generate_kokoro_dataset.py` | Generates WAVs + metadata from CSV via Kokoro |
| `kokoro_batch.py` | Batched Kokoro synthesis helper |
| `align_kokoro_durations.py` | Builds `alignment.jsonl` from Kokoro metadata |
| `build_manifest.py` | Assembles `manifest.jsonl` |
| `extract_features.py` | Extracts `.npz` features and writes `manifest_with_feats.jsonl` |
| `features.py` | 80 Hz acoustic feature extraction helpers |
| `text.example.csv` | Example 1,000-line text-only CSV |

## Notes

- Do not commit generated WAVs, `.npz` features, caches, or checkpoints.
- Pass paths via CLI flags (no hardcoded local paths).
