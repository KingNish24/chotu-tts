# Chotu TTS v0.6 — Dedicated Voice Cloner & `.chotuvp` VoicePack Spec

## 1. Motivation: Replacing `SharedSpeakerFiLM`

In `v0.5`, every streaming chunk invokes `SharedSpeakerFiLM` (`256 -> 64 -> 2,786`) inside the TTS ONNX graph:
- `enc_spk` (`96`), `dec_spk` (`192`), `dec_film` (`4 × 2 × 192 = 1,536`), `voc_film` (`4 × 2 × 120 = 960`), `lf0_bias` (`1`), `dur_bias` (`1`) = **2,786 dims**.
- Bottlenecking a single 256-d WeSpeaker vector through `film_hidden=64` costs **~195K–197.5K params** inside the hot streaming ONNX model while collapsing prosody, timbre, and speaking style into one static 64-d projection.

In `v0.6`, voice encoding moves **out-of-band** into a dedicated `< 3M`-param cloner that runs **once per reference clip** (3–10 s) and produces a portable `.chotuvp` VoicePack:
- Streaming TTS consumes the precomputed `film_pack [B, 2786]` directly (plus `style_tokens [B, 8, 192]` in Phase 2), freeing ~195K params in the streaming ONNX graph for acoustic capacity or smaller footprint.
- Zero per-chunk speaker MLP overhead during real-time synthesis.

---

## 2. `.chotuvp` Binary VoicePack Format

| Section | Shape | FP16 Bytes | FP32 Bytes | Role |
| :--- | :--- | ---: | ---: | :--- |
| Header | Magic `CHVP`, version, flags, dims | ~32–48 B | ~32–48 B | Format ID, precision, schema check |
| `film_pack` | `(2786,)` | 5,572 B | 11,144 B | Drop-in `v0.5` / `v0.6` FiLM conditioning |
| `style_tokens` | `(8, 192)` | 3,072 B | 6,144 B | Phase 2 decoder style cross-attention tokens |
| `prosody_stats` | `(16,)` | 32 B | 64 B | Explicit F0, energy, voicing, and speaking-rate stats |
| `spk_id` | `(192,)` | 384 B | 768 B | L2-normalized speaker identity embedding (`‖spk_id‖₂ = 1`) |
| Integrity | CRC32 | 4 B | 4 B | Tamper & corruption detection |
| **Total** | **4,530 floats** | **~9.1 KB** | **~18.1 KB** | Portable single-file voice preset |

`split_film_pack` and `concat_film_pack` in `chotu_tts.v06.voicepack` map losslessly between the flat `[B, 2786]` tensor and `(enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias)`.

---

## 3. Architecture Ablation: Arm A vs Arm B

Both arms stay strictly `< 3,000,000` parameters, consume `MelF0FeatureExtractor` features (`log-mel + F0 + delta/energy`), and emit `ClonerOutput(film_pack, style_tokens, prosody_stats, spk_id)`.

| Axis | Arm A — `AlkoveHybridCloner` | Arm B — `CustomConvNeXtCloner` |
| :--- | :--- | :--- |
| **Timbre Backbone** | Frozen `alkove-timbre-1` (`0.97 MB` ONNX/embedding) | 100% pure-ONNX depthwise-separable ConvNeXt-1D stack |
| **Style / Prosody** | Mel+F0 Perceiver resampler (8 learned latent queries) | Multi-scale temporal pooling + 8-token Perceiver/style head |
| **Supervision** | FiLM regression + prosody MSE + optional frozen-v0.5 TTS loss | Same + cosine distillation against `alkove-timbre-1` unit vectors |
| **Runtime Deps** | Two-stage (`alkove-timbre-1` + hybrid cloner) | Single self-contained ONNX file (`0 ConvInteger`) |
| **Trade-off** | Stronger zero-shot timbre prior out of the box | Simpler edge/WASM deployment, no external timbre model |

---

## 4. Two-Phase Training Roadmap

### Phase 1 — 2-Hour Frozen-`v0.5` Ablation (2-CPU SSH / Low-Budget)
- Freeze `ChotuV05Model` via `FrozenV05FiLMBridge` (`requires_grad=False` on all `v0.5` weights).
- Pair `(ref_clip, target_clip)` from the **same speaker, different utterance** (`SameSpeakerPairDataset`) to prevent text/channel leakage.
- Supervise `ClonerOutput` with:
  1. **FiLM regression**: `L1(pred_film, teacher_film) + (1 - cos(pred_film, teacher_film))` against `FrozenV05FiLMBridge.extract_teacher_film`.
  2. **Explicit prosody MSE**: `MSE(pred_prosody, target_prosody)` over the 16-d acoustic summary.
  3. **Timbre distillation (Arm B)**: `1 - cos(spk_id, alkove_target)` on L2-normalized 192-d vectors.
  4. **Optional frozen-`v0.5` TTS reconstruction**: differentiable `forward_from_film_pack` backprop through frozen `v0.5` into `film_pack`.
- Evaluate on held-out unseen speakers: FiLM cosine similarity, prosody RMSE, speaker distillation cosine, parameter count, and CPU latency (ms). Pick winning arm.

### Phase 2 — Unfreeze `v0.6` with 8-Token Style Cross-Attention
- Drop `SharedSpeakerFiLM` from the streaming `v0.6` TTS graph; feed `film_pack [B, 2786]` directly.
- Add lightweight 8-token cross-attention in the decoder consuming `style_tokens [B, 8, 192]`.
- Jointly fine-tune the winning cloner and `v0.6` TTS end-to-end on multi-speaker speech, then export both cloner and streaming TTS with `0 ConvInteger` ops.

---

## 5. CLI Commands

### Quick Smoke Test (No Dataset Required, `< 2s`)
```bash
uv run python -m chotu_tts.v06.ablate_cloner --arm both --smoke-test --out-dir runs/v06_smoke
```

### Phase 1: 2-Hour Arm A vs Arm B Ablation
```bash
uv run python -m chotu_tts.v06.ablate_cloner \
  --arm both \
  --data-dir /path/to/libritts_r \
  --v05-ckpt /path/to/chotu_v05.pt \
  --alkove-cache /path/to/alkove_embeddings \
  --out-dir runs/v06_ablation \
  --hours 2.0 \
  --batch-size 8 \
  --lr 1e-3 \
  --seed 42
```

### Export Winning Cloner to ONNX (0 `ConvInteger`)
```bash
uv run python -m chotu_tts.v06.export_cloner \
  --arm B \
  --ckpt runs/v06_ablation/arm_b/cloner_arm_b.pt \
  --out-dir runs/v06_ablation/export_b
```

### Run `v0.6` Test Suite
```bash
uv run pytest tests/test_v06_cloner.py -v
```
