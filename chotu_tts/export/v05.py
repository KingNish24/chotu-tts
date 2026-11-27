"""Streaming ONNX exporter for Chotu TTS v0.5 (1.12M d_dec=192 Zero-Shot Streaming TTS).

Refactored from `tiny/export_chotu_v05.py`.
Exposes `export_v05(ckpt_path, out_dir, ...)` and `main()`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from chotu_tts.export.common import (
    FS,
    INPUT_NAMES,
    OUTPUT_NAMES,
    export_and_optimize,
    inspect_io_schema,
    upload_to_hf,
)
from chotu_tts.export.v04 import VOICE_DIM_V04, _export_diverse_voices


def export_v05(
    ckpt_path: str | Path,
    out_dir: str | Path,
    data_dir: str | Path | None = None,
    top_k_voices: int = 50,
    quantize: bool = True,
    benchmark: bool = True,
    upload: bool = False,
    repo_id: str = "KingNish/Chotu-TTS-v0.5",
) -> dict[str, Any]:
    """Export Chotu TTS v0.5 checkpoint to FP32, INT8-MM, INT8-ALL ONNX (0 ConvInteger)."""
    from chotu_tts.models.v05 import ChotuV05Config, ChotuV05Model

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    pred_cfg = dict(ckpt.get("predictor_config", {}))
    voc_cfg = dict(ckpt.get("vocoder_config", {}))
    pred_sd = ckpt["pred_state_dict"]
    voc_sd = ckpt["vocoder_state_dict"]

    n_voices = 0
    if data_dir is not None:
        n_voices = _export_diverse_voices(Path(data_dir), out_path / "voices", top_k=top_k_voices)

    if hasattr(ChotuV05Model, "from_state_dicts"):
        model = ChotuV05Model.from_state_dicts(pred_cfg, pred_sd, voc_cfg, voc_sd).eval()
    else:
        cfg = ChotuV05Config(**{k: v for k, v in pred_cfg.items() if hasattr(ChotuV05Config, k)})
        model = ChotuV05Model(cfg).eval()
        model.predictor.load_state_dict(pred_sd, strict=False)
        model.vocoder.load_state_dict(voc_sd, strict=False)

    wrapper = model.to_streaming() if hasattr(model, "to_streaming") else model
    states = wrapper.init_states(batch_size=1)
    dummy_chunk = torch.randint(1, 64, (1, 16), dtype=torch.int64)
    dummy_voice = torch.zeros((1, VOICE_DIM_V04), dtype=torch.float32)
    dummy_voice[0, 0] = 1.0
    dummy_commit = torch.tensor([8], dtype=torch.int64)

    result = export_and_optimize(
        wrapper=wrapper,
        dummy_inputs=(dummy_chunk, dummy_voice, dummy_commit, *states),
        input_names=INPUT_NAMES,
        output_names=OUTPUT_NAMES,
        dynamic_axes={"phoneme_chunk": {1: "C"}, "audio_chunk": {1: "N_samples"}},
        out_dir=out_path,
        prefix="chotu_tts_v0_5",
        quantize=quantize,
        voc_mid_dim=int(voc_cfg.get("mid_dim", 240)),
        n_bins=257,
        benchmark=benchmark,
    )

    io_schema = inspect_io_schema(result["fp32"]["path"])
    config = {
        "model": "Chotu-TTS-v0.5",
        "sample_rate": FS,
        "voice_dim": VOICE_DIM_V04,
        "speaker_encoder": "Wespeaker/wespeaker-voxceleb-resnet34-LM",
        "num_exported_voices": n_voices,
        "predictor_config": pred_cfg,
        "vocoder_config": voc_cfg,
        "onnx_files": {
            "fp32": "chotu_tts_v0_5_fp32.onnx",
            "int8_mm": "chotu_tts_v0_5_int8_mm.onnx",
            "int8_all": "chotu_tts_v0_5_int8_all.onnx",
        },
        "io_schema": io_schema,
        "export": result,
    }
    (out_path / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    if upload:
        upload_to_hf(out_path, repo_id=repo_id)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Chotu TTS v0.5 checkpoint to streaming ONNX.")
    ap.add_argument("--ckpt", type=Path, required=True, help="Path to v0.5 PyTorch checkpoint (.pt).")
    ap.add_argument("--out", type=Path, required=True, help="Output directory.")
    ap.add_argument("--data-dir", type=Path, default=None, help="Optional dataset dir for diverse voice .bin export.")
    ap.add_argument("--top-k-voices", type=int, default=50)
    ap.add_argument("--no-quantize", action="store_true")
    ap.add_argument("--no-benchmark", action="store_true")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--repo-id", type=str, default="KingNish/Chotu-TTS-v0.5")
    args = ap.parse_args()
    export_v05(
        args.ckpt,
        args.out,
        data_dir=args.data_dir,
        top_k_voices=args.top_k_voices,
        quantize=not args.no_quantize,
        benchmark=not args.no_benchmark,
        upload=args.upload,
        repo_id=args.repo_id,
    )


if __name__ == "__main__":
    main()
