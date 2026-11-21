"""Streaming ONNX exporter for Chotu TTS v0.3 (8-Voice 792K 0-ConvInteger Streaming Model).

Refactored from `tiny/export_chotu_v03.py`.
Exposes `export_v03(ckpt_path, out_dir, ...)` and `main()`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from chotu_tts.export.common import (
    FS,
    INPUT_NAMES,
    OUTPUT_NAMES,
    export_and_optimize,
    inspect_io_schema,
    upload_to_hf,
)
from chotu_tts.train.v03 import DEFAULT_VOICES


def export_v03(
    ckpt_path: str | Path,
    out_dir: str | Path,
    quantize: bool = True,
    benchmark: bool = True,
    upload: bool = False,
    repo_id: str = "KingNish/Chotu-TTS-v0.3",
) -> dict[str, Any]:
    """Export Chotu TTS v0.3 checkpoint to FP32, INT8-MM, INT8-ALL ONNX + 8 voice .bin files."""
    from chotu_tts.models.v03 import ChotuV03Config, ChotuV03Model

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    voices_dir = out_path / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    pred_cfg = dict(ckpt.get("predictor_config", {}))
    voc_cfg = dict(ckpt.get("vocoder_config", {}))
    pred_sd = ckpt["pred_state_dict"]
    voc_sd = ckpt["vocoder_state_dict"]
    voices = list(ckpt.get("voices", DEFAULT_VOICES))

    # Export 8x 896 B float32[224] voice .bin files if voice_table is present
    if "voice_table" in pred_sd:
        vt = pred_sd["voice_table"].detach().cpu().numpy().astype(np.float32)
        v_dim = int(vt.shape[1])
        v_index = {"voices": [], "voice_dim": v_dim, "dtype": "float32", "bytes_per_voice": v_dim * 4}
        for i, vname in enumerate(voices[: vt.shape[0]]):
            bp = voices_dir / f"{vname}.bin"
            vt[i].astype("<f4").tofile(bp)
            v_index["voices"].append({"id": i, "name": vname, "file": f"{vname}.bin", "bytes": bp.stat().st_size})
        (voices_dir / "index.json").write_text(json.dumps(v_index, indent=2), encoding="utf-8")

    # Build streaming wrapper
    if hasattr(ChotuV03Model, "from_state_dicts"):
        model = ChotuV03Model.from_state_dicts(pred_cfg, pred_sd, voc_cfg, voc_sd).eval()
    else:
        cfg = ChotuV03Config(**{k: v for k, v in pred_cfg.items() if hasattr(ChotuV03Config, k)})
        model = ChotuV03Model(cfg).eval()
        model.predictor.load_state_dict(pred_sd, strict=False)
        model.vocoder.load_state_dict(voc_sd, strict=False)

    wrapper = model.to_streaming() if hasattr(model, "to_streaming") else model
    states = wrapper.init_states(batch_size=1)
    dummy_chunk = torch.randint(1, 64, (1, 16), dtype=torch.int64)
    dummy_voice = torch.zeros((1, 224), dtype=torch.float32)
    dummy_commit = torch.tensor([8], dtype=torch.int64)

    result = export_and_optimize(
        wrapper=wrapper,
        dummy_inputs=(dummy_chunk, dummy_voice, dummy_commit, *states),
        input_names=INPUT_NAMES,
        output_names=OUTPUT_NAMES,
        dynamic_axes={"phoneme_chunk": {1: "C"}, "audio_chunk": {1: "N_samples"}},
        out_dir=out_path,
        prefix="chotu_tts_v0_3",
        quantize=quantize,
        voc_mid_dim=int(voc_cfg.get("mid_dim", 240)),
        n_bins=257,
        benchmark=benchmark,
    )

    io_schema = inspect_io_schema(result["fp32"]["path"])
    config = {
        "model": "Chotu-TTS-v0.3",
        "sample_rate": FS,
        "voice_dim": 224,
        "predictor_config": pred_cfg,
        "vocoder_config": voc_cfg,
        "onnx_files": {
            "fp32": "chotu_tts_v0_3_fp32.onnx",
            "int8_mm": "chotu_tts_v0_3_int8_mm.onnx",
            "int8_all": "chotu_tts_v0_3_int8_all.onnx",
        },
        "io_schema": io_schema,
        "export": result,
    }
    (out_path / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    if upload:
        upload_to_hf(out_path, repo_id=repo_id)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Chotu TTS v0.3 checkpoint to streaming ONNX.")
    ap.add_argument("--ckpt", type=Path, required=True, help="Path to v0.3 PyTorch checkpoint (.pt).")
    ap.add_argument("--out", type=Path, required=True, help="Output directory.")
    ap.add_argument("--no-quantize", action="store_true")
    ap.add_argument("--no-benchmark", action="store_true")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--repo-id", type=str, default="KingNish/Chotu-TTS-v0.3")
    args = ap.parse_args()
    export_v03(
        args.ckpt,
        args.out,
        quantize=not args.no_quantize,
        benchmark=not args.no_benchmark,
        upload=args.upload,
        repo_id=args.repo_id,
    )


if __name__ == "__main__":
    main()
