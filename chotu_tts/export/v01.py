"""Streaming ONNX exporter for Chotu TTS v0.1 (Paradee-derived 40 Hz fast streaming).

Refactored from `paradee/export_paradee_v5_3_fast_stream_onnx.py`.
Exposes `export_v01(ckpt_path, out_dir, ...)` and `main()`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from chotu_tts.export.common import export_and_optimize, upload_to_hf


class _V01StreamingExportWrapper(nn.Module):
    """ONNX-traceable wrapper around `ChotuV01Model` for v0.1 streaming export."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids)
        if isinstance(out, dict):
            return out["waveform"]
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


def export_v01(
    ckpt_path: str | Path,
    out_dir: str | Path,
    quantize: bool = True,
    benchmark: bool = False,
    upload: bool = False,
    repo_id: str = "KingNish/Chotu-TTS-v0.1",
) -> dict[str, Any]:
    """Export a Chotu TTS v0.1 checkpoint to optimized FP32 + INT8 ONNX."""
    from chotu_tts.models.v01 import ChotuV01Config, ChotuV01Model

    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("config", {})
    cfg = ChotuV01Config(**{k: v for k, v in cfg_dict.items() if hasattr(ChotuV01Config, k)}) if isinstance(cfg_dict, dict) else ChotuV01Config()
    model = ChotuV01Model(cfg).eval()
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
    if isinstance(sd, dict):
        own = model.state_dict()
        matched = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        own.update(matched)
        model.load_state_dict(own, strict=False)

    wrapper: nn.Module = model.to_streaming_wrapper() if hasattr(model, "to_streaming_wrapper") else _V01StreamingExportWrapper(model)
    dummy_ids = torch.randint(1, 64, (1, 16), dtype=torch.long)

    result = export_and_optimize(
        wrapper=wrapper,
        dummy_inputs=(dummy_ids,),
        input_names=["input_ids"],
        output_names=["waveform"],
        dynamic_axes={"input_ids": {1: "T_tok"}, "waveform": {1: "N_samples"}},
        out_dir=out_dir,
        prefix="chotu_tts_v0_1",
        quantize=quantize,
        benchmark=benchmark,
    )

    out_path = Path(out_dir)
    (out_path / "config.json").write_text(
        json.dumps({"model": "Chotu-TTS-v0.1", "sample_rate": 24000, "export": result}, indent=2),
        encoding="utf-8",
    )
    if upload:
        upload_to_hf(out_path, repo_id=repo_id)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Chotu TTS v0.1 checkpoint to ONNX.")
    ap.add_argument("--ckpt", type=Path, required=True, help="Path to v0.1 PyTorch checkpoint (.pt).")
    ap.add_argument("--out", type=Path, required=True, help="Output directory.")
    ap.add_argument("--no-quantize", action="store_true")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--repo-id", type=str, default="KingNish/Chotu-TTS-v0.1")
    args = ap.parse_args()
    export_v01(args.ckpt, args.out, quantize=not args.no_quantize, upload=args.upload, repo_id=args.repo_id)


if __name__ == "__main__":
    main()
