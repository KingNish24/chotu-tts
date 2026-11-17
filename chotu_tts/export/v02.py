"""Streaming ONNX exporter for Chotu TTS v0.2 (8-Voice Hybrid DSP Streaming XSA-SWA).

Refactored from `tiny/export_v3_8v_stream_onnx.py`.
Exposes `export_v02(ckpt_path, out_dir, ...)` and `main()`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from chotu_tts.export.common import export_and_optimize, upload_to_hf

V02_INPUT_NAMES = [
    "phoneme_chunk",
    "speaker_id",
    "commit_len",
    "enc_kv",
    "dec_kv",
    "voc_kv",
    "enc_pos",
    "dec_pos",
    "voc_pos",
    "phase_state",
    "ola_tail",
    "noise_pos",
]

V02_OUTPUT_NAMES = [
    "audio_chunk",
    "new_enc_kv",
    "new_dec_kv",
    "new_voc_kv",
    "new_enc_pos",
    "new_dec_pos",
    "new_voc_pos",
    "new_phase_state",
    "new_ola_tail",
    "new_noise_pos",
]


def export_v02(
    ckpt_path: str | Path,
    out_dir: str | Path,
    quantize: bool = True,
    benchmark: bool = True,
    upload: bool = False,
    repo_id: str = "KingNish/Chotu-TTS-v0.2",
) -> dict[str, Any]:
    """Export a Chotu TTS v0.2 checkpoint to optimized FP32 + INT8 streaming ONNX."""
    from chotu_tts.models.v02 import ChotuV02Config, ChotuV02Model

    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("config", {})
    cfg = ChotuV02Config(**{k: v for k, v in cfg_dict.items() if hasattr(ChotuV02Config, k)}) if isinstance(cfg_dict, dict) else ChotuV02Config()
    model = ChotuV02Model(cfg).eval()

    if "pred_state_dict" in ckpt and hasattr(model, "predictor"):
        model.predictor.load_state_dict(ckpt["pred_state_dict"], strict=False)
    if "predictor_state_dict" in ckpt and hasattr(model, "predictor"):
        model.predictor.load_state_dict(ckpt["predictor_state_dict"], strict=False)
    if "vocoder_state_dict" in ckpt and hasattr(model, "vocoder"):
        model.vocoder.load_state_dict(ckpt["vocoder_state_dict"], strict=False)
    if "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"], strict=False)

    wrapper = model.to_streaming_wrapper() if hasattr(model, "to_streaming_wrapper") else model
    states = wrapper.init_states(batch_size=1)
    dummy_chunk = torch.randint(1, 64, (1, 16), dtype=torch.int64)
    dummy_commit = torch.tensor([8], dtype=torch.int64)

    if len(states) == 9 and hasattr(wrapper, "voice_dim"):
        dummy_voice = torch.zeros((1, int(wrapper.voice_dim)), dtype=torch.float32)
        in_names = [
            "phoneme_chunk",
            "voice_vec",
            "commit_len",
            "enc_kv",
            "dec_kv",
            "enc_pos",
            "dec_pos",
            "stem_buf",
            "conv_buf",
            "phase_state",
            "ola_tail",
            "noise_pos",
        ]
        out_names = [
            "audio_chunk",
            "new_enc_kv",
            "new_dec_kv",
            "new_enc_pos",
            "new_dec_pos",
            "new_stem_buf",
            "new_conv_buf",
            "new_phase_state",
            "new_ola_tail",
            "new_noise_pos",
        ]
        dummy_inputs = (dummy_chunk, dummy_voice, dummy_commit, *states)
    else:
        dummy_spk = torch.tensor([0], dtype=torch.int64)
        in_names = V02_INPUT_NAMES[: 3 + len(states)]
        out_names = V02_OUTPUT_NAMES[: 1 + len(states)]
        dummy_inputs = (dummy_chunk, dummy_spk, dummy_commit, *states)

    result = export_and_optimize(
        wrapper=wrapper,
        dummy_inputs=dummy_inputs,
        input_names=in_names,
        output_names=out_names,
        dynamic_axes={"phoneme_chunk": {1: "C"}, "audio_chunk": {1: "N_samples"}},
        out_dir=out_dir,
        prefix="chotu_tts_v0_2",
        quantize=quantize,
        n_bins=513,
        benchmark=benchmark,
    )

    out_path = Path(out_dir)
    (out_path / "config.json").write_text(
        json.dumps({"model": "Chotu-TTS-v0.2", "sample_rate": 24000, "export": result}, indent=2),
        encoding="utf-8",
    )
    if upload:
        upload_to_hf(out_path, repo_id=repo_id)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Chotu TTS v0.2 checkpoint to streaming ONNX.")
    ap.add_argument("--ckpt", type=Path, required=True, help="Path to v0.2 PyTorch checkpoint (.pt).")
    ap.add_argument("--out", type=Path, required=True, help="Output directory.")
    ap.add_argument("--no-quantize", action="store_true")
    ap.add_argument("--no-benchmark", action="store_true")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--repo-id", type=str, default="KingNish/Chotu-TTS-v0.2")
    args = ap.parse_args()
    export_v02(
        args.ckpt,
        args.out,
        quantize=not args.no_quantize,
        benchmark=not args.no_benchmark,
        upload=args.upload,
        repo_id=args.repo_id,
    )


if __name__ == "__main__":
    main()
