"""ONNX opset-17 export, dynamic INT8 quantization, and CPU benchmark for Chotu v0.6 cloners."""

from __future__ import annotations

import argparse
import inspect
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from chotu_tts.v06.cloner import AlkoveHybridCloner, CustomConvNeXtCloner
from chotu_tts.v06.voicepack import SPK_ID_DIM


def _benchmark_ort_session(
    onnx_path: Path,
    feeds: dict[str, np.ndarray],
    warmup: int = 5,
    runs: int = 20,
) -> dict[str, float]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    for _ in range(warmup):
        sess.run(None, feeds)

    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, feeds)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "median_ms": round(float(statistics.median(times_ms)), 3),
        "mean_ms": round(float(statistics.mean(times_ms)), 3),
        "min_ms": round(float(min(times_ms)), 3),
    }


def export_cloner_onnx(
    model: nn.Module,
    arm: str,
    out_dir: str | Path,
    quantize: bool = True,
) -> dict:
    """Export Arm A or Arm B cloner to optimized FP32 + optional INT8 ONNX (0 ConvInteger)."""
    from chotu_tts.core.onnx_opt import count_conv_integer, optimize_onnx_graph

    arm_key = arm.strip().upper()
    if arm_key not in ("A", "B"):
        raise ValueError(f"arm must be 'A' or 'B', got {arm!r}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model_cpu = model.to("cpu").eval()
    param_count = int(sum(p.numel() for p in model_cpu.parameters()))

    t_bench = 300  # 3.0s at 10ms hop (16kHz / 160)
    mel_f0 = torch.randn(1, 82, t_bench, dtype=torch.float32)
    output_names = ["film_pack", "style_tokens", "prosody_stats", "spk_id"]

    if arm_key == "A":
        alkove_emb = torch.randn(1, SPK_ID_DIM, dtype=torch.float32)
        dummy_inputs: tuple[torch.Tensor, ...] = (alkove_emb, mel_f0)
        input_names = ["alkove_emb", "mel_f0"]
        dynamic_axes = {"mel_f0": {2: "T"}}
        feeds = {
            "alkove_emb": alkove_emb.numpy(),
            "mel_f0": mel_f0.numpy(),
        }
        stem = "cloner_arm_a"
    else:
        dummy_inputs = (mel_f0,)
        input_names = ["mel_f0"]
        dynamic_axes = {"mel_f0": {2: "T"}}
        feeds = {"mel_f0": mel_f0.numpy()}
        stem = "cloner_arm_b"

    raw_fp32 = out_path / f"{stem}_raw.onnx"
    fp32_path = out_path / f"{stem}_fp32.onnx"

    export_kwargs: dict = {
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "opset_version": 17,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(model_cpu, dummy_inputs, str(raw_fp32), **export_kwargs)

    fp32_opt = optimize_onnx_graph(raw_fp32, fp32_path, run_ort_basic=True, opset=17)
    if raw_fp32.exists():
        raw_fp32.unlink()

    fp32_conv_int = count_conv_integer(fp32_path)
    if fp32_conv_int != 0:
        raise RuntimeError(f"Expected 0 ConvInteger in FP32 ONNX, found {fp32_conv_int}")

    fp32_bench = _benchmark_ort_session(fp32_path, feeds)

    int8_path: Path | None = None
    int8_size_bytes: int | None = None
    int8_conv_int = 0
    int8_bench: dict[str, float] | None = None

    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_raw = out_path / f"{stem}_int8_raw.onnx"
        int8_path = out_path / f"{stem}_int8.onnx"
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_raw),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        optimize_onnx_graph(int8_raw, int8_path, run_ort_basic=False, opset=17)
        if int8_raw.exists():
            int8_raw.unlink()

        int8_conv_int = count_conv_integer(int8_path)
        if int8_conv_int != 0:
            raise RuntimeError(f"Expected 0 ConvInteger in INT8 ONNX, found {int8_conv_int}")

        int8_size_bytes = int(int8_path.stat().st_size)
        int8_bench = _benchmark_ort_session(int8_path, feeds)

    return {
        "arm": arm_key,
        "param_count": param_count,
        "opset": 17,
        "fp32_path": str(fp32_path),
        "fp32_size_bytes": int(fp32_opt["size_bytes"]),
        "fp32_conv_integer_count": fp32_conv_int,
        "fp32_bench_3s": fp32_bench,
        "int8_path": str(int8_path) if int8_path is not None else None,
        "int8_size_bytes": int8_size_bytes,
        "int8_conv_integer_count": int8_conv_int,
        "conv_integer_count": fp32_conv_int + int8_conv_int,
        "int8_bench_3s": int8_bench,
    }


def _load_checkpoint_into(model: nn.Module, ckpt_path: Path) -> None:
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if isinstance(payload, dict):
        for key in ("model", "state_dict", "cloner"):
            if key in payload and isinstance(payload[key], dict):
                payload = payload[key]
                break
    model.load_state_dict(payload, strict=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export Chotu v0.6 voice cloner to ONNX (FP32 + INT8).")
    parser.add_argument("--arm", choices=["A", "B"], required=True, help="Cloner arm: A (AlkoveHybrid) or B (ConvNeXt)")
    parser.add_argument("--ckpt", type=str, default=None, help="Optional PyTorch checkpoint path")
    parser.add_argument("--out-dir", type=str, default="exports/v06", help="Output directory for ONNX artifacts")
    parser.add_argument("--no-quantize", action="store_true", help="Skip dynamic INT8 quantization")
    args = parser.parse_args(argv)

    model: nn.Module = AlkoveHybridCloner() if args.arm == "A" else CustomConvNeXtCloner()
    if args.ckpt:
        _load_checkpoint_into(model, Path(args.ckpt))

    report = export_cloner_onnx(
        model=model,
        arm=args.arm,
        out_dir=args.out_dir,
        quantize=not args.no_quantize,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()


__all__ = ["export_cloner_onnx", "main"]
