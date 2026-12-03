"""ONNX opset-17 Exporter & Dynamic INT8 Quantizer for Chotu TTS v0.8 Multilingual.

Exports from a v0.8 checkpoint (`--ckpt <path.pt>` -> `--out-dir <dir>`):
  - `cloner_v08_fp32.onnx` (EndToEndReDimCAMClonerV07 FP32, opset 17, 0 ConvInteger)
  - `cloner_v08_int8.onnx` (Dynamic INT8 MatMul/Gemm only, FP32 frontend, 0 ConvInteger)
  - `chotu_v08_fp32.onnx`  (ChotuV08Model.to_streaming() FP32, 15 inputs incl. `lang_id [1]`, opset 17)
  - `chotu_v08_int8.onnx`  (Dynamic INT8 MatMul/Gemm only, FP32 FFT/DSP, 0 ConvInteger)
  - `vocab_ipa256.json`    (256-slot Universal IPA vocabulary)
  - `lang_map.json`        (`LANG_TO_ID`, `ID_TO_LANG`, `ESPEAK_LANG_MAP`, `TIER2_LANGS`)
  - `export_report.json`   (exact byte sizes, ConvInteger counts, CPU latency, TTFA & RTF)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

from chotu_tts.core.dsp import FS
from chotu_tts.core.onnx_opt import (
    count_conv_integer,
    find_fft_and_dsp_matmul_nodes,
    optimize_onnx_graph,
)
from chotu_tts.models.v08 import (
    V08_STREAMING_INPUT_NAMES,
    V08_STREAMING_OUTPUT_NAMES,
    ChotuV08Config,
    ChotuV08Model,
)
from chotu_tts.v06.export_v06 import (
    CLONER_BENCH_SAMPLES,
    CLONER_INPUT_NAMES,
    CLONER_OUTPUT_NAMES,
    _find_frontend_dsp_matmul_nodes,
    _make_ort_session,
)
from chotu_tts.v06.voicepack import FILM_PACK_DIM, PROSODY_DIM, STYLE_TOKENS_SHAPE
from chotu_tts.v07.export_v07 import (
    _benchmark_cloner,
    _build_cloner_from_ckpt,
    _onnx_export_kwargs,
)
from chotu_tts.v08.vocab_ipa import (
    ESPEAK_LANG_MAP,
    ID_TO_LANG,
    LANG_TO_ID,
    NUM_LANGS_V08,
    PAD_ID_V08,
    TIER2_LANGS,
    VOCAB_SIZE_V08,
    load_universal_ipa_vocab,
)


def _build_v08_model_from_ckpt(ck: dict[str, Any]) -> ChotuV08Model:
    pred_cfg = ck.get("pred_config", {}) or {}
    voc_cfg = ck.get("vocoder_config", {}) or {}
    cfg_fields = {k: v for k, v in pred_cfg.items() if hasattr(ChotuV08Config, k)}
    if "voc_mid_dim" not in cfg_fields and "mid_dim" in voc_cfg:
        cfg_fields["voc_mid_dim"] = int(voc_cfg["mid_dim"])
    if "noise_bank_len" not in cfg_fields and "noise_bank_len" in voc_cfg:
        cfg_fields["noise_bank_len"] = int(voc_cfg["noise_bank_len"])
    if "n_mcep" not in cfg_fields and "n_mcep" in voc_cfg:
        cfg_fields["n_mcep"] = int(voc_cfg["n_mcep"])
    cfg_fields["use_aligner"] = False

    model = ChotuV08Model(ChotuV08Config(**cfg_fields)).eval()
    if "pred_state_dict" in ck and isinstance(ck["pred_state_dict"], dict):
        model.predictor.load_state_dict(ck["pred_state_dict"], strict=True)
    if "vocoder_state_dict" in ck and isinstance(ck["vocoder_state_dict"], dict):
        model.vocoder.load_state_dict(ck["vocoder_state_dict"], strict=True)
    elif "model_state_dict" in ck and isinstance(ck["model_state_dict"], dict):
        model.load_state_dict(ck["model_state_dict"], strict=False)
    return model


def stream_run_ort_v08(
    sess: ort.InferenceSession,
    phoneme_ids: np.ndarray,
    film_pack: np.ndarray,
    style_tokens: np.ndarray,
    prosody_stats: np.ndarray | None = None,
    lang_id: int = 1,
    chunk_size: int = 8,
    halo: int = 8,
) -> tuple[np.ndarray, float, float]:
    """Run stateful streaming inference on an exported Chotu v0.8 TTS ONNX model (15 inputs incl. `lang_id`)."""
    dtype_map = {"tensor(float)": np.float32, "tensor(int64)": np.int64}
    in_infos = sess.get_inputs()
    out_names = [o.name for o in sess.get_outputs()]
    non_state = {"phoneme_chunk", "film_pack", "style_tokens", "prosody_stats", "commit_len", "lang_id"}

    states: dict[str, np.ndarray] = {}
    state_keys: list[str] = []
    for info in in_infos:
        if info.name in non_state:
            continue
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in info.shape]
        states[info.name] = np.zeros(shape, dtype=dtype_map.get(info.type, np.float32))
        state_keys.append(info.name)

    ids = np.asarray(phoneme_ids, dtype=np.int64).ravel()
    fp = np.asarray(film_pack, dtype=np.float32).reshape(1, FILM_PACK_DIM)
    st = np.asarray(style_tokens, dtype=np.float32).reshape(1, *STYLE_TOKENS_SHAPE)
    ps = (
        np.zeros((1, PROSODY_DIM), dtype=np.float32)
        if prosody_stats is None
        else np.asarray(prosody_stats, dtype=np.float32).reshape(1, PROSODY_DIM)
    )
    lid = np.array([int(lang_id)], dtype=np.int64)

    input_set = {info.name for info in in_infos}
    chunks_out: list[np.ndarray] = []
    t0 = time.perf_counter()
    ttfa = 0.0
    pos = 0
    n_tot = len(ids)

    while pos < n_tot:
        commit = min(chunk_size, n_tot - pos)
        end = min(n_tot, pos + commit + halo)
        ph_chunk = ids[pos:end][None, :]

        feed: dict[str, np.ndarray] = {
            "phoneme_chunk": ph_chunk,
            "film_pack": fp,
            "style_tokens": st,
            "commit_len": np.array([commit], dtype=np.int64),
        }
        if "prosody_stats" in input_set:
            feed["prosody_stats"] = ps
        if "lang_id" in input_set:
            feed["lang_id"] = lid
        for k in state_keys:
            feed[k] = states[k]

        outs = sess.run(out_names, feed)
        if not chunks_out:
            ttfa = time.perf_counter() - t0
        chunks_out.append(outs[0].ravel())
        for k, new_val in zip(state_keys, outs[1:]):
            states[k] = new_val
        pos += commit

    dt = time.perf_counter() - t0
    wav = np.concatenate(chunks_out, axis=0) if chunks_out else np.zeros((0,), dtype=np.float32)
    return wav.astype(np.float32), dt, ttfa


def _benchmark_tts_v08(
    onnx_path: Path,
    phoneme_ids: np.ndarray,
    film_pack: np.ndarray,
    style_tokens: np.ndarray,
    prosody_stats: np.ndarray,
    lang_id: int = 1,
    warmup: int = 1,
    runs: int = 3,
    threads: int = 2,
) -> dict[str, float]:
    sess = _make_ort_session(onnx_path, threads=threads)

    wav = np.zeros((0,), dtype=np.float32)
    for _ in range(warmup):
        wav, _, _ = stream_run_ort_v08(sess, phoneme_ids, film_pack, style_tokens, prosody_stats, lang_id=lang_id)

    dt_list: list[float] = []
    ttfa_list: list[float] = []
    rtf_list: list[float] = []
    audio_sec = 0.0
    for _ in range(runs):
        wav, dt, ttfa = stream_run_ort_v08(
            sess, phoneme_ids, film_pack, style_tokens, prosody_stats, lang_id=lang_id
        )
        if not bool(np.all(np.isfinite(wav))):
            raise RuntimeError(f"Non-finite audio produced by {onnx_path.name}")
        audio_sec = max(len(wav) / float(FS), 1e-6)
        dt_list.append(dt * 1000.0)
        ttfa_list.append(ttfa * 1000.0)
        rtf_list.append(dt / audio_sec)

    return {
        "lang_id": int(lang_id),
        "audio_sec": round(float(audio_sec), 3),
        "median_ms": round(float(statistics.median(dt_list)), 2),
        "ttfa_median_ms": round(float(statistics.median(ttfa_list)), 2),
        "rtf_median": round(float(statistics.median(rtf_list)), 4),
    }


def export_cloner_v08(
    cloner: nn.Module,
    out_dir: Path,
    bench_audio_3s: np.ndarray,
    threads: int = 2,
    run_bench: bool = True,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Export v0.8 Cloner to FP32 + dynamic INT8 ONNX (opset-17, strictly 0 ConvInteger)."""
    cloner_cpu = cloner.to("cpu").eval()
    fp32_path = out_dir / "cloner_v08_fp32.onnx"
    int8_path = out_dir / "cloner_v08_int8.onnx"
    dummy_audio = torch.from_numpy(bench_audio_3s[None, :].astype(np.float32).copy())

    kw = _onnx_export_kwargs(
        input_names=list(CLONER_INPUT_NAMES),
        output_names=list(CLONER_OUTPUT_NAMES),
        dynamic_axes={"audio": {1: "samples"}},
    )

    with tempfile.TemporaryDirectory(prefix="chotu_v08_cloner_") as tmp_dir:
        tmp = Path(tmp_dir)
        raw_fp32 = tmp / "cloner_raw.onnx"
        raw_int8 = tmp / "cloner_int8_raw.onnx"

        with torch.no_grad():
            torch.onnx.export(cloner_cpu, (dummy_audio,), str(raw_fp32), **kw)

        optimize_onnx_graph(
            raw_fp32,
            fp32_path,
            run_ort_basic=True,
            pack_fp16_tables=False,
            minify_names=False,
            opset=17,
        )

        exclude_frontend = _find_frontend_dsp_matmul_nodes(fp32_path)
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(raw_int8),
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=exclude_frontend,
            weight_type=QuantType.QInt8,
            extra_options={"MatMulConstBOnly": True},
        )
        optimize_onnx_graph(
            raw_int8,
            int8_path,
            run_ort_basic=False,
            pack_fp16_tables=True,
            minify_names=True,
            opset=17,
        )
        optimize_onnx_graph(
            fp32_path,
            fp32_path,
            run_ort_basic=False,
            pack_fp16_tables=False,
            minify_names=True,
            opset=17,
        )

    for tag, p in (("fp32", fp32_path), ("int8", int8_path)):
        onnx.checker.check_model(onnx.load(str(p)))
        n_ci = count_conv_integer(p)
        if n_ci != 0:
            raise AssertionError(f"Expected 0 ConvInteger in cloner_v08 {tag}, found {n_ci}")

    if run_bench:
        fp32_bench, fp32_outs = _benchmark_cloner(fp32_path, bench_audio_3s, threads=threads)
        int8_bench, int8_outs = _benchmark_cloner(int8_path, bench_audio_3s, threads=threads)
    else:
        sess = _make_ort_session(fp32_path, threads=threads)
        fp32_outs = sess.run(CLONER_OUTPUT_NAMES, {sess.get_inputs()[0].name: bench_audio_3s[None, :]})
        sess_i8 = _make_ort_session(int8_path, threads=threads)
        int8_outs = sess_i8.run(CLONER_OUTPUT_NAMES, {sess_i8.get_inputs()[0].name: bench_audio_3s[None, :]})
        fp32_bench = {}
        int8_bench = {}

    film_diff = float(np.max(np.abs(fp32_outs[0] - int8_outs[0])))
    spk_cos = float(
        np.dot(fp32_outs[3].ravel(), int8_outs[3].ravel())
        / (float(np.linalg.norm(fp32_outs[3])) * float(np.linalg.norm(int8_outs[3])) + 1e-12)
    )

    report = {
        "param_count": int(sum(p.numel() for p in cloner_cpu.parameters())),
        "fp32": {
            "file": fp32_path.name,
            "size_bytes": int(fp32_path.stat().st_size),
            "size_mb": round(fp32_path.stat().st_size / (1024.0 * 1024.0), 3),
            "conv_integer": 0,
            "bench_3s": fp32_bench,
        },
        "int8": {
            "file": int8_path.name,
            "size_bytes": int(int8_path.stat().st_size),
            "size_mb": round(int8_path.stat().st_size / (1024.0 * 1024.0), 3),
            "conv_integer": 0,
            "bench_3s": int8_bench,
            "film_max_diff_vs_fp32": round(film_diff, 5),
            "spk_cos_vs_fp32": round(spk_cos, 5),
        },
    }
    return report, fp32_outs


def export_tts_v08(
    model: ChotuV08Model,
    out_dir: Path,
    sample_film: np.ndarray,
    sample_style: np.ndarray,
    sample_prosody: np.ndarray,
    threads: int = 2,
    run_bench: bool = True,
) -> dict[str, Any]:
    """Export `ChotuV08Model.to_streaming()` (15 inputs incl. `lang_id [1]`) to FP32 + INT8 ONNX."""
    wrapper = model.to("cpu").eval().to_streaming().eval()
    fp32_path = out_dir / "chotu_v08_fp32.onnx"
    int8_path = out_dir / "chotu_v08_int8.onnx"

    states = wrapper.init_states(batch_size=1)
    dummy_ids_16 = np.array([12, 24, 35, 18, 42, 15, 29, 8, 19, 33, 21, 14, 27, 39, 11, 22], dtype=np.int64)
    dummy_lang_id = torch.tensor([1], dtype=torch.int64)
    dummy_inputs = (
        torch.from_numpy(dummy_ids_16[None, :]),
        torch.from_numpy(np.asarray(sample_film, dtype=np.float32).reshape(1, FILM_PACK_DIM).copy()),
        torch.from_numpy(np.asarray(sample_style, dtype=np.float32).reshape(1, *STYLE_TOKENS_SHAPE).copy()),
        torch.from_numpy(np.asarray(sample_prosody, dtype=np.float32).reshape(1, PROSODY_DIM).copy()),
        torch.tensor([8], dtype=torch.int64),
        *states,
        dummy_lang_id,
    )

    if len(V08_STREAMING_INPUT_NAMES) != 15:
        raise AssertionError(f"Expected 15 v0.8 streaming inputs, got {len(V08_STREAMING_INPUT_NAMES)}")

    kw = _onnx_export_kwargs(
        input_names=list(V08_STREAMING_INPUT_NAMES),
        output_names=list(V08_STREAMING_OUTPUT_NAMES),
        dynamic_axes={
            "phoneme_chunk": {1: "C"},
            "audio_chunk": {1: "N_samples"},
        },
    )

    with tempfile.TemporaryDirectory(prefix="chotu_v08_tts_") as tmp_dir:
        tmp = Path(tmp_dir)
        raw_fp32 = tmp / "tts_raw.onnx"
        raw_int8 = tmp / "tts_int8_raw.onnx"

        with torch.no_grad():
            torch.onnx.export(wrapper, dummy_inputs, str(raw_fp32), **kw)

        fp32_info = optimize_onnx_graph(
            raw_fp32,
            fp32_path,
            run_ort_basic=True,
            pack_fp16_tables=False,
            minify_names=False,
            opset=17,
        )
        m_fp32 = onnx.load(str(fp32_path))
        op_types = {n.op_type for n in m_fp32.graph.node}
        for forb in ("DFT", "If", "Loop"):
            if forb in op_types:
                raise RuntimeError(f"Forbidden op {forb} found in {fp32_path.name}")
        if fp32_info["opsets"] != [("ai.onnx", 17)]:
            raise RuntimeError(f"Unexpected opsets in {fp32_path.name}: {fp32_info['opsets']}")

        in_names = [inp.name for inp in m_fp32.graph.input]
        if "lang_id" not in in_names or len(in_names) != 15:
            raise RuntimeError(f"Expected 15 inputs including 'lang_id', got {len(in_names)}: {in_names}")

        exclude_fft = find_fft_and_dsp_matmul_nodes(fp32_path, n_bins=257)
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(raw_int8),
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=exclude_fft,
            weight_type=QuantType.QInt8,
            extra_options={"MatMulConstBOnly": True},
        )
        optimize_onnx_graph(
            raw_int8,
            int8_path,
            run_ort_basic=False,
            pack_fp16_tables=True,
            minify_names=True,
            opset=17,
        )
        optimize_onnx_graph(
            fp32_path,
            fp32_path,
            run_ort_basic=False,
            pack_fp16_tables=False,
            minify_names=True,
            opset=17,
        )

    for tag, p in (("fp32", fp32_path), ("int8", int8_path)):
        onnx.checker.check_model(onnx.load(str(p)))
        n_ci = count_conv_integer(p)
        if n_ci != 0:
            raise AssertionError(f"Expected 0 ConvInteger in chotu_v08 {tag}, found {n_ci}")

    bench_ids = np.tile(dummy_ids_16, 3)  # 48 phonemes
    if run_bench:
        fp32_bench = _benchmark_tts_v08(
            fp32_path, bench_ids, sample_film, sample_style, sample_prosody, lang_id=1, threads=threads
        )
        int8_bench = _benchmark_tts_v08(
            int8_path, bench_ids, sample_film, sample_style, sample_prosody, lang_id=1, threads=threads
        )
        int8_zeroshot_bench = _benchmark_tts_v08(
            int8_path, bench_ids, sample_film, sample_style, sample_prosody, lang_id=0, threads=threads
        )
    else:
        fp32_bench = {}
        int8_bench = {}
        int8_zeroshot_bench = {}

    return {
        "param_count": int(model.onnx_param_count()),
        "predictor_params": int(sum(p.numel() for p in model.predictor.parameters())),
        "vocoder_params": int(sum(p.numel() for p in model.vocoder.parameters())),
        "num_inputs": 15,
        "input_names": list(V08_STREAMING_INPUT_NAMES),
        "fp32": {
            "file": fp32_path.name,
            "size_bytes": int(fp32_path.stat().st_size),
            "size_mb": round(fp32_path.stat().st_size / (1024.0 * 1024.0), 3),
            "conv_integer": 0,
            "bench": fp32_bench,
        },
        "int8": {
            "file": int8_path.name,
            "size_bytes": int(int8_path.stat().st_size),
            "size_mb": round(int8_path.stat().st_size / (1024.0 * 1024.0), 3),
            "conv_integer": 0,
            "bench": int8_bench,
            "bench_zeroshot_lang0": int8_zeroshot_bench,
        },
    }


def export_v08_checkpoint(
    ckpt_path: str | Path,
    out_dir: str | Path,
    v04_vocab: str | Path | None = None,
    threads: int = 2,
    run_bench: bool = True,
) -> dict[str, Any]:
    """Export v0.8 Cloner + Streaming TTS (FP32 & INT8) + `vocab_ipa256.json` + `lang_map.json` + `export_report.json`."""
    t0 = time.perf_counter()
    ckpt = Path(ckpt_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cloner = _build_cloner_from_ckpt(ck)
    model = _build_v08_model_from_ckpt(ck)

    rng = np.random.default_rng(42)
    t_arr = np.arange(CLONER_BENCH_SAMPLES, dtype=np.float32) / 16000.0
    bench_audio_3s = (
        0.15 * np.sin(2.0 * np.pi * 165.0 * t_arr)
        + 0.05 * np.sin(2.0 * np.pi * 330.0 * t_arr)
        + 0.01 * rng.standard_normal(CLONER_BENCH_SAMPLES)
    ).astype(np.float32)

    cloner_rep, cloner_outs = export_cloner_v08(
        cloner, out, bench_audio_3s, threads=threads, run_bench=run_bench
    )
    tts_rep = export_tts_v08(
        model,
        out,
        sample_film=cloner_outs[0][0],
        sample_style=cloner_outs[1][0],
        sample_prosody=cloner_outs[2][0],
        threads=threads,
        run_bench=run_bench,
    )

    vocab = load_universal_ipa_vocab(v04_vocab)
    vocab_path = out / "vocab_ipa256.json"
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    lang_map = {
        "vocab_size": VOCAB_SIZE_V08,
        "pad_id": PAD_ID_V08,
        "num_langs": NUM_LANGS_V08,
        "tier2_langs": list(TIER2_LANGS),
        "lang_to_id": dict(LANG_TO_ID),
        "id_to_lang": {str(k): v for k, v in ID_TO_LANG.items()},
        "espeak_lang_map": dict(ESPEAK_LANG_MAP),
    }
    lang_map_path = out / "lang_map.json"
    lang_map_path.write_text(json.dumps(lang_map, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "version": "v0.8",
        "opset": 17,
        "ckpt": str(ckpt),
        "out_dir": str(out),
        "vocab_file": vocab_path.name,
        "lang_map_file": lang_map_path.name,
        "total_conv_integer": (
            cloner_rep["fp32"]["conv_integer"]
            + cloner_rep["int8"]["conv_integer"]
            + tts_rep["fp32"]["conv_integer"]
            + tts_rep["int8"]["conv_integer"]
        ),
        "cloner": cloner_rep,
        "tts": tts_rep,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    report_path = out / "export_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[export_v08] DONE in {report['elapsed_s']:.1f}s | "
        f"cloner_int8={cloner_rep['int8']['size_mb']:.3f}MB "
        f"tts_int8={tts_rep['int8']['size_mb']:.3f}MB | "
        f"ConvInteger={report['total_conv_integer']} | report -> {report_path}",
        flush=True,
    )
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Export Chotu TTS v0.8 Cloner + Streaming Multilingual TTS to ONNX (FP32 + INT8)."
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to v0.8 checkpoint (.pt)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for ONNX files & report")
    parser.add_argument("--v04-vocab", type=Path, default=None, help="Optional base v04 vocab.json to extend")
    parser.add_argument("--threads", type=int, default=2, help="ORT CPU threads for benchmarking")
    parser.add_argument("--no-bench", action="store_true", help="Skip CPU latency/RTF benchmarking")
    args = parser.parse_args(argv)

    export_v08_checkpoint(
        ckpt_path=args.ckpt,
        out_dir=args.out_dir,
        v04_vocab=args.v04_vocab,
        threads=args.threads,
        run_bench=not args.no_bench,
    )


if __name__ == "__main__":
    main()


__all__ = [
    "stream_run_ort_v08",
    "export_cloner_v08",
    "export_tts_v08",
    "export_v08_checkpoint",
    "main",
]
