"""Auto-Exporter & Auto-Uploader for Chotu TTS v0.6 (End-to-End Voice Cloner + Streaming TTS).

Produces `<export_dir>/`:
  - `chotu_v0_6_cloner_fp32.onnx`  (EndToEndVoiceCloner: 16kHz raw audio -> VoicePack tensors, opset 17, 0 ConvInteger)
  - `chotu_v0_6_cloner_int8.onnx`  (Dynamic INT8 MatMul/Gemm cloner, FP32 PhysicsFrontEnd86, 0 ConvInteger)
  - `chotu_tts_v0_6_fp32.onnx`     (StreamingChotuV06TTS FP32, Opt #4 graph surgery, opset 17, 0 ConvInteger)
  - `chotu_tts_v0_6_int8_mm.onnx`  (Opt #1 FP32-FFT + vocoder MatMuls excluded, predictor INT8, 0 ConvInteger)
  - `chotu_tts_v0_6_int8_all.onnx` (Opt #1 FP32-FFT excluded, all neural MatMuls INT8, 0 ConvInteger)
  - `voices/<speaker>.chotuvp`     (50 diverse 9,076 B FP16 VoicePacks)
  - `voices/index.json`
  - `vocab.json`
  - `config.json`
  - `samples/*.wav`                (6 streamed 24 kHz WAVs: 3 seen + 3 unseen zero-shot via cloner INT8 -> TTS INT8)
  - `README.md`

Uploads to PUBLIC Hugging Face model repo (`KingNish/Chotu-TTS-v0.6`) and optionally deploys
the Space (`KingNish/Chotu-TTS`) using strictly `os.environ.get("HF_TOKEN")`.
"""

from __future__ import annotations

import argparse
import inspect
import io
import json
import math
import os
import shutil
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

from chotu_tts.core.onnx_opt import (
    count_conv_integer,
    find_fft_and_dsp_matmul_nodes,
    find_vocoder_neural_matmul_nodes,
    optimize_onnx_graph,
)
from chotu_tts.export.common import (
    FS,
    inspect_io_schema,
    save_wav_i16,
    select_diverse_voices,
)
from chotu_tts.v06.voicepack import (
    FILM_PACK_DIM,
    PROSODY_DIM,
    STYLE_TOKENS_SHAPE,
    VoicePack,
)

CLONER_SR = 16000
CLONER_BENCH_SAMPLES = 3 * CLONER_SR  # 3.0s clip at 16 kHz
CLONER_INPUT_NAMES = ["audio"]
CLONER_OUTPUT_NAMES = ["film_pack", "style_tokens", "prosody_stats", "spk_id"]

DEFAULT_TTS_STATE_NAMES = [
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
DEFAULT_TTS_OUTPUT_NAMES = [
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


def _make_ort_session(onnx_path: str | Path, threads: int = 2) -> ort.InferenceSession:
    """Create a zero-spin CPU ONNX Runtime session safe for 2-CPU environments."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])


def _resample_24k_to_16k_np(wav_24k: np.ndarray, orig_sr: int = FS, target_sr: int = CLONER_SR) -> np.ndarray:
    """Resample mono float32 waveform from 24 kHz to 16 kHz."""
    from scipy.signal import resample_poly

    x = np.asarray(wav_24k, dtype=np.float32).ravel()
    if orig_sr == target_sr or x.size == 0:
        return x
    g = math.gcd(orig_sr, target_sr)
    return resample_poly(x, target_sr // g, orig_sr // g).astype(np.float32)


def _read_ogg_clip(ogg_path: Path, a_off: int, a_len: int) -> np.ndarray:
    """Decode one OGG/Vorbis clip from packed `audio.ogg.bin`."""
    import soundfile as sf

    with open(ogg_path, "rb") as f:
        f.seek(a_off)
        raw = f.read(a_len)
    wav, _ = sf.read(io.BytesIO(raw), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return np.asarray(wav, dtype=np.float32).ravel()


def _find_frontend_dsp_matmul_nodes(onnx_path: Path) -> list[str]:
    """Identify DSP/STFT/mel MatMul nodes in PhysicsFrontEnd86 to keep strictly FP32."""
    model = onnx.load(str(onnx_path))
    hints = ("frontend", "dft", "fft", "stft", "mel_fb", "dct", "f16_", "f32_", "cep", "basis")
    exclude: list[str] = []
    for idx, node in enumerate(model.graph.node):
        if node.op_type != "MatMul":
            continue
        node_str = (node.name or "").lower()
        inps_lower = [inp.lower() for inp in node.input]
        if any(h in node_str for h in hints) or any(h in inp for inp in inps_lower for h in hints):
            if not node.name:
                node.name = f"frontend_matmul_{idx}"
            exclude.append(node.name)
    return sorted(set(exclude))


def _load_cloner_state_dict(cloner: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """Load `cloner_state_dict` into `EndToEndVoiceCloner` whether keyed at root or under `.cloner`."""
    try:
        cloner.load_state_dict(state_dict, strict=True)
        return
    except RuntimeError:
        pass
    if hasattr(cloner, "cloner") and isinstance(cloner.cloner, nn.Module):
        try:
            cloner.cloner.load_state_dict(state_dict, strict=True)
            return
        except RuntimeError:
            pass
    cloner.load_state_dict(state_dict, strict=False)


def _build_streaming_v06(
    pred_cfg: dict[str, Any],
    pred_sd: dict[str, torch.Tensor],
    voc_cfg: dict[str, Any],
    voc_sd: dict[str, torch.Tensor],
) -> nn.Module:
    """Instantiate `StreamingChotuV06TTS` cleanly from checkpoint dicts."""
    from chotu_tts.models.v06 import ChotuV06Config, ChotuV06Model, StreamingChotuV06TTS

    sig = inspect.signature(StreamingChotuV06TTS.__init__)
    params = [p for p in sig.parameters if p != "self"]
    if len(params) >= 4 and params[0] in ("pred_cfg", "predictor_config", "pred_config"):
        return StreamingChotuV06TTS(pred_cfg, pred_sd, voc_cfg, voc_sd).eval()

    cfg_fields = {k: v for k, v in pred_cfg.items() if hasattr(ChotuV06Config, k)}
    if "voc_mid_dim" not in cfg_fields and "mid_dim" in voc_cfg:
        cfg_fields["voc_mid_dim"] = voc_cfg["mid_dim"]
    if "noise_bank_len" not in cfg_fields and "noise_bank_len" in voc_cfg:
        cfg_fields["noise_bank_len"] = voc_cfg["noise_bank_len"]
    model = ChotuV06Model(ChotuV06Config(**cfg_fields)).eval()
    model.predictor.load_state_dict(pred_sd, strict=False)
    model.vocoder.load_state_dict(voc_sd, strict=False)
    if hasattr(model, "to_streaming"):
        return model.to_streaming().eval()
    return StreamingChotuV06TTS(model.predictor, model.vocoder).eval()


def _resolve_tts_io(
    wrapper: nn.Module,
    dummy_ids: np.ndarray,
    film_pack: np.ndarray,
    style_tokens: np.ndarray,
    prosody_stats: np.ndarray,
) -> tuple[tuple[torch.Tensor, ...], list[str], list[str], dict[str, dict[int, str]]]:
    """Build exact dummy inputs, input/output names, and dynamic axes for `StreamingChotuV06TTS`."""
    states = wrapper.init_states(batch_size=1)
    sig_params = [p for p in inspect.signature(wrapper.forward).parameters if p != "self"]

    if hasattr(wrapper, "INPUT_NAMES"):
        input_names = list(wrapper.INPUT_NAMES)
    else:
        input_names = list(sig_params)

    if hasattr(wrapper, "OUTPUT_NAMES"):
        output_names = list(wrapper.OUTPUT_NAMES)
    else:
        n_states = len(states)
        if n_states == len(DEFAULT_TTS_STATE_NAMES):
            output_names = list(DEFAULT_TTS_OUTPUT_NAMES)
        else:
            state_tail = input_names[-n_states:]
            output_names = ["audio_chunk"] + [f"new_{s}" for s in state_tail]

    dummy_chunk = torch.from_numpy(np.asarray(dummy_ids[:16], dtype=np.int64)[None, :])
    dummy_film = torch.from_numpy(np.asarray(film_pack, dtype=np.float32).reshape(1, FILM_PACK_DIM).copy())
    dummy_style = torch.from_numpy(np.asarray(style_tokens, dtype=np.float32).reshape(1, *STYLE_TOKENS_SHAPE).copy())
    dummy_prosody = torch.from_numpy(np.asarray(prosody_stats, dtype=np.float32).reshape(1, PROSODY_DIM).copy())
    dummy_commit = torch.tensor([min(8, dummy_chunk.shape[1])], dtype=torch.int64)

    n_states = len(states)
    non_state_names = input_names[: len(input_names) - n_states]
    tensor_map: dict[str, torch.Tensor] = {
        "phoneme_chunk": dummy_chunk,
        "film_pack": dummy_film,
        "style_tokens": dummy_style,
        "prosody_stats": dummy_prosody,
        "commit_len": dummy_commit,
    }
    head_inputs: list[torch.Tensor] = []
    for name in non_state_names:
        if name not in tensor_map:
            raise ValueError(f"Unsupported StreamingChotuV06TTS input parameter: {name!r}")
        head_inputs.append(tensor_map[name])

    dynamic_axes = {
        "phoneme_chunk": {1: "C"},
        "audio_chunk": {1: "N_samples"},
    }
    return tuple(head_inputs) + tuple(states), input_names, output_names, dynamic_axes


def stream_run_ort_v06(
    sess: ort.InferenceSession,
    phoneme_ids: np.ndarray,
    film_pack: np.ndarray,
    style_tokens: np.ndarray,
    prosody_stats: np.ndarray | None = None,
    chunk_size: int = 8,
    halo: int = 8,
) -> tuple[np.ndarray, float, float]:
    """Run stateful streaming inference on an exported Chotu v0.6 TTS ONNX model."""
    dtype_map = {"tensor(float)": np.float32, "tensor(int64)": np.int64}
    in_infos = sess.get_inputs()
    out_names = [o.name for o in sess.get_outputs()]
    non_state = {"phoneme_chunk", "film_pack", "style_tokens", "prosody_stats", "commit_len"}

    states: dict[str, np.ndarray] = {}
    state_keys: list[str] = []
    for inp in in_infos:
        if inp.name in non_state:
            continue
        state_keys.append(inp.name)
        states[inp.name] = np.zeros([int(d) for d in inp.shape], dtype=dtype_map[inp.type])

    fp_arr = np.asarray(film_pack, dtype=np.float32).reshape(1, FILM_PACK_DIM)
    st_arr = np.asarray(style_tokens, dtype=np.float32).reshape(1, *STYLE_TOKENS_SHAPE)
    pr_arr = (
        np.asarray(prosody_stats, dtype=np.float32).reshape(1, PROSODY_DIM)
        if prosody_stats is not None
        else np.zeros((1, PROSODY_DIM), dtype=np.float32)
    )
    in_name_set = {inp.name for inp in in_infos}

    chunks: list[np.ndarray] = []
    pos = 0
    total_len = len(phoneme_ids)
    t0 = time.perf_counter()
    ttfa = 0.0

    while pos < total_len:
        com = min(chunk_size, total_len - pos)
        end = min(total_len, pos + com + halo)
        feed: dict[str, np.ndarray] = {
            "phoneme_chunk": np.asarray(phoneme_ids[pos:end], dtype=np.int64)[None, :],
            "film_pack": fp_arr,
            "style_tokens": st_arr,
            "commit_len": np.array([com], dtype=np.int64),
            **states,
        }
        if "prosody_stats" in in_name_set:
            feed["prosody_stats"] = pr_arr

        outs = sess.run(out_names, feed)
        if pos == 0:
            ttfa = time.perf_counter() - t0
        chunks.append(outs[0][0])
        for name, val in zip(state_keys, outs[1:]):
            states[name] = val
        pos += com

    dt = time.perf_counter() - t0
    wav = np.concatenate(chunks, axis=0) if chunks else np.zeros((0,), dtype=np.float32)
    return wav, dt, ttfa


def _run_cloner_ort(
    sess: ort.InferenceSession,
    wav_16k: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run exported EndToEndVoiceCloner ONNX on a mono 16 kHz float32 clip."""
    x = np.asarray(wav_16k, dtype=np.float32).ravel()
    if x.size < 4000:
        x = np.pad(x, (0, 4000 - x.size))
    inp_name = sess.get_inputs()[0].name
    outs = sess.run(CLONER_OUTPUT_NAMES, {inp_name: x[None, :]})
    return (
        np.asarray(outs[0][0], dtype=np.float32),
        np.asarray(outs[1][0], dtype=np.float32),
        np.asarray(outs[2][0], dtype=np.float32),
        np.asarray(outs[3][0], dtype=np.float32),
    )


def _benchmark_cloner_ort(
    onnx_path: Path,
    audio_3s: np.ndarray,
    warmup: int = 3,
    runs: int = 12,
    threads: int = 2,
) -> tuple[dict[str, float], list[np.ndarray]]:
    """Benchmark cloner ONNX latency in ms on a 3s 16 kHz clip and return outputs."""
    sess = _make_ort_session(onnx_path, threads=threads)
    inp_name = sess.get_inputs()[0].name
    feed = {inp_name: audio_3s[None, :].astype(np.float32)}

    outs: list[np.ndarray] = []
    for _ in range(warmup):
        outs = sess.run(CLONER_OUTPUT_NAMES, feed)

    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        outs = sess.run(CLONER_OUTPUT_NAMES, feed)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    for arr in outs:
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite output produced by {onnx_path.name}")

    return {
        "median_ms": round(float(statistics.median(times_ms)), 2),
        "mean_ms": round(float(statistics.mean(times_ms)), 2),
        "min_ms": round(float(min(times_ms)), 2),
    }, outs


def _export_cloner_models(
    cloner_sd: dict[str, torch.Tensor],
    cloner_cfg: dict[str, Any],
    export_dir: Path,
    bench_audio_3s: np.ndarray,
    threads: int = 2,
) -> tuple[dict[str, Any], dict[str, Any], int]:
    """Export cloner (`EndToEndVoiceCloner` or `EndToEndReDimCAMCloner`) to FP32 + INT8 ONNX."""
    if cloner_cfg.get("cloner_arch") == "redim_cam":
        from chotu_tts.v06.redim_cloner import EndToEndReDimCAMCloner, ReDimCAMCloner

        inner_sig = inspect.signature(ReDimCAMCloner.__init__)
        valid_cfg = {k: v for k, v in cloner_cfg.items() if k in inner_sig.parameters}
        cloner: nn.Module = EndToEndReDimCAMCloner(cloner=ReDimCAMCloner(**valid_cfg)).eval()
    else:
        from chotu_tts.v06.cloner import EndToEndVoiceCloner

        init_sig = inspect.signature(EndToEndVoiceCloner.__init__)
        valid_cfg = {k: v for k, v in cloner_cfg.items() if k in init_sig.parameters}
        cloner = EndToEndVoiceCloner(**valid_cfg).eval()
    _load_cloner_state_dict(cloner, cloner_sd)
    n_cloner_params = int(sum(p.numel() for p in cloner.parameters()))

    fp32_path = export_dir / "chotu_v0_6_cloner_fp32.onnx"
    int8_path = export_dir / "chotu_v0_6_cloner_int8.onnx"
    dummy_audio = torch.from_numpy(bench_audio_3s[None, :].astype(np.float32).copy())

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": CLONER_INPUT_NAMES,
        "output_names": CLONER_OUTPUT_NAMES,
        "dynamic_axes": {"audio": {1: "samples"}},
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with tempfile.TemporaryDirectory(prefix="chotu_v06_cloner_") as tmp_dir:
        tmp = Path(tmp_dir)
        raw_fp32 = tmp / "cloner_raw.onnx"
        tmp_int8 = tmp / "cloner_int8_raw.onnx"

        with torch.no_grad():
            torch.onnx.export(cloner, (dummy_audio,), str(raw_fp32), **export_kwargs)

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
            model_output=str(tmp_int8),
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=exclude_frontend,
            weight_type=QuantType.QInt8,
            extra_options={"MatMulConstBOnly": True},
        )
        optimize_onnx_graph(
            tmp_int8,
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
            raise RuntimeError(f"Expected 0 ConvInteger in cloner {tag}, found {n_ci}")

    fp32_bench, fp32_outs = _benchmark_cloner_ort(fp32_path, bench_audio_3s, threads=threads)
    int8_bench, int8_outs = _benchmark_cloner_ort(int8_path, bench_audio_3s, threads=threads)

    film_diff = float(np.max(np.abs(fp32_outs[0] - int8_outs[0])))
    spk_cos = float(
        np.dot(fp32_outs[3].ravel(), int8_outs[3].ravel())
        / (float(np.linalg.norm(fp32_outs[3])) * float(np.linalg.norm(int8_outs[3])) + 1e-12)
    )
    cloner_io = inspect_io_schema(fp32_path, threads=threads)

    cloner_stats = {
        "fp32": {
            "file": fp32_path.name,
            "size_bytes": fp32_path.stat().st_size,
            "size_kb": round(fp32_path.stat().st_size / 1024.0, 1),
            "size_mb": round(fp32_path.stat().st_size / (1024.0 * 1024.0), 3),
            "conv_integer": 0,
            "bench_3s_ms": fp32_bench,
        },
        "int8": {
            "file": int8_path.name,
            "size_bytes": int8_path.stat().st_size,
            "size_kb": round(int8_path.stat().st_size / 1024.0, 1),
            "size_mb": round(int8_path.stat().st_size / (1024.0 * 1024.0), 3),
            "conv_integer": 0,
            "bench_3s_ms": int8_bench,
            "film_max_diff_vs_fp32": round(film_diff, 4),
            "spk_cos_vs_fp32": round(spk_cos, 5),
        },
    }
    return cloner_stats, cloner_io, n_cloner_params


def _export_tts_models(
    pred_cfg: dict[str, Any],
    pred_sd: dict[str, torch.Tensor],
    voc_cfg: dict[str, Any],
    voc_sd: dict[str, torch.Tensor],
    export_dir: Path,
    dummy_ids: np.ndarray,
    sample_film: np.ndarray,
    sample_style: np.ndarray,
    sample_prosody: np.ndarray,
    threads: int = 2,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    """Export `StreamingChotuV06TTS` to FP32, INT8-MM, INT8-ALL ONNX (Opt #1 + Opt #4, 0 ConvInteger)."""
    wrapper = _build_streaming_v06(pred_cfg, pred_sd, voc_cfg, voc_sd)
    n_tot = int(sum(p.numel() for p in wrapper.parameters()))
    n_voc = int(sum(p.numel() for p in wrapper.vocoder.parameters())) if hasattr(wrapper, "vocoder") else 0
    n_pred = n_tot - n_voc

    dummy_inputs, input_names, output_names, dynamic_axes = _resolve_tts_io(
        wrapper, dummy_ids, sample_film, sample_style, sample_prosody
    )

    fp32_path = export_dir / "chotu_tts_v0_6_fp32.onnx"
    int8_mm_path = export_dir / "chotu_tts_v0_6_int8_mm.onnx"
    int8_all_path = export_dir / "chotu_tts_v0_6_int8_all.onnx"

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    voc_mid_dim = int(voc_cfg.get("mid_dim", pred_cfg.get("voc_mid_dim", 240)))

    with tempfile.TemporaryDirectory(prefix="chotu_v06_tts_") as tmp_dir:
        tmp = Path(tmp_dir)
        raw_fp32 = tmp / "tts_raw.onnx"
        tmp_mm = tmp / "tts_mm.onnx"
        tmp_all = tmp / "tts_all.onnx"

        with torch.no_grad():
            torch.onnx.export(wrapper, dummy_inputs, str(raw_fp32), **export_kwargs)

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

        exclude_fft = find_fft_and_dsp_matmul_nodes(fp32_path, n_bins=257)
        exclude_voc = find_vocoder_neural_matmul_nodes(fp32_path, mid_dim=voc_mid_dim, n_bins=257)

        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(tmp_mm),
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=sorted(set(exclude_fft) | set(exclude_voc)),
            weight_type=QuantType.QInt8,
            extra_options={"MatMulConstBOnly": True},
        )
        optimize_onnx_graph(
            tmp_mm,
            int8_mm_path,
            run_ort_basic=False,
            pack_fp16_tables=True,
            minify_names=True,
            opset=17,
        )

        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(tmp_all),
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=exclude_fft,
            weight_type=QuantType.QInt8,
            extra_options={"MatMulConstBOnly": True},
        )
        optimize_onnx_graph(
            tmp_all,
            int8_all_path,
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

    tts_io = inspect_io_schema(fp32_path, threads=threads)
    verify_stats: dict[str, Any] = {}
    ref_wav: np.ndarray | None = None
    bench_ids = dummy_ids[:32] if len(dummy_ids) >= 32 else dummy_ids

    for tag, path in (
        ("fp32", fp32_path),
        ("int8_mm", int8_mm_path),
        ("int8_all", int8_all_path),
    ):
        onnx.checker.check_model(onnx.load(str(path)))
        n_ci = count_conv_integer(path)
        if n_ci != 0:
            raise RuntimeError(f"Expected 0 ConvInteger in TTS {tag}, found {n_ci}")

        sess = _make_ort_session(path, threads=threads)
        # Warmup
        stream_run_ort_v06(sess, bench_ids[:12], sample_film, sample_style, sample_prosody)
        wav, dt, ttfa = stream_run_ort_v06(sess, bench_ids, sample_film, sample_style, sample_prosody)
        rms = float(np.sqrt(np.mean(wav**2))) if wav.size > 0 else 0.0
        dur_s = len(wav) / float(FS)
        if not np.all(np.isfinite(wav)):
            raise RuntimeError(f"TTS {tag} produced non-finite audio")
        if rms <= 1e-5:
            raise RuntimeError(f"TTS {tag} produced silent audio (rms={rms})")

        if ref_wav is None:
            ref_wav = wav
            max_diff = 0.0
        else:
            n_min = min(len(ref_wav), len(wav))
            max_diff = float(np.max(np.abs(ref_wav[:n_min] - wav[:n_min])))

        rtf = dt / max(dur_s, 1e-6)
        verify_stats[tag] = {
            "file": path.name,
            "size_bytes": path.stat().st_size,
            "size_kb": round(path.stat().st_size / 1024.0, 1),
            "size_mb": round(path.stat().st_size / (1024.0 * 1024.0), 3),
            "conv_integer": 0,
            "rms": round(rms, 4),
            "rtf": round(rtf, 4),
            "xrt": round(1.0 / max(rtf, 1e-6), 1),
            "ttfa_ms": round(ttfa * 1000.0, 2),
            "max_diff_vs_fp32": round(max_diff, 4),
        }

    param_counts = {"predictor": n_pred, "vocoder": n_voc, "total": n_tot}
    return verify_stats, tts_io, param_counts


def _pick_speaker_ref_audio_16k(
    sid: int,
    spk_to_clips: dict[int, list[int]],
    ogg_path: Path,
    a_offs: np.ndarray,
    a_lens: np.ndarray,
    exclude_ci: int | None = None,
    max_samples_16k: int = 6 * CLONER_SR,
) -> np.ndarray:
    """Pick a reference utterance for speaker `sid`, decode from OGG, and resample to 16 kHz."""
    cands = spk_to_clips.get(sid, [])
    chosen = None
    if exclude_ci is not None:
        other = [c for c in cands if c != exclude_ci]
        if other:
            chosen = other[0]
    if chosen is None:
        chosen = cands[0] if cands else 0
    wav_24k = _read_ogg_clip(ogg_path, int(a_offs[chosen]), int(a_lens[chosen]))
    wav_16k = _resample_24k_to_16k_np(wav_24k, orig_sr=FS, target_sr=CLONER_SR)
    if len(wav_16k) > max_samples_16k:
        wav_16k = wav_16k[:max_samples_16k]
    if len(wav_16k) < CLONER_SR:
        wav_16k = np.pad(wav_16k, (0, CLONER_SR - len(wav_16k)))
    return wav_16k


def _upload_hf_and_space(
    export_dir: Path,
    repo_id: str,
    space_dir: str | Path | None,
    space_repo_id: str,
    cloner_stats: dict[str, Any],
    tts_stats: dict[str, Any],
    eval_metrics: dict[str, Any],
) -> None:
    """Upload exported v0.6 artifacts to Public HF model repo and optionally deploy Space."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("[upload] HF_TOKEN not set in environment; skipping upload.", flush=True)
        return

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=str(export_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=(
            f"Upload Chotu TTS v0.6 "
            f"(cloner_int8={cloner_stats['int8']['size_mb']:.2f}MB, "
            f"tts_int8_all={tts_stats['int8_all']['size_kb']:.1f}KB, "
            f"unseen UTMOS={eval_metrics.get('utmos_unseen', 0.0):.3f}, "
            f"unseen cos={eval_metrics.get('spk_cos_unseen', 0.0):.3f})"
        ),
    )
    print(f"[upload] Uploaded {export_dir} -> https://huggingface.co/{repo_id} (private=False)", flush=True)

    if space_dir and space_repo_id:
        sp = Path(space_dir)
        if sp.is_dir() and any(sp.iterdir()):
            for attempt in range(2):
                try:
                    api.upload_folder(
                        folder_path=str(sp),
                        repo_id=space_repo_id,
                        repo_type="space",
                        delete_patterns=["assets/*"],
                        commit_message="Auto-deploy Chotu TTS v0.6 Space (End-to-End Voice Cloner + 9.1 KB .chotuvp)",
                    )
                    print(
                        f"[upload-space] Deployed {sp} -> https://huggingface.co/spaces/{space_repo_id}",
                        flush=True,
                    )
                    break
                except Exception as exc:
                    if attempt == 0:
                        print(f"[upload-space] Attempt 1 failed ({exc}); retrying in 10s...", flush=True)
                        time.sleep(10)
                    else:
                        print(
                            f"[upload-space] Failed after retry ({exc}); model upload preserved.",
                            flush=True,
                        )
        else:
            print(f"[upload-space] Skipping Space deploy (directory missing or empty: {sp}).", flush=True)


def export_v06_all(
    ckpt_path: str | Path,
    data_dir: str | Path,
    export_dir: str | Path,
    repo_id: str = "KingNish/Chotu-TTS-v0.6",
    space_dir: str | Path = "",
    space_repo_id: str = "KingNish/Chotu-TTS",
    upload: bool = True,
    top_k_voices: int = 50,
    threads: int = 2,
) -> dict[str, Any]:
    """Export Chotu TTS v0.6 Cloner + Streaming TTS ONNX, 50 .chotuvp voices, 6 WAV samples, README, and upload."""
    ckpt_p = Path(ckpt_path)
    data_p = Path(data_dir)
    out_p = Path(export_dir)
    voices_dir = out_p / "voices"
    samples_dir = out_p / "samples"
    out_p.mkdir(parents=True, exist_ok=True)
    voices_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cloner_sd = ckpt["cloner_state_dict"]
    pred_sd = ckpt["pred_state_dict"]
    voc_sd = ckpt["vocoder_state_dict"]
    cloner_cfg = dict(ckpt.get("cloner_config", {}))
    pred_cfg = dict(ckpt.get("predictor_config", {}))
    voc_cfg = dict(ckpt.get("vocoder_config", {}))
    eval_metrics = dict(ckpt.get("eval_metrics", {}))

    meta = json.loads((data_p / "meta.json").read_text(encoding="utf-8"))
    spk_embs = np.load(data_p / "spk_embs.npy")
    ids_flat = np.load(data_p / "ids.npy", mmap_mode="r")
    p_offs = np.load(data_p / "phoneme_offsets.npy")
    spk_ids = np.load(data_p / "speaker_id.npy")
    splits = np.load(data_p / "split.npy")
    a_offs = np.load(data_p / "audio_offsets.npy")
    a_lens = np.load(data_p / "audio_lens.npy")
    ogg_path = data_p / "audio.ogg.bin"

    spk_to_clips: dict[int, list[int]] = {}
    for ci_i, sid_i in enumerate(spk_ids):
        spk_to_clips.setdefault(int(sid_i), []).append(ci_i)

    seen_eval_idx = np.where(splits == 1)[0]
    unseen_eval_idx = np.where(splits == 2)[0]
    first_ci = int(seen_eval_idx[0]) if len(seen_eval_idx) > 0 else 0
    first_sid = int(spk_ids[first_ci])
    ids_0 = np.array(ids_flat[p_offs[first_ci] : p_offs[first_ci + 1]], dtype=np.int64)

    bench_wav = _pick_speaker_ref_audio_16k(
        first_sid, spk_to_clips, ogg_path, a_offs, a_lens, max_samples_16k=CLONER_BENCH_SAMPLES
    )
    if len(bench_wav) < CLONER_BENCH_SAMPLES:
        bench_wav = np.pad(bench_wav, (0, CLONER_BENCH_SAMPLES - len(bench_wav)))
    else:
        bench_wav = bench_wav[:CLONER_BENCH_SAMPLES]

    # 1. Export EndToEndVoiceCloner ONNX (FP32 + INT8)
    cloner_stats, cloner_io, n_cloner_params = _export_cloner_models(
        cloner_sd=cloner_sd,
        cloner_cfg=cloner_cfg,
        export_dir=out_p,
        bench_audio_3s=bench_wav,
        threads=threads,
    )

    cloner_int8_sess = _make_ort_session(out_p / "chotu_v0_6_cloner_int8.onnx", threads=threads)
    sample_film, sample_style, sample_prosody, _ = _run_cloner_ort(cloner_int8_sess, bench_wav)

    # 2. Export StreamingChotuV06TTS ONNX (FP32 + INT8-MM + INT8-ALL)
    tts_stats, tts_io, tts_params = _export_tts_models(
        pred_cfg=pred_cfg,
        pred_sd=pred_sd,
        voc_cfg=voc_cfg,
        voc_sd=voc_sd,
        export_dir=out_p,
        dummy_ids=ids_0,
        sample_film=sample_film,
        sample_style=sample_style,
        sample_prosody=sample_prosody,
        threads=threads,
    )

    # 3. Generate 50 diverse 9.1 KB .chotuvp voices + voices/index.json
    selected = select_diverse_voices(spk_embs, meta.get("speakers", []), top_k=top_k_voices)
    voice_index: dict[str, Any] = {
        "format": "chotuvp",
        "dtype": "float16",
        "bytes_per_voice": 9076,
        "cloner": "chotu_v0_6_cloner_int8.onnx",
        "voices": [],
    }
    for rank, spk in enumerate(selected):
        sid = int(spk["id"])
        vname = str(spk["name"])
        ref_16k = _pick_speaker_ref_audio_16k(sid, spk_to_clips, ogg_path, a_offs, a_lens)
        fp, st, pr, spk_id_vec = _run_cloner_ort(cloner_int8_sess, ref_16k)
        vp = VoicePack(film_pack=fp, style_tokens=st, prosody_stats=pr, spk_id=spk_id_vec)
        vp_path = voices_dir / f"{vname}.chotuvp"
        vp.save(vp_path, dtype="float16")
        sz = vp_path.stat().st_size
        if sz != 9076:
            raise RuntimeError(f"Expected 9076 B .chotuvp voice file, got {sz} B for {vname}")
        voice_index["voices"].append(
            {
                "rank": rank,
                "name": vname,
                "file": f"{vname}.chotuvp",
                "bytes": sz,
                "mean_f0_hz": float(spk.get("mean_f0_hz", 0.0)),
            }
        )
    (voices_dir / "index.json").write_text(json.dumps(voice_index, indent=2), encoding="utf-8")

    # 4. Copy vocab.json
    vocab_src = data_p / "vocab.json"
    if vocab_src.is_file():
        shutil.copy2(vocab_src, out_p / "vocab.json")

    # 5. Generate 6 streamed 24 kHz WAV samples (3 seen + 3 unseen zero-shot via cloner INT8 -> TTS INT8)
    tts_int8_sess = _make_ort_session(out_p / "chotu_tts_v0_6_int8_all.onnx", threads=threads)
    sample_files: list[str] = []
    speakers_list = meta.get("speakers", [])

    def _spk_name(sid_val: int) -> str:
        if 0 <= sid_val < len(speakers_list):
            return str(speakers_list[sid_val].get("name", f"spk_{sid_val}"))
        return f"spk_{sid_val}"

    for prefix_tag, eval_arr in (("seen", seen_eval_idx[:3]), ("unseen_zeroshot", unseen_eval_idx[:3])):
        for idx_k, ci in enumerate(eval_arr):
            ci_i = int(ci)
            sid = int(spk_ids[ci_i])
            ids_c = np.array(ids_flat[p_offs[ci_i] : p_offs[ci_i + 1]], dtype=np.int64)
            ref_16k = _pick_speaker_ref_audio_16k(
                sid, spk_to_clips, ogg_path, a_offs, a_lens, exclude_ci=ci_i
            )
            fp, st, pr, _ = _run_cloner_ort(cloner_int8_sess, ref_16k)
            swav, _, _ = stream_run_ort_v06(tts_int8_sess, ids_c, fp, st, pr)
            fname = f"{prefix_tag}_{idx_k}_{_spk_name(sid)}.wav"
            save_wav_i16(samples_dir / fname, swav, fs=FS)
            sample_files.append(f"samples/{fname}")

    del cloner_int8_sess
    del tts_int8_sess

    # 6. Write config.json & README.md
    config: dict[str, Any] = {
        "model": "Chotu-TTS-v0.6",
        "sample_rate": FS,
        "cloner_sample_rate": CLONER_SR,
        "voicepack_format": "chotuvp",
        "voicepack_bytes": 9076,
        "num_exported_voices": len(selected),
        "num_trained_speakers": int(meta.get("n_speakers_seen", 0)),
        "params": {
            "cloner": n_cloner_params,
            "predictor": tts_params["predictor"],
            "vocoder": tts_params["vocoder"],
            "tts_total": tts_params["total"],
            "all_total": n_cloner_params + tts_params["total"],
        },
        "cloner_config": cloner_cfg,
        "predictor_config": pred_cfg,
        "vocoder_config": voc_cfg,
        "onnx_files": {
            "cloner_fp32": "chotu_v0_6_cloner_fp32.onnx",
            "cloner_int8": "chotu_v0_6_cloner_int8.onnx",
            "tts_fp32": "chotu_tts_v0_6_fp32.onnx",
            "tts_int8_mm": "chotu_tts_v0_6_int8_mm.onnx",
            "tts_int8_all": "chotu_tts_v0_6_int8_all.onnx",
        },
        "cloner_verify": cloner_stats,
        "tts_verify": tts_stats,
        "cloner_io_schema": cloner_io,
        "tts_io_schema": tts_io,
        "samples": sample_files,
        "eval_metrics": eval_metrics,
    }
    (out_p / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    cloner_label = (
        "EndToEndReDimCAMCloner"
        if cloner_cfg.get("cloner_arch") == "redim_cam"
        else "PhysicsFrontEnd86` + `FullVoiceCloner"
    )
    readme = f"""---
license: apache-2.0
tags:
  - text-to-speech
  - tts
  - zero-shot-voice-cloning
  - onnx
  - streaming
  - edge-ai
---

# Chotu TTS v0.6

Ultra-tiny **end-to-end zero-shot voice cloning + streaming CPU TTS** with a built-in neural voice cloner (`{cloner_label}`, `{n_cloner_params:,}` params), style-token cross-attention TTS (`{tts_params['total']:,}` params), standard `ai.onnx` opset 17, **`0` `ConvInteger`**, and **`9.1 KB` `.chotuvp` VoicePacks**.

## Model Files

### Voice Cloner (Raw 16 kHz Audio -> `9.1 KB` VoicePack)
| File | Size | 3s Clip Latency (2 CPU) | ConvInteger |
| --- | ---: | ---: | ---: |
| `chotu_v0_6_cloner_fp32.onnx` | {cloner_stats['fp32']['size_mb']:.3f} MB ({cloner_stats['fp32']['size_kb']:.1f} KB) | {cloner_stats['fp32']['bench_3s_ms']['median_ms']:.1f} ms | 0 |
| `chotu_v0_6_cloner_int8.onnx` | {cloner_stats['int8']['size_mb']:.3f} MB ({cloner_stats['int8']['size_kb']:.1f} KB) | {cloner_stats['int8']['bench_3s_ms']['median_ms']:.1f} ms | 0 |

### Streaming TTS (Phonemes + VoicePack -> 24 kHz Audio)
| File | Size | RTF (2 CPU) | Speed | ConvInteger |
| --- | ---: | ---: | ---: | ---: |
| `chotu_tts_v0_6_fp32.onnx` | {tts_stats['fp32']['size_mb']:.3f} MB ({tts_stats['fp32']['size_kb']:.1f} KB) | {tts_stats['fp32']['rtf']:.4f} | {tts_stats['fp32']['xrt']:.1f}x RT | 0 |
| `chotu_tts_v0_6_int8_mm.onnx` | {tts_stats['int8_mm']['size_mb']:.3f} MB ({tts_stats['int8_mm']['size_kb']:.1f} KB) | {tts_stats['int8_mm']['rtf']:.4f} | {tts_stats['int8_mm']['xrt']:.1f}x RT | 0 |
| `chotu_tts_v0_6_int8_all.onnx` | {tts_stats['int8_all']['size_mb']:.3f} MB ({tts_stats['int8_all']['size_kb']:.1f} KB) | {tts_stats['int8_all']['rtf']:.4f} | {tts_stats['int8_all']['xrt']:.1f}x RT | 0 |

## Evaluation Summary
- **Seen Speakers**: UTMOS `{eval_metrics.get('utmos_seen', 0.0):.3f}` | WeSpeaker Cosine `{eval_metrics.get('spk_cos_seen', 0.0):.3f}` | MCD `{eval_metrics.get('mcd_seen', 0.0):.2f} dB`
- **Held-Out Unseen Zero-Shot Speakers**: UTMOS `{eval_metrics.get('utmos_unseen', 0.0):.3f}` | WeSpeaker Cosine `{eval_metrics.get('spk_cos_unseen', 0.0):.3f}` | MCD `{eval_metrics.get('mcd_unseen', 0.0):.2f} dB`

## Highlights
- **No external speaker encoder required at inference**: `chotu_v0_6_cloner_int8.onnx` takes raw 16 kHz audio directly and outputs `film_pack [1, 2786]`, `style_tokens [1, 8, 192]`, `prosody_stats [1, 16]`, and `spk_id [1, 192]`.
- **{len(selected)} pre-cloned `9.1 KB` `.chotuvp` voices** included in `voices/` (`voices/index.json`).
- **6 streamed 24 kHz samples** in `samples/` (3 seen + 3 unseen zero-shot, generated via `chotu_v0_6_cloner_int8.onnx` -> `chotu_tts_v0_6_int8_all.onnx`).
"""
    (out_p / "README.md").write_text(readme, encoding="utf-8")

    print(
        f"[export-v0.6] DONE -> {out_p} | "
        f"cloner_int8={cloner_stats['int8']['size_mb']:.2f}MB ({cloner_stats['int8']['bench_3s_ms']['median_ms']:.1f}ms/3s) | "
        f"tts_int8_all={tts_stats['int8_all']['size_kb']:.1f}KB (RTF={tts_stats['int8_all']['rtf']:.4f}) | "
        f"voices={len(selected)}x9.1KB | samples={len(sample_files)} | ConvInteger=0",
        flush=True,
    )

    if upload:
        _upload_hf_and_space(
            export_dir=out_p,
            repo_id=repo_id,
            space_dir=space_dir,
            space_repo_id=space_repo_id,
            cloner_stats=cloner_stats,
            tts_stats=tts_stats,
            eval_metrics=eval_metrics,
        )

    return config


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Export Chotu TTS v0.6 Cloner + Streaming TTS to ONNX & upload.")
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/v06/v06_best.pt"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/v04_data"))
    ap.add_argument("--export-dir", type=Path, default=Path("exports/chotu_v06"))
    ap.add_argument("--repo-id", type=str, default="KingNish/Chotu-TTS-v0.6")
    ap.add_argument("--space-dir", type=str, default="")
    ap.add_argument("--space-repo-id", type=str, default="KingNish/Chotu-TTS")
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args(argv)

    export_v06_all(
        ckpt_path=args.ckpt,
        data_dir=args.data_dir,
        export_dir=args.export_dir,
        repo_id=args.repo_id,
        space_dir=args.space_dir,
        space_repo_id=args.space_repo_id,
        upload=not args.no_upload,
    )


if __name__ == "__main__":
    main()


__all__ = ["export_v06_all", "stream_run_ort_v06", "main"]
