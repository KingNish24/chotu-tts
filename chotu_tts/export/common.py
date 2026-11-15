"""Shared ONNX export, Opt #1/#4 optimization, quantization, and CPU benchmarking utilities."""

from __future__ import annotations

import os
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

FS = 24000

INPUT_NAMES = [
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

OUTPUT_NAMES = [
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

STATE_NAMES = INPUT_NAMES[3:]


def save_wav_i16(path: str | Path, audio: np.ndarray, fs: int = FS) -> None:
    """Save mono float32 waveform to peak-protected 16-bit PCM WAV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(audio, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"Non-finite audio for {out_path}")
    peak = float(np.max(np.abs(x))) if x.size > 0 else 0.0
    if peak > 0.95:
        x = x * (0.95 / peak)
    pcm = np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(pcm.tobytes())


def inspect_io_schema(onnx_path: str | Path, threads: int = 2) -> dict[str, list[dict[str, Any]]]:
    """Return input/output tensor names, types, and shapes from an ONNX Runtime session."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    return {
        "inputs": [{"name": i.name, "type": i.type, "shape": list(i.shape)} for i in sess.get_inputs()],
        "outputs": [{"name": o.name, "type": o.type, "shape": list(o.shape)} for o in sess.get_outputs()],
    }


def stream_run_ort(
    sess: Any,
    phoneme_ids: np.ndarray,
    voice_vec: np.ndarray,
    chunk_size: int = 8,
    halo: int = 8,
    input_names: Sequence[str] = INPUT_NAMES,
    output_names: Sequence[str] = OUTPUT_NAMES,
) -> tuple[np.ndarray, float, float]:
    """Run stateful streaming inference on an exported Chotu ONNX model.

    Returns:
        (waveform_f32, total_elapsed_sec, ttfa_sec)
    """
    dtype_map = {"tensor(float)": np.float32, "tensor(int64)": np.int64}
    states: dict[str, np.ndarray] = {}
    for inp in sess.get_inputs():
        if inp.name in ("phoneme_chunk", "voice_vec", "commit_len", "speaker_id"):
            continue
        states[inp.name] = np.zeros([int(d) for d in inp.shape], dtype=dtype_map[inp.type])

    vv = np.asarray(voice_vec, dtype=np.float32).reshape(1, -1)
    chunks: list[np.ndarray] = []
    pos = 0
    total_len = len(phoneme_ids)
    t0 = time.perf_counter()
    ttfa = 0.0
    state_keys = list(input_names[3:])

    while pos < total_len:
        com = min(chunk_size, total_len - pos)
        end = min(total_len, pos + com + halo)
        feed = {
            "phoneme_chunk": np.asarray(phoneme_ids[pos:end], dtype=np.int64)[None, :],
            "voice_vec": vv,
            "commit_len": np.array([com], dtype=np.int64),
            **states,
        }
        outs = sess.run(list(output_names), feed)
        if pos == 0:
            ttfa = time.perf_counter() - t0
        chunks.append(outs[0][0])
        for name, val in zip(state_keys, outs[1:]):
            states[name] = val
        pos += com

    dt = time.perf_counter() - t0
    wav = np.concatenate(chunks, axis=0) if chunks else np.zeros((0,), dtype=np.float32)
    return wav, dt, ttfa


def benchmark_onnx_cpu(
    onnx_path: str | Path,
    phoneme_ids: np.ndarray | None = None,
    voice_vec: np.ndarray | None = None,
    runs: int = 3,
    threads: int = 2,
    fs: int = FS,
) -> dict[str, float]:
    """Benchmark CPU streaming RTF and Time-To-First-Audio (TTFA) for an ONNX model."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    inp_map = {i.name: i for i in sess.get_inputs()}
    if "voice_vec" not in inp_map:
        return {"rtf": 0.0, "xrt": 0.0, "ttfa_ms": 0.0, "dur_s": 0.0}

    v_dim = int(inp_map["voice_vec"].shape[-1])
    if phoneme_ids is None:
        phoneme_ids = np.array([50, 86, 54, 57, 16, 65, 87, 54, 46, 4] * 4, dtype=np.int64)
    if voice_vec is None:
        rng = np.random.default_rng(0)
        v = rng.standard_normal(v_dim).astype(np.float32)
        voice_vec = v / (float(np.linalg.norm(v)) + 1e-12)

    out_names = [o.name for o in sess.get_outputs()]
    in_names = [i.name for i in sess.get_inputs()]

    # Warmup
    stream_run_ort(sess, phoneme_ids[:16], voice_vec, input_names=in_names, output_names=out_names)

    rtfs: list[float] = []
    ttfas: list[float] = []
    dur_s = 0.0
    for _ in range(max(1, runs)):
        wav, dt, ttfa = stream_run_ort(sess, phoneme_ids, voice_vec, input_names=in_names, output_names=out_names)
        dur_s = len(wav) / float(fs)
        rtfs.append(dt / max(dur_s, 1e-6))
        ttfas.append(ttfa * 1000.0)

    mean_rtf = float(np.mean(rtfs))
    return {
        "rtf": round(mean_rtf, 5),
        "xrt": round(1.0 / max(mean_rtf, 1e-6), 1),
        "ttfa_ms": round(float(np.mean(ttfas)), 2),
        "dur_s": round(dur_s, 3),
    }


def export_and_optimize(
    wrapper: torch.nn.Module,
    dummy_inputs: tuple[torch.Tensor, ...],
    input_names: Sequence[str],
    output_names: Sequence[str],
    dynamic_axes: dict[str, dict[int, str]],
    out_dir: str | Path,
    prefix: str,
    quantize: bool = True,
    opset: int = 17,
    voc_mid_dim: int = 240,
    n_bins: int = 257,
    benchmark: bool = True,
) -> dict[str, Any]:
    """Export PyTorch streaming wrapper to FP32 ONNX (opset 17), apply Opt #4 + Opt #1 INT8 quantization.

    Produces:
      - `<out_dir>/<prefix>_fp32.onnx`
      - `<out_dir>/<prefix>_int8_mm.onnx`   (when `quantize=True`)
      - `<out_dir>/<prefix>_int8_all.onnx`  (when `quantize=True`, strictly 0 ConvInteger)
    """
    from chotu_tts.core.onnx_opt import (
        count_conv_integer,
        find_fft_and_dsp_matmul_nodes,
        find_vocoder_neural_matmul_nodes,
        optimize_onnx_graph,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    wrapper = wrapper.eval()

    fp32_path = out_path / f"{prefix}_fp32.onnx"
    int8_mm_path = out_path / f"{prefix}_int8_mm.onnx"
    int8_all_path = out_path / f"{prefix}_int8_all.onnx"

    with tempfile.TemporaryDirectory(prefix="chotu_export_") as tmp_dir:
        tmp = Path(tmp_dir)
        raw_fp32 = tmp / f"{prefix}_raw.onnx"

        torch.onnx.export(
            wrapper,
            dummy_inputs,
            str(raw_fp32),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=list(input_names),
            output_names=list(output_names),
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )

        # Opt #4 on FP32 (preserve names until Opt #1 FFT/DSP node detection completes)
        fp32_info = optimize_onnx_graph(
            raw_fp32,
            fp32_path,
            run_ort_basic=True,
            pack_fp16_tables=False,
            minify_names=False,
            opset=opset,
        )

        result: dict[str, Any] = {
            "fp32": {"path": str(fp32_path), **fp32_info},
        }

        if quantize:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            exclude_fft = find_fft_and_dsp_matmul_nodes(fp32_path, n_bins=n_bins)
            exclude_voc = find_vocoder_neural_matmul_nodes(fp32_path, mid_dim=voc_mid_dim, n_bins=n_bins)

            tmp_mm = tmp / f"{prefix}_mm.onnx"
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(tmp_mm),
                op_types_to_quantize=["MatMul", "Gemm"],
                nodes_to_exclude=sorted(set(exclude_fft) | set(exclude_voc)),
                weight_type=QuantType.QInt8,
                extra_options={"MatMulConstBOnly": True},
            )
            mm_info = optimize_onnx_graph(
                tmp_mm,
                int8_mm_path,
                run_ort_basic=False,
                pack_fp16_tables=True,
                minify_names=True,
                opset=opset,
            )

            tmp_all = tmp / f"{prefix}_all.onnx"
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(tmp_all),
                op_types_to_quantize=["MatMul", "Gemm"],
                nodes_to_exclude=exclude_fft,
                weight_type=QuantType.QInt8,
                extra_options={"MatMulConstBOnly": True},
            )
            all_info = optimize_onnx_graph(
                tmp_all,
                int8_all_path,
                run_ort_basic=False,
                pack_fp16_tables=True,
                minify_names=True,
                opset=opset,
            )

            n_conv_int = count_conv_integer(int8_all_path)
            if n_conv_int != 0:
                raise RuntimeError(f"Expected 0 ConvInteger ops in {int8_all_path}, found {n_conv_int}")

            result["int8_mm"] = {"path": str(int8_mm_path), **mm_info}
            result["int8_all"] = {"path": str(int8_all_path), **all_info}
            result["excluded_fft_nodes"] = len(exclude_fft)
            result["excluded_voc_nodes"] = len(exclude_voc)

        # Final name minification on FP32
        fp32_final = optimize_onnx_graph(
            fp32_path,
            fp32_path,
            run_ort_basic=False,
            pack_fp16_tables=False,
            minify_names=True,
            opset=opset,
        )
        result["fp32"] = {"path": str(fp32_path), **fp32_final}

    if benchmark:
        for tag in ("fp32", "int8_mm", "int8_all"):
            if tag in result:
                try:
                    result[tag]["bench"] = benchmark_onnx_cpu(result[tag]["path"], runs=2)
                except Exception as exc:
                    result[tag]["bench"] = {"error": str(exc)}

    return result


def select_diverse_voices(
    spk_embs: np.ndarray,
    speakers_meta: list[dict[str, Any]],
    top_k: int = 50,
) -> list[dict[str, Any]]:
    """Farthest-point greedy selection of top_k diverse seen speakers by cosine distance."""
    seen = [s for s in speakers_meta if not s.get("unseen", False)]
    if len(seen) <= top_k:
        return seen
    embs = np.stack([spk_embs[int(s["id"])] for s in seen], axis=0).astype(np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12
    embs = embs / norms

    f0s = np.array([float(s.get("mean_f0_hz", 160.0)) for s in seen], dtype=np.float32)
    selected_idx = [int(np.argmin(np.abs(f0s - np.median(f0s))))]
    min_dist = 1.0 - (embs @ embs[selected_idx[0]])

    while len(selected_idx) < top_k:
        nxt = int(np.argmax(min_dist))
        selected_idx.append(nxt)
        dist_nxt = 1.0 - (embs @ embs[nxt])
        min_dist = np.minimum(min_dist, dist_nxt)
        min_dist[nxt] = -1.0

    return [seen[i] for i in selected_idx]


def upload_to_hf(export_dir: str | Path, repo_id: str, private: bool = False) -> None:
    """Optionally upload an exported model folder to Hugging Face using os.environ.get('HF_TOKEN')."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is not set; skipping Hugging Face upload.")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(export_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload exported artifacts for {repo_id}",
    )
