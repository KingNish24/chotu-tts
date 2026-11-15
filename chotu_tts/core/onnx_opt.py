"""ONNX Graph Surgery & Quantization Safety Utilities for Chotu TTS.

Implements:
  - Opt #1: FP32-FFT / DSP MatMul exclusion detection (`find_fft_and_dsp_matmul_nodes`)
  - Opt #4: Lossless graph surgery (`optimize_onnx_graph` / `dedup_and_minify_onnx`):
      * Byte-level SHA-256 initializer deduplication (`dedup_initializers`)
      * Optional FP16 static-table packing (`pack_large_fp32_inits_fp16`)
      * `value_info` and docstring stripping (`strip_metadata_and_value_info`)
      * `ai.onnx:17` opset hygiene (`enforce_opset_hygiene`)
      * Base-62 tensor & node name minifier (`minify_onnx_names`)
  - `count_conv_integer(model)` checker enforcing 0 `ConvInteger` ops.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

_BASE62_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def base62_encode(n: int) -> str:
    """Encode a non-negative integer as a compact base-62 identifier."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if n == 0:
        return _BASE62_ALPHABET[0]
    chars: list[str] = []
    val = int(n)
    while val > 0:
        val, rem = divmod(val, 62)
        chars.append(_BASE62_ALPHABET[rem])
    return "".join(reversed(chars))


def _load_model(model_or_path: onnx.ModelProto | str | Path) -> onnx.ModelProto:
    if isinstance(model_or_path, onnx.ModelProto):
        return model_or_path
    return onnx.load(str(model_or_path))


def count_conv_integer(model: onnx.ModelProto | str | Path) -> int:
    """Return the number of `ConvInteger` nodes in an ONNX model (must be 0 for Chotu v0.3+)."""
    m = _load_model(model)
    return sum(1 for node in m.graph.node if node.op_type == "ConvInteger")


def find_fft_and_dsp_matmul_nodes(
    model_or_path: onnx.ModelProto | str | Path,
    n_bins: int = 257,
) -> list[str]:
    """Opt #1: Return MatMul node names belonging to FFT/DSP transforms so they stay strictly FP32."""
    model = _load_model(model_or_path)
    init_shapes: dict[str, tuple[int, ...]] = {
        init.name: tuple(int(d) for d in init.dims) for init in model.graph.initializer
    }
    dsp_shapes = {
        (16, 16),
        (32, 32),
        (36, int(n_bins)),
        (5, int(n_bins)),
        (36, 513),
        (5, 513),
    }
    dsp_name_hints = ("f16_", "f32_", "phi_syn", "phi_min_36", "phi_hilbert", "bap_mat")

    exclude: list[str] = []
    for idx, node in enumerate(model.graph.node):
        if node.op_type != "MatMul":
            continue
        is_dsp = False
        for inp in node.input:
            if any(h in inp for h in dsp_name_hints):
                is_dsp = True
                break
            if inp in init_shapes and init_shapes[inp] in dsp_shapes:
                is_dsp = True
                break
        if is_dsp:
            if not node.name:
                node.name = f"dsp_matmul_{idx}"
            exclude.append(node.name)
    return sorted(set(exclude))


def find_vocoder_neural_matmul_nodes(
    model_or_path: onnx.ModelProto | str | Path,
    mid_dim: int = 240,
    voc_dim: int = 120,
    head_mid: int = 48,
    n_bins: int = 257,
) -> list[str]:
    """Find vocoder stem/pointwise/head MatMul nodes (excluded for int8_mm, quantized for int8_all)."""
    model = _load_model(model_or_path)
    init_shapes: dict[str, tuple[int, ...]] = {
        init.name: tuple(int(d) for d in init.dims) for init in model.graph.initializer
    }
    voc_shapes = {
        (375, voc_dim),
        (voc_dim, mid_dim),
        (mid_dim, voc_dim),
        (voc_dim, head_mid),
        (head_mid, n_bins * 3),
        (voc_dim, 1),
    }
    found: list[str] = []
    for idx, node in enumerate(model.graph.node):
        if node.op_type != "MatMul":
            continue
        if any(inp in init_shapes and init_shapes[inp] in voc_shapes for inp in node.input):
            if not node.name:
                node.name = f"voc_matmul_{idx}"
            found.append(node.name)
    return sorted(set(found))


def dedup_initializers(model: onnx.ModelProto) -> int:
    """Deduplicate identical constant initializers by SHA-256 of (data_type, dims, raw_bytes)."""
    graph = model.graph
    seen: dict[bytes, str] = {}
    remap: dict[str, str] = {}
    unique_inits = []
    dedup_count = 0

    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        h = hashlib.sha256()
        h.update(str(init.data_type).encode("ascii"))
        h.update(str(tuple(init.dims)).encode("ascii"))
        h.update(arr.tobytes())
        key = h.digest()
        if key in seen:
            remap[init.name] = seen[key]
            dedup_count += 1
        else:
            seen[key] = init.name
            unique_inits.append(init)

    if remap:
        del graph.initializer[:]
        graph.initializer.extend(unique_inits)
        for node in graph.node:
            for i, inp in enumerate(node.input):
                if inp in remap:
                    node.input[i] = remap[inp]
        for out in graph.output:
            if out.name in remap:
                out.name = remap[out.name]

    return dedup_count


def pack_large_fp32_inits_fp16(model: onnx.ModelProto, min_bytes: int = 16384) -> int:
    """Store large FP32 static tables as FP16 initializers followed by a Cast(FLOAT) node."""
    graph = model.graph
    packed = 0
    cast_nodes = []
    remap: dict[str, str] = {}
    new_inits = []

    for init in graph.initializer:
        if init.data_type == onnx.TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.nbytes >= min_bytes:
                f16_name = init.name + "_f16"
                new_init = numpy_helper.from_array(arr.astype(np.float16), name=f16_name)
                new_inits.append(new_init)
                cast_out = init.name + "_f32"
                cast_nodes.append(
                    onnx.helper.make_node(
                        "Cast",
                        inputs=[f16_name],
                        outputs=[cast_out],
                        to=onnx.TensorProto.FLOAT,
                        name=f"cast_{packed}",
                    )
                )
                remap[init.name] = cast_out
                packed += 1
                continue
        new_inits.append(init)

    if packed > 0:
        del graph.initializer[:]
        graph.initializer.extend(new_inits)
        for node in graph.node:
            for i, inp in enumerate(node.input):
                if inp in remap:
                    node.input[i] = remap[inp]
        existing = list(graph.node)
        del graph.node[:]
        graph.node.extend(cast_nodes)
        graph.node.extend(existing)

    return packed


def enforce_opset_hygiene(model: onnx.ModelProto, opset: int = 17) -> list[tuple[str, int]]:
    """Strip unused opset imports and ensure standard `ai.onnx` opset is present."""
    used_domains = {n.domain or "" for n in model.graph.node}
    kept_opsets = [op for op in model.opset_import if (op.domain or "") in used_domains]
    if not any((op.domain or "") == "" for op in kept_opsets):
        kept_opsets.insert(0, onnx.helper.make_opsetid("", int(opset)))
    del model.opset_import[:]
    model.opset_import.extend(kept_opsets)
    return [(o.domain or "ai.onnx", int(o.version)) for o in model.opset_import]


def strip_metadata_and_value_info(model: onnx.ModelProto) -> None:
    """Remove docstrings and intermediate value_info bloat from an ONNX model."""
    graph = model.graph
    model.doc_string = ""
    graph.doc_string = ""
    del graph.value_info[:]
    for node in graph.node:
        node.doc_string = ""
    for init in graph.initializer:
        init.doc_string = ""


def minify_onnx_names(model: onnx.ModelProto) -> None:
    """Minify internal tensor and node names using base-62 encoding while preserving graph I/O names."""
    graph = model.graph
    io_names = {i.name for i in graph.input} | {o.name for o in graph.output}
    name_map: dict[str, str] = {}
    counter = 0

    def short(name: str) -> str:
        nonlocal counter
        if not name or name in io_names:
            return name
        if name not in name_map:
            name_map[name] = "t" + base62_encode(counter)
            counter += 1
        return name_map[name]

    for init in graph.initializer:
        init.name = short(init.name)
    for idx, node in enumerate(graph.node):
        node.name = "n" + base62_encode(idx)
        for i, inp in enumerate(node.input):
            node.input[i] = short(inp)
        for i, out in enumerate(node.output):
            node.output[i] = short(out)


def optimize_onnx_graph(
    src_path: str | Path,
    dst_path: str | Path,
    run_ort_basic: bool = True,
    pack_fp16_tables: bool = False,
    minify_names: bool = True,
    opset: int = 17,
) -> dict:
    """Opt #4: Lossless graph surgery (ORT_ENABLE_BASIC + dedup + opset hygiene + strip + base-62 minify)."""
    src = Path(src_path)
    dst = Path(dst_path)
    work_path = src
    tmp_opt: Path | None = None

    if run_ort_basic:
        import onnxruntime as ort

        with tempfile.NamedTemporaryFile(suffix="_opt.onnx", delete=False) as tf:
            tmp_opt = Path(tf.name)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = str(tmp_opt)
        _ = ort.InferenceSession(str(src), sess_options=so, providers=["CPUExecutionProvider"])
        work_path = tmp_opt

    model = onnx.load(str(work_path))
    dedup_count = dedup_initializers(model)
    fp16_packed = pack_large_fp32_inits_fp16(model) if pack_fp16_tables else 0
    opsets = enforce_opset_hygiene(model, opset=opset)
    strip_metadata_and_value_info(model)
    if minify_names:
        minify_onnx_names(model)

    onnx.checker.check_model(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))

    if tmp_opt is not None and tmp_opt.exists():
        tmp_opt.unlink()

    return {
        "nodes": len(model.graph.node),
        "initializers": len(model.graph.initializer),
        "deduped": dedup_count,
        "fp16_packed": fp16_packed,
        "opsets": opsets,
        "conv_integer_count": count_conv_integer(model),
        "size_bytes": dst.stat().st_size,
    }


dedup_and_minify_onnx = optimize_onnx_graph

__all__ = [
    "base62_encode",
    "count_conv_integer",
    "find_fft_and_dsp_matmul_nodes",
    "find_vocoder_neural_matmul_nodes",
    "dedup_initializers",
    "pack_large_fp32_inits_fp16",
    "enforce_opset_hygiene",
    "strip_metadata_and_value_info",
    "minify_onnx_names",
    "optimize_onnx_graph",
    "dedup_and_minify_onnx",
]
