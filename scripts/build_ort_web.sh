#!/usr/bin/env bash
# Compile an ONNX Runtime for the web that holds only the kernels this model uses.
# Output: out/ort_web/{ort-wasm-simd-threaded.mjs,ort-wasm-simd-threaded.wasm}
# Needs git, cmake, ninja and python3 with flatbuffers. Set BUILD_DIR to move the ~5 GB build tree.
# Usage: scripts/build_ort_web.sh MODEL.onnx
#   PY          project python with onnx + onnxruntime (converts the model)
#   BUILD_PY    python with flatbuffers (runs ONNX Runtime's build.py)
#   CONFIG      Release (default, fast) or MinSizeRel (smaller, slower)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$PWD"; MODEL="${1:?model.onnx}"; VERSION=1.31.1; CONFIG="${CONFIG:-Release}"
B="${BUILD_DIR:-$HOME/.cache/chotu-ort-build}"; PY="${PY:-$ROOT/.venv/bin/python}"; BUILD_PY="${BUILD_PY:-python3}"
[ -d "$B/ort" ] || git clone -q --depth 1 -b "v$VERSION" --recurse-submodules --shallow-submodules https://github.com/microsoft/onnxruntime.git "$B/ort"

rm -rf "$B/model"; mkdir -p "$B/model" out/ort_web
cp "$MODEL" "$B/model/model.onnx"
"$PY" -m onnxruntime.tools.convert_onnx_models_to_ort "$B/model" --enable_type_reduction --optimization_style Fixed --target_platform arm
grep -v "^# - " "$B/model/required_operators_and_types.config" > web/ort_ops.config

cd "$B/ort"
"$BUILD_PY" tools/ci_build/build.py --build_dir "$B/build" --config "$CONFIG" --cmake_generator Ninja \
  --build_wasm --enable_wasm_simd --enable_wasm_threads --skip_tests --skip_submodule_sync \
  --minimal_build --disable_exceptions --disable_rtti --disable_ml_ops \
  --include_ops_by_config "$ROOT/web/ort_ops.config" --enable_reduced_operator_type_support \
  --target onnxruntime_webassembly --parallel "${JOBS:-6}"
cp "$B/build/$CONFIG"/ort-wasm-simd-threaded.{mjs,wasm} "$ROOT/out/ort_web/"
ls -l "$ROOT/out/ort_web"
