# Build Chotu-TTS v0.3 WebAssembly module with Emscripten (single-threaded + Wasm SIMD128).
# Prereq: Activate emsdk (e.g., .\emsdk_env.ps1) so `emcc` is in PATH.

$ErrorActionPreference = "Stop"
$OutDir = "outputs/wasm"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$exports = '["_ctts_alloc","_ctts_free","_ctts_last_error","_ctts_load_model","_ctts_load_voice","_ctts_set_windows","_ctts_synthesize","_ctts_stream_init","_ctts_stream_step","_ctts_get_audio_ptr","_ctts_get_audio_len","_ctts_sample_rate"]'

$common = @("-std=c++20", "-O3", "-msimd128", "-ffast-math", "-fno-exceptions", "-fno-rtti",
  "-Inative", "native/ctts_engine.cpp", "native/ctts_capi.cpp",
  "-sMODULARIZE=1", "-sEXPORT_ES6=1", "-sEXPORT_NAME=createChotuModule",
  "-sENVIRONMENT=web,node",
  "-sALLOW_MEMORY_GROWTH=1", "-sINITIAL_MEMORY=16777216",
  "-sEXPORTED_FUNCTIONS=$exports",
  '-sEXPORTED_RUNTIME_METHODS=["HEAPU8","HEAP32","HEAPF32","UTF8ToString"]')

em++ @common -o "$OutDir/chotu_tts.mjs"
# Relaxed-SIMD variant (JS falls back to the base build where unsupported).
New-Item -ItemType Directory -Force -Path "$OutDir/relaxed" | Out-Null
em++ @common -mrelaxed-simd -o "$OutDir/relaxed/chotu_tts.mjs"

Get-Item "$OutDir/chotu_tts.mjs", "$OutDir/chotu_tts.wasm", "$OutDir/relaxed/chotu_tts.mjs", "$OutDir/relaxed/chotu_tts.wasm" | Select-Object Name, Length
