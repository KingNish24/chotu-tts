// Cross-platform replacement for ../native/wasm/build.ps1 (same em++ flags).
// Builds two variants: base SIMD128 (universal) and relaxed-SIMD (FMA where
// supported; JS falls back to base when instantiation fails).
// Prereq: emsdk activated so `em++` is on PATH. Output: js/wasm/ (gitignored),
// plus js/src/engine.js copied verbatim from native/wasm/chotu_wasm.js.
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const jsDir = join(dirname(fileURLToPath(import.meta.url)), "..");
const repoDir = join(jsDir, "..");
const outDir = join(jsDir, "wasm");
mkdirSync(join(outDir, "relaxed"), { recursive: true });

const exportsList =
  '["_ctts_alloc","_ctts_free","_ctts_last_error","_ctts_load_model","_ctts_load_voice","_ctts_set_windows","_ctts_synthesize","_ctts_stream_init","_ctts_stream_step","_ctts_get_audio_ptr","_ctts_get_audio_len","_ctts_sample_rate"]';

function build(out, extra) {
  execFileSync(
    "em++",
    [
      "-std=c++20", "-O3", "-msimd128", ...extra, "-ffast-math", "-fno-exceptions", "-fno-rtti",
      "-I" + join(repoDir, "native"),
      join(repoDir, "native/ctts_engine.cpp"),
      join(repoDir, "native/ctts_capi.cpp"),
      "-sMODULARIZE=1", "-sEXPORT_ES6=1", "-sEXPORT_NAME=createChotuModule",
      "-sENVIRONMENT=web,node",
      "-sALLOW_MEMORY_GROWTH=1", "-sINITIAL_MEMORY=16777216",
      `-sEXPORTED_FUNCTIONS=${exportsList}`,
      '-sEXPORTED_RUNTIME_METHODS=["HEAPU8","HEAP32","HEAPF32","UTF8ToString"]',
      "-o", out,
    ],
    { stdio: "inherit", shell: process.platform === "win32" },
  );
}

build(join(outDir, "chotu_tts.mjs"), []);
build(join(outDir, "relaxed/chotu_tts.mjs"), ["-mrelaxed-simd"]);

copyFileSync(join(repoDir, "native/wasm/chotu_wasm.js"), join(jsDir, "src/engine.js"));
console.log("built wasm/chotu_tts.mjs + wasm/relaxed/chotu_tts.mjs + src/engine.js");
