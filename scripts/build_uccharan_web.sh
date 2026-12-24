#!/usr/bin/env bash
# Compile uccharan for the web with Vietnamese and English only (Greek letters are read by name).
# Output: out/uccharan_web/{uccharan_wasm.js,uccharan_wasm_bg.wasm}, picked up by build_web.sh.
# Needs git, cargo with the wasm32-unknown-unknown target, and binaryen's wasm-opt.
# Check a new build with scripts/compare_web_g2p.mjs before shipping it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$PWD"; VERSION=1.2.2; BINDGEN=0.2.130
B="${BUILD_DIR:-$HOME/.cache/chotu-uccharan-build}"; SRC="$B/vi-en-$VERSION"; export CARGO_TARGET_DIR="$B/target"
mkdir -p "$B" out/uccharan_web
[ -d "$SRC" ] || git clone -q --depth 1 -b "v$VERSION" https://github.com/cB-Sigma/uccharan.git "$SRC"
git -C "$SRC" checkout -q -- . && git -C "$SRC" apply "$ROOT/web/uccharan_vi_en.patch"
[ -x "$B/tools/bin/wasm-bindgen" ] || cargo install -q wasm-bindgen-cli --version $BINDGEN --locked --root "$B/tools"
(cd "$SRC" && RUSTFLAGS=-Awarnings cargo build -q --profile wasm-release --target wasm32-unknown-unknown -p uccharan-wasm \
  --config profile.wasm-release.strip=false) # wasm-bindgen reads the feature section that strip removes
"$B/tools/bin/wasm-bindgen" --target web --out-dir "$B/pkg" --out-name uccharan_wasm --omit-default-module-path \
  "$CARGO_TARGET_DIR/wasm32-unknown-unknown/wasm-release/uccharan_wasm.wasm"
wasm-opt -Oz --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals \
  --enable-reference-types --enable-multivalue --strip-debug --strip-producers \
  "$B/pkg/uccharan_wasm_bg.wasm" -o out/uccharan_web/uccharan_wasm_bg.wasm
cp "$B/pkg/uccharan_wasm.js" out/uccharan_web/
ls -l out/uccharan_web
