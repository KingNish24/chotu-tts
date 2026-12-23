#!/usr/bin/env bash
# Assemble the static web tester into out/web from an ONNX export directory.
# Usage: scripts/build_web.sh runs/vi/export [chotu_v0_3_stream_int8.onnx]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
EXPORT="${1:?export directory}"; MODEL="${2:-chotu_v0_3_stream_int8.onnx}"; OUT=out/web; NPM=out/web_npm
ORT=1.31.1; UCC=1.2.2
if [ ! -d $NPM/node_modules/onnxruntime-web ]; then
  mkdir -p $NPM && (cd $NPM && npm init -y >/dev/null && npm install --silent --ignore-scripts onnxruntime-web@$ORT uccharan@$UCC)
fi
rm -rf $OUT; mkdir -p $OUT/model/voices $OUT/vendor/ort $OUT/vendor/uccharan/{dist,data}
cp web/*.html web/*.js $OUT/
D=$NPM/node_modules/onnxruntime-web/dist
cp $D/ort.wasm.min.mjs $D/ort-wasm-simd-threaded.{mjs,wasm} $OUT/vendor/ort/
[ -z "${WEBGPU:-}" ] || cp $D/ort.webgpu.min.mjs $D/ort-wasm-simd-threaded.*.{mjs,wasm} $OUT/vendor/ort/
U=$NPM/node_modules/uccharan
cp $U/{index.js,packs.js,LICENSE,NOTICE} $OUT/vendor/uccharan/
cp $U/dist/uccharan_wasm.js $U/dist/uccharan_wasm_bg.wasm $OUT/vendor/uccharan/dist/
cp $U/data/{en-us,en-gb,kokoro-en-us}.ucd $OUT/vendor/uccharan/data/
cp "$EXPORT/$MODEL" $OUT/model/model.onnx; cp "$EXPORT/vocab.json" $OUT/model/
python3 - "$EXPORT/voices" $OUT/model <<'PY'
import json, shutil, sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
LABELS = {"vn_trucly": "Trúc Ly (nữ, Bắc)", "vn_minhquan": "Minh Quân (nam, Bắc)",
          "vs_thuydung": "Thùy Dung (nữ, Nam)", "vs_adam": "Adam (nam, Nam)", "vn_clone": "Giọng Hà Nội"}
bins = sorted(src.glob("v[ns]_*.bin"))
if not bins:  # four-voice checkpoints without names: rows are in training order
    bins = [f for f in (src / f"voice_{i}.bin" for i in range(4)) if f.exists()]
assert bins, f"no Vietnamese voices in {src}"
voices = []
for i, f in enumerate(bins):
    vid = f.stem if f.stem in LABELS else list(LABELS)[i]
    shutil.copy(f, out / "voices" / f"{vid}.bin")
    voices.append({"id": vid, "label": LABELS[vid]})
(out / "voices.json").write_text(json.dumps(voices, ensure_ascii=False))
PY
echo '{"type":"module"}' > $OUT/package.json  # lets node run the phonemizer check
cp LICENSE $OUT/; cp web/THIRD_PARTY.txt $OUT/
touch $OUT/.nojekyll
du -sh $OUT | cut -f1
