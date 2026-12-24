#!/usr/bin/env bash
# Vietnamese fine-tune of the released v0.3 model: align -> features -> 3 stages.
# Needs out/vi/text.jsonl, out/vi/wavs (see data/README.md, "Vietnamese").
# Override: DATA, OUT_DIR, DEVICE, S1, S2, S3 (step counts), FROM (align|feats|s1|s2|s3).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
PY="${PY:-.venv/bin/python}"; DATA="${DATA:-out/vi}"; OUT_DIR="${OUT_DIR:-runs/vi/main}"; DEVICE="${DEVICE:-mps}"
S1="${S1:-3000}"; S2="${S2:-16000}"; S3="${S3:-3000}"; FROM="${FROM:-align}"
INIT=runs/vi/init; M="$DATA/feats/manifest_with_feats.jsonl"
mkdir -p "$OUT_DIR"
order=(align feats s1 s2 s3); started=0
for step in "${order[@]}"; do
  [ "$step" = "$FROM" ] && started=1
  [ "$started" = 1 ] || continue
  echo "=== $(date '+%H:%M:%S') $step"
  case $step in
    align) "$PY" data/align_phonemes.py --text "$DATA/text.jsonl" --wavs "$DATA/wavs" --vocab "$DATA/vocab.json" --out "$DATA/manifest.jsonl" --device "$DEVICE" ;;
    feats) "$PY" data/extract_features.py --manifest "$DATA/manifest.jsonl" --out-dir "$DATA/feats" --vocab "$DATA/vocab.json" --workers 6 2>/dev/null ;;
    s1) [ -f $INIT/predictor.pt ] || "$PY" training/init_vietnamese.py --out-dir $INIT
        "$PY" training/train.py --stage 1 --manifest "$M" --out-dir "$OUT_DIR/s1" --resume $INIT/predictor.pt --device "$DEVICE" \
          --steps "$S1" --batch-size 32 --lr 5e-4 --warmup-steps 200 --val-every 500 --save-every 1000 --log-every 100 ;;
    s2) "$PY" training/train.py --stage 2 --manifest "$M" --out-dir "$OUT_DIR/s2" --resume "$OUT_DIR/s1/checkpoints/v03_s1_latest.pt" --device "$DEVICE" \
          --steps "$((S1 + S2))" --batch-size 32 --crop-frames 256 --lr 5e-4 --warmup-steps 200 --w-latent 0 --val-every 1000 --save-every 2000 --log-every 200 ;;
    s3) "$PY" training/calibrate_pace.py --ckpt "$OUT_DIR/s2/checkpoints/v03_s2_latest.pt" --manifest "$M" \
          --vocoder $INIT/vocoder.pt --voices vn_trucly,vn_minhquan,vs_thuydung,vs_adam --out "$OUT_DIR/paced.pt"
        "$PY" training/train_vocoder.py --manifest "$M" --out-dir "$OUT_DIR/s3" --init-predictor "$OUT_DIR/paced.pt" \
          --init-ckpt $INIT/vocoder.pt --device "$DEVICE" --steps "$S3" --freeze-predictor --no-init-voice-table --batch-size 8 --crop-frames 128 --disc-size fast --lr-g 1e-4 --lr-d 1e-4 --lr-voc-mult 1.0 \
          --warmup-steps 200 --eval-every 1000 --save-every 1000 --log-every 100 ;;
  esac
done
echo "=== $(date '+%H:%M:%S') done"
