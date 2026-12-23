#!/usr/bin/env bash
# Fine-tune the Vietnamese base to one voice: align -> features -> 3 stages with early stop.
# DATA holds text.jsonl and wavs/ (data/generate_vieneu_dataset.py --ref-audio ...).
# Override: DATA, OUT_DIR, BASE, VOICE, DEVICE, S1, S2, S3, ASR_PY (python with Whisper), FROM, UNTIL (align|feats|s1|s2|s3).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
PY="${PY:-.venv/bin/python}"; DATA="${DATA:-out/vi/clone}"; OUT_DIR="${OUT_DIR:-runs/vi/clone}"
BASE="${BASE:-runs/vi/main/s2/checkpoints/v03_s2_latest.pt}"; VOICE="${VOICE:-vn_clone}"; DEVICE="${DEVICE:-mps}"
VOCAB="${VOCAB:-out/vi/vocab.json}"; S1="${S1:-500}"; S2="${S2:-2000}"; S3="${S3:-2000}"; FROM="${FROM:-align}"; UNTIL="${UNTIL:-s3}"
M="$DATA/feats/manifest_with_feats.jsonl"; mkdir -p "$OUT_DIR"; started=0
for step in align feats s1 s2 s3; do
  [ "$step" = "$FROM" ] && started=1
  [ "$started" = 1 ] || continue
  echo "=== $(date '+%H:%M:%S') $step"
  case $step in
    align) "$PY" data/align_phonemes.py --text "$DATA/text.jsonl" --wavs "$DATA/wavs" --vocab "$VOCAB" --out "$DATA/manifest.jsonl" --speakers "$VOICE" --drop-worst 0.04 --device "$DEVICE" ;;
    feats) "$PY" data/extract_features.py --manifest "$DATA/manifest.jsonl" --out-dir "$DATA/feats" --vocab "$VOCAB" --workers 6 2>/dev/null ;;
    s1) "$PY" training/single_voice.py --ckpt "$BASE" --out "$OUT_DIR/init.pt"
        "$PY" training/train.py --stage 1 --manifest "$M" --out-dir "$OUT_DIR/s1" --resume "$OUT_DIR/init.pt" --device "$DEVICE" \
          --steps "$S1" --batch-size 32 --lr 2e-4 --warmup-steps 50 --val-every 500 --save-every 1000 --log-every 100 ;;
    s2) "$PY" training/train.py --stage 2 --manifest "$M" --out-dir "$OUT_DIR/s2" --resume "$OUT_DIR/s1/checkpoints/v03_s1_latest.pt" --device "$DEVICE" \
          --steps "$((S1 + S2))" --batch-size 32 --crop-frames 256 --lr 3e-4 --warmup-steps 100 --w-latent 0 --val-every 1000 --save-every 2000 --log-every 200 ;;
    s3) "$PY" training/calibrate_pace.py --ckpt "$OUT_DIR/s2/checkpoints/v03_s2_latest.pt" --manifest "$M" \
          --vocoder runs/vi/init/vocoder.pt --voices "$VOICE" --out "$OUT_DIR/paced.pt"
        [ -z "${ASR_PY:-}" ] || "$PY" scripts/watch_vietnamese.py --run "$OUT_DIR/s3" --vocab "$VOCAB" --voices "$VOICE" --asr-python "$ASR_PY" &
        # Adversarial training of the predictor wrecked intelligibility here (4.6% -> 26% syllable
        # error), so the predictor stays frozen and only the vocoder is trained.
        "$PY" training/train_vocoder.py --manifest "$M" --out-dir "$OUT_DIR/s3" --init-predictor "$OUT_DIR/paced.pt" \
          --init-ckpt runs/vi/init/vocoder.pt --device "$DEVICE" --steps "$S3" --freeze-predictor --no-init-voice-table --batch-size 8 --crop-frames 128 --disc-size fast --lr-g 1e-4 --lr-d 1e-4 --lr-voc-mult 1.0 \
          --warmup-steps 200 --eval-every 500 --save-every 500 --log-every 50 || echo "[stage 3 ended early]"
        wait ;;
  esac
  [ "$step" = "$UNTIL" ] && break
done
echo "=== $(date '+%H:%M:%S') done"
