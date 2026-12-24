"""Evaluate an exported Chotu-TTS v0.4 ONNX model on held-out manifest rows.

Reports duration MAE, mcep L1, voiced log-F0 RMSE and mel similarity against the
ground-truth audio.

Usage:
    python scripts/eval_v04_onnx.py \
        --manifest /root/chotu_work_v04/feats_80hz/manifest_with_feats.jsonl \
        --export-dir /root/chotu_tts_v04/export_v04 \
        --split dev --max-rows 30
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from chotu_tts.inference.onnx_v04 import ChotuV04OnnxSession  # noqa: E402
from training.eval import mel_similarity  # noqa: E402


def _load_npz(path: str) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate a v0.4 ONNX export.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--split", default="dev", help="Row split to evaluate ('' = all rows)")
    ap.add_argument("--max-rows", type=int, default=30)
    ap.add_argument("--out", default=None, help="Optional JSON report path")
    args = ap.parse_args()

    rows = [
        json.loads(line)
        for line in Path(args.manifest).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.split:
        selected = [r for r in rows if r.get("split") == args.split]
        if selected:
            rows = selected
        else:
            print(f"WARNING: no rows with split={args.split!r}; evaluating all rows", flush=True)
    rows = rows[: args.max_rows]
    if not rows:
        raise SystemExit(f"No rows selected from {args.manifest} (split={args.split!r})")

    session = ChotuV04OnnxSession(args.export_dir)
    results: list[dict[str, float]] = []
    for row in rows:
        feats = _load_npz(row["feat_path"])
        ids = feats["ids"].astype(np.int64)
        stress = feats.get("stress")
        tone = feats.get("tone")
        spk = int(feats.get("spk_id", row.get("spk_id") or 0))

        out = session.synthesize_features(ids, stress=stress, tone=tone, voice=spk)
        durs_pred = out["durs"].astype(np.float64)
        durs_gt = feats["durs"].astype(np.float64)
        n = min(durs_pred.shape[0], durs_gt.shape[0])
        dur_mae = float(np.mean(np.abs(durs_pred[:n] - durs_gt[:n])))

        mcep_pred = out["mcep"][0]
        mcep_gt = feats["mcep"]
        t = min(mcep_pred.shape[0], mcep_gt.shape[0])
        mcep_l1 = float(np.mean(np.abs(mcep_pred[:t] - mcep_gt[:t])))

        lf0_pred = out["lf0"][0]
        lf0_gt = feats["log_f0"]
        voi_gt = feats["voicing"]
        t = min(lf0_pred.shape[0], lf0_gt.shape[0], voi_gt.shape[0])
        voiced = voi_gt[:t] > 0.5
        f0_rmse = (
            float(np.sqrt(np.mean((lf0_pred[:t][voiced] - lf0_gt[:t][voiced]) ** 2)))
            if voiced.any()
            else float("nan")
        )

        wav, sr = session.synthesize(ids, stress=stress, tone=tone, voice=spk)
        gt_wav, gt_sr = sf.read(row["wav"], dtype="float32")
        if gt_sr != sr:
            raise ValueError(f"{row['wav']}: sample rate {gt_sr} != {sr}")
        mel_sim = float(
            mel_similarity(
                torch.from_numpy(wav).unsqueeze(0),
                torch.from_numpy(gt_wav).unsqueeze(0),
            )
        )

        rec = {
            "dur_mae": dur_mae,
            "mcep_l1": mcep_l1,
            "f0_rmse": f0_rmse,
            "mel_sim": mel_sim,
            "pred_sec": round(len(wav) / sr, 3),
            "gt_sec": round(len(gt_wav) / gt_sr, 3),
        }
        results.append(rec)
        print(
            f"{row.get('lang', '?'):>5} dur_mae={dur_mae:6.3f} mcep_l1={mcep_l1:6.3f} "
            f"f0_rmse={f0_rmse:6.3f} mel_sim={mel_sim:6.3f} "
            f"pred={rec['pred_sec']:5.2f}s gt={rec['gt_sec']:5.2f}s",
            flush=True,
        )

    summary = {
        key: float(np.nanmean([r[key] for r in results]))
        for key in ("dur_mae", "mcep_l1", "f0_rmse", "mel_sim")
    }
    summary["n_rows"] = len(results)
    print("\nSUMMARY:", json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
