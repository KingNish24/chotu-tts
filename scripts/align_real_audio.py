"""Forced-align audio with the CTC aligner and gate low-confidence outputs.

Reads rows with ``wav`` plus ``base_ipa`` (or ``text`` + ``lang``), runs the
trained aligner, converts the Viterbi path into one duration per IPA char and
rejects utterances that fail confidence / duration-ratio / per-phoneme gates.

Usage::

    python scripts/align_real_audio.py --checkpoint .local/aligner_real1/aligner_latest.pt \
        --labels .local/real_labels/lj.jsonl --out .local/gated/lj_alignment.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.aligner import ConformerCTCModel, LogMel, align_with_confidence, load_wav, min_ctc_length


def load_model(checkpoint: str, device: torch.device):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["model_config"])
    cfg.setdefault("subsample", 4)
    cfg.setdefault("n_mels", 80)
    cfg.setdefault("kernel_size", 15)
    charset = ckpt["charset"]
    model = ConformerCTCModel(**cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, charset, cfg


def attribute_blanks(path: list[int], mode: str) -> list[int]:
    """Attribute blank runs between emitted phones to a neighbouring phone."""
    idx = [i for i, t in enumerate(path) if t >= 0]
    if not idx:
        return []
    seg = path[idx[0] : idx[-1] + 1]
    durs: dict[int, float] = {}
    pending, prev = 0, None
    for t in seg:
        if t < 0:
            pending += 1
            continue
        durs.setdefault(t, 0.0)
        if prev is not None and pending:
            if mode == "prev":
                durs[prev] += pending
            elif mode == "next":
                durs[t] += pending
            else:
                durs[prev] += pending / 2
                durs[t] += pending / 2
        durs[t] += 1
        prev, pending = t, 0
    return [int(durs[i]) for i in range(max(durs) + 1)]


def _align_side_channel(raw, base_len: int, kept_indices: list[int]) -> list[int] | None:
    if raw is None:
        return None
    vals = [int(v) for v in raw]
    n_out = len(kept_indices)
    if len(vals) == base_len:
        return [vals[i] for i in kept_indices]
    if len(vals) == n_out:
        return vals
    if len(vals) > n_out:
        return vals[:n_out]
    return vals + [0] * (n_out - len(vals))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--vocab-json",
        default=str(Path(__file__).resolve().parents[1] / "data" / "vocab_v04.json"),
    )
    ap.add_argument("--sample-rate", type=int, default=16000)
    ap.add_argument("--min-confidence", type=float, default=0.5)
    ap.add_argument("--min-target-confidence", type=float, default=0.0)
    ap.add_argument("--max-frame-ratio", type=float, default=2.0)
    ap.add_argument("--min-frames", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=80)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--blank-to-phone",
        choices=["none", "prev", "next", "split"],
        default="none",
        help="Attribute blank runs to a neighbouring phoneme when computing durations.",
    )
    ap.add_argument("--limit", type=int, default=0, help="Only process the first N rows (0 = all)")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model, charset, cfg = load_model(args.checkpoint, device)
    char_to_id = {c: i + 1 for i, c in enumerate(charset)}
    vocab = json.loads(Path(args.vocab_json).read_text(encoding="utf-8"))
    mel = LogMel(sample_rate=args.sample_rate, n_mels=cfg["n_mels"]).to(device)

    rows = [
        json.loads(line)
        for line in Path(args.labels).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows = rows[: args.limit]

    out = []
    reasons_count: dict[str, int] = {}
    accepted = 0
    with torch.inference_mode():
        for row in rows:
            base_ipa = row.get("base_ipa") or ""
            kept_indices = [i for i, c in enumerate(base_ipa) if c in char_to_id and c in vocab]
            target_chars = [base_ipa[i] for i in kept_indices]
            wav_path = row.get("wav")
            if not target_chars or not wav_path or not Path(wav_path).exists():
                continue
            wav = torch.from_numpy(load_wav(wav_path, args.sample_rate)).unsqueeze(0).to(device)
            feats = mel(wav)
            lengths = torch.tensor([feats.shape[1]], device=device)
            logits, out_len = model(feats, lengths)
            log_probs = logits[0, : int(out_len[0])].log_softmax(-1).cpu()
            target_ids = [char_to_id[c] for c in target_chars]
            vocab_ids = [int(vocab[c]) for c in target_chars]
            targets = torch.tensor(target_ids, dtype=torch.long)

            if log_probs.shape[0] < min_ctc_length(target_ids):
                reasons = ["too_short"]
                res = None
            else:
                res = align_with_confidence(log_probs, targets)
                if args.blank_to_phone != "none":
                    attributed = attribute_blanks(
                        res["path"].tolist(), args.blank_to_phone
                    )
                    s_len = len(target_ids)
                    attributed = (attributed + [0] * s_len)[:s_len]
                    res["durations"] = torch.tensor(attributed, dtype=torch.long)
                # Aligner frames are at (sample_rate / hop) / subsample Hz,
                # e.g. 25 Hz; convert to the 80 Hz training grid by scaling
                # cumulative boundaries (no rounding drift).
                fps = args.sample_rate / mel.hop / model.subsample
                scale = 80.0 / fps
                bounds = torch.cumsum(res["durations"], 0)
                starts = bounds - res["durations"]
                durs80 = torch.tensor(
                    [
                        int(round(float(b) * scale)) - int(round(float(a) * scale))
                        for a, b in zip(starts, bounds)
                    ]
                )
                res["durations_80"] = durs80
                total = int(durs80.sum())
                audio_frames = int(round(wav.shape[1] / args.sample_rate * 80))
                ratio = total / max(audio_frames, 1)
                reasons = []
                if res["confidence"] < args.min_confidence:
                    reasons.append("low_confidence")
                if not (1.0 / args.max_frame_ratio <= ratio <= args.max_frame_ratio):
                    reasons.append("frame_ratio")
                if int(durs80.min()) < args.min_frames:
                    reasons.append("zero_duration")
                if int(durs80.max()) > args.max_frames:
                    reasons.append("long_duration")
                if args.min_target_confidence > 0 and min(res["per_target_confidence"]) < args.min_target_confidence:
                    reasons.append("low_target_confidence")

            for r in reasons:
                reasons_count[r] = reasons_count.get(r, 0) + 1
            ok = not reasons
            accepted += ok
            entry = {
                "id": row.get("id"),
                "lang": row.get("lang"),
                "wav": wav_path,
                "phonemes": target_chars,
                "ids": vocab_ids,
                "accept": ok,
                "reasons": reasons,
            }
            raw_stress = row.get("stress_ids")
            if raw_stress is None:
                raw_stress = row.get("stress")
            stress = _align_side_channel(raw_stress, len(base_ipa), kept_indices)
            if stress is not None:
                entry["stress"] = stress
            raw_tone = row.get("tone_ids")
            if raw_tone is None:
                raw_tone = row.get("tone")
            tone = _align_side_channel(raw_tone, len(base_ipa), kept_indices)
            if tone is not None:
                entry["tone"] = tone
            if row.get("spk_id") is not None:
                entry["spk_id"] = int(row["spk_id"])
            if res is not None:
                entry.update(
                    {
                        "durs_frames": [int(d) for d in res["durations_80"]],
                        "total_frames": int(res["durations_80"].sum()),
                        "audio_frames": audio_frames,
                        "frame_ratio": round(ratio, 4),
                        "confidence": round(res["confidence"], 4),
                    }
                )
            out.append(entry)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out) + ("\n" if out else ""),
        encoding="utf-8",
    )
    print(f"aligned {len(out)} rows, accepted {accepted} ({accepted / max(len(out), 1):.1%})")
    if reasons_count:
        print("rejections:", reasons_count)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
