"""Extract 80 Hz acoustic features for Chotu-TTS v0.3 training data.

Input:  manifest.jsonl from build_manifest.py (rows with text, audio_path, voice,
        and optionally durations from Kokoro alignment).
Output: <out-dir>/feats/<id>.npz  +  <out-dir>/manifest_with_feats.jsonl

Each npz matches the training contract (see training/README.md):
    ids int64 [P], spk_id int, durs int64 [P],
    mcep f32 [T,48], bap f32 [T,5], log_f0 f32 [T], voicing f32 [T], energy f32 [T]

Usage:
    python data/extract_features.py --manifest out/manifest.jsonl --out-dir out/feats
    python data/extract_features.py --manifest out/manifest.jsonl --out-dir out/feats --workers 4 --resume
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from features import FS, HOP_80HZ, compute_log_energy_80hz, extract_80hz_features, n_frames_80hz

VOICES = [
    "af_heart", "af_bella", "af_nicole", "am_adam",
    "am_fenrir", "am_michael", "bf_emma", "bm_lewis",
]

# Vietnamese checkpoints have their own voice table (see training/init_vietnamese.py).
VI_VOICES = ["vn_trucly", "vn_minhquan", "vs_thuydung", "vs_adam"]

_WORKER_VOCAB: Path | None = None
_WORKER_FEATS_DIR: Path | None = None
_WORKER_COMPRESS: bool = False


def _read_wav(path: str | Path) -> np.ndarray:
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != FS:
        raise ValueError(f"{path}: sample rate {sr} != {FS}")
    return np.asarray(wav, dtype=np.float32)


def _durations_to_frames(row: dict, t80: int, n_ids: int) -> np.ndarray:
    """Convert Kokoro durations to 80 Hz integer frames summing to t80.

    Prefers `pred_dur` (raw per-phoneme durations in 600-sample / 25 ms
    frames, exact model timing) over word-level `durations` (start/end seconds).
    """
    pred_dur = row.get("pred_dur") or []
    if pred_dur:
        secs = [max(float(v), 1.0) * 0.025 for v in pred_dur]
    else:
        durs = row.get("durations") or []
        secs = [float(d["dur"]) for d in durs if isinstance(d, dict) and d.get("dur") is not None]
    if len(secs) == 0:
        # Uniform split fallback.
        base = np.full(n_ids, t80 // max(n_ids, 1), dtype=np.int64)
        base[: t80 - int(base.sum())] += 1
        return base
    if len(secs) != n_ids:
        # Align by resampling the duration list to the id count.
        secs = np.interp(
            np.linspace(0, len(secs) - 1, n_ids), np.arange(len(secs)), secs
        ).tolist()
    if n_ids > t80:
        raise ValueError(f"More phoneme ids ({n_ids}) than 80 Hz frames ({t80}).")
    frames = np.maximum(1, np.round(np.asarray(secs) * 80.0).astype(np.int64))
    # Reconcile to the actual audio length (duration sources may be approximate).
    if int(frames.sum()) != t80:
        frames = np.maximum(1, np.round(frames * (t80 / max(int(frames.sum()), 1))).astype(np.int64))
    diff = t80 - int(frames.sum())
    # Distribute rounding drift on the longest segments.
    order = np.argsort(frames)[::-1]
    i = 0
    while diff != 0 and len(order):
        idx = order[i % len(order)]
        if diff > 0:
            frames[idx] += 1
            diff -= 1
        elif frames[idx] > 1:
            frames[idx] -= 1
            diff += 1
        i += 1
        if i > 10 * len(order):
            break
    return frames


def _save_npz(path: Path, compress: bool, **arrays) -> None:
    if compress:
        np.savez_compressed(path, **arrays)
    else:
        np.savez(path, **arrays)


def _worker_init(vocab_path: str, feats_dir: str, compress: bool) -> None:
    global _WORKER_VOCAB, _WORKER_FEATS_DIR, _WORKER_COMPRESS
    _WORKER_VOCAB = Path(vocab_path)
    _WORKER_FEATS_DIR = Path(feats_dir)
    _WORKER_COMPRESS = compress


def _extract_one(task: tuple[int, dict, bool, float | None, float | None]) -> tuple[int, dict, np.ndarray | None]:
    """Extract one clip. Returns (index, output_record, raw_log_energy_or_None)."""
    idx, row, resume, e_mean, e_std = task
    from chotu_tts.cli.textnorm import text_to_phoneme_ids

    assert _WORKER_VOCAB is not None and _WORKER_FEATS_DIR is not None
    clip_id = row.get("id", "clip")
    voice = row.get("voice") or "af_bella"
    # Any other vn_*/vs_* voice is a single-voice dataset, so it is speaker 0.
    voices = VI_VOICES if voice.startswith(("vn_", "vs_")) else VOICES
    spk_id = voices.index(voice) if voice in voices else 0
    final_path = _WORKER_FEATS_DIR / f"{clip_id}.npz"
    raw_path = _WORKER_FEATS_DIR / f"{clip_id}.raw.npz"

    # Resume with already-finalized clip (requires known energy_norm).
    if resume and e_mean is not None and e_std is not None and final_path.exists():
        with np.load(final_path) as d:
            t80 = int(d["mcep"].shape[0])
        rec = dict(row)
        rec["feat_path"] = str(final_path)
        rec["spk_id"] = spk_id
        rec["n_frames"] = t80
        return idx, rec, None

    # Resume from an interrupted pass-1 clip (raw features already extracted).
    if resume and e_mean is None and raw_path.exists():
        with np.load(raw_path) as d:
            le = np.asarray(d["energy"], dtype=np.float32)
            t80 = int(d["mcep"].shape[0])
        rec = dict(row)
        rec["feat_path"] = str(final_path)
        rec["spk_id"] = spk_id
        rec["n_frames"] = t80
        return idx, rec, le

    wav = _read_wav(row["audio_path"])
    t80 = n_frames_80hz(len(wav))
    if row.get("ids") and row.get("frames"):
        # Exact alignment from align_phonemes.py: whole 80 Hz frames per id.
        ids = np.asarray(row["ids"], dtype=np.int64)
        durs = np.asarray(row["frames"], dtype=np.int64)
    else:
        ids = np.asarray(text_to_phoneme_ids(row["text"], _WORKER_VOCAB, voice), dtype=np.int64)
        durs = _durations_to_frames(row, t80, len(ids))
    if int(durs.sum()) != t80:
        raise ValueError(f"{clip_id}: durations sum {int(durs.sum())} != frames {t80}")

    le = compute_log_energy_80hz(wav, t80)
    feats = extract_80hz_features(wav, t80)
    for name, arr in (
        ("mcep", feats["mcep"]),
        ("bap", feats["bap"]),
        ("log_f0", feats["log_f0"]),
        ("voicing", feats["voicing"]),
        ("energy", le),
    ):
        if arr.shape[0] != t80:
            raise ValueError(f"{clip_id}: {name} len {arr.shape[0]} != {t80}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{clip_id}: {name} has NaN/Inf")

    rec = dict(row)
    rec["feat_path"] = str(final_path)
    rec["spk_id"] = spk_id
    rec["n_frames"] = t80

    if e_mean is not None and e_std is not None:
        energy = ((le - e_mean) / e_std).astype(np.float32)
        _save_npz(
            final_path,
            _WORKER_COMPRESS,
            ids=ids,
            spk_id=np.int64(spk_id),
            durs=durs,
            mcep=feats["mcep"],
            bap=feats["bap"],
            log_f0=feats["log_f0"],
            voicing=feats["voicing"],
            energy=energy,
        )
        return idx, rec, None

    _save_npz(
        raw_path,
        False,
        ids=ids,
        spk_id=np.int64(spk_id),
        durs=durs,
        mcep=feats["mcep"],
        bap=feats["bap"],
        log_f0=feats["log_f0"],
        voicing=feats["voicing"],
        energy=le.astype(np.float32),
    )
    return idx, rec, le.astype(np.float32)


def _finalize_one(task: tuple[str, float, float]) -> None:
    feat_path_str, e_mean, e_std = task
    assert _WORKER_COMPRESS is not None
    final_path = Path(feat_path_str)
    raw_path = final_path.with_name(final_path.stem + ".raw.npz")
    if not raw_path.exists():
        return
    with np.load(raw_path) as d:
        arrays = {k: d[k] for k in d.files}
    arrays["energy"] = ((arrays["energy"] - e_mean) / e_std).astype(np.float32)
    _save_npz(final_path, _WORKER_COMPRESS, **arrays)
    raw_path.unlink(missing_ok=True)


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def _make_pbar(total: int, desc: str):
    try:
        from tqdm import tqdm

        return tqdm(total=total, desc=desc, unit="clip")
    except Exception:  # pragma: no cover - fallback if tqdm is missing
        return None


def main(argv: list[str] | None = None) -> int:
    default_workers = max(1, min(os.cpu_count() or 1, 8))
    ap = argparse.ArgumentParser(description="Extract 80 Hz features from a v0.3 manifest")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vocab", default=None, help="vocab.json (defaults to chotu_tts.cli.config v0.3)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=default_workers, help="Number of worker processes")
    ap.add_argument("--compress", action="store_true", help="Use np.savez_compressed (smaller files, slower)")
    ap.add_argument("--resume", action="store_true", help="Skip clips that already have extracted .npz files")
    args = ap.parse_args(argv)

    from chotu_tts.cli.hub import get_vocab_path

    manifest = Path(args.manifest)
    out_dir = Path(args.out_dir)
    feats_dir = out_dir / "feats"
    feats_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "features_meta.json"

    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit(f"Empty manifest: {manifest}")

    # Paths in the manifest are relative to the manifest's directory (the
    # pipeline output dir), not to the current working directory.
    manifest_dir = manifest.resolve().parent
    valid_rows: list[dict] = []
    skipped = 0
    for row in rows:
        audio_path = row.get("audio_path")
        if not audio_path:
            skipped += 1
            continue
        p = Path(audio_path)
        if not p.is_absolute():
            row["audio_path"] = str(manifest_dir / p)
        valid_rows.append(row)

    if not valid_rows:
        raise SystemExit(
            f"No rows with audio in {manifest} (all {skipped} rows were skipped). "
            "Run the pipeline without --dry-run first."
        )

    e_mean: float | None = None
    e_std: float | None = None
    if args.resume and meta_path.exists():
        meta_old = json.loads(meta_path.read_text(encoding="utf-8"))
        en = meta_old.get("energy_norm") or {}
        if "mean" in en and "std" in en:
            e_mean = float(en["mean"])
            e_std = float(en["std"])

    vocab_path = str(Path(args.vocab) if args.vocab else get_vocab_path())
    workers = max(1, int(args.workers))
    tasks = [(i, row, bool(args.resume), e_mean, e_std) for i, row in enumerate(valid_rows)]

    results: list[tuple[int, dict, np.ndarray | None]] = []
    out_rows: list[dict] = []
    with (
        ProcessPoolExecutor(
            max_workers=workers,
            initializer=_worker_init,
            initargs=(vocab_path, str(feats_dir), bool(args.compress)),
        )
        if workers > 1
        else _NullCtx()
    ) as ex:
        pbar = _make_pbar(len(tasks), "extract")
        try:
            if ex is None:
                _worker_init(vocab_path, str(feats_dir), bool(args.compress))
                for t in tasks:
                    results.append(_extract_one(t))
                    if pbar is not None:
                        pbar.update(1)
            else:
                for res in ex.map(_extract_one, tasks, chunksize=8):
                    results.append(res)
                    if pbar is not None:
                        pbar.update(1)
        finally:
            if pbar is not None:
                pbar.close()

        results.sort(key=lambda r: r[0])
        out_rows = [r[1] for r in results]

        if e_mean is None or e_std is None:
            energies = [r[2] for r in results if r[2] is not None]
            all_e = np.concatenate(energies).astype(np.float64)
            e_mean = float(all_e.mean())
            e_std = float(max(all_e.std(), 1e-4))

            fin_tasks = [(rec["feat_path"], e_mean, e_std) for rec in out_rows]
            pbar2 = _make_pbar(len(fin_tasks), "normalize")
            try:
                if ex is None:
                    for t in fin_tasks:
                        _finalize_one(t)
                        if pbar2 is not None:
                            pbar2.update(1)
                else:
                    for _ in ex.map(_finalize_one, fin_tasks, chunksize=16):
                        if pbar2 is not None:
                            pbar2.update(1)
            finally:
                if pbar2 is not None:
                    pbar2.close()

    out_manifest = out_dir / "manifest_with_feats.jsonl"
    out_manifest.write_text(
        "\n".join(json.dumps(r) for r in out_rows) + "\n", encoding="utf-8"
    )
    meta = {
        "energy_norm": {
            "mean": e_mean,
            "std": e_std,
            "formula": "z-scored log(rms(win=600, hop=300) + 1e-4)",
        },
        "n_clips": len(out_rows),
        "sample_rate": FS,
        "hop_samples": HOP_80HZ,
        "frame_rate_hz": 80,
        "compressed": bool(args.compress),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    msg = f"[done] {len(out_rows)} clips -> {out_manifest}"
    if skipped:
        msg += f" (skipped {skipped} dry-run rows)"
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
