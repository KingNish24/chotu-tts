"""Fast 1-Clip-Per-Speaker Multi-Accent Reference Extractor (`MushanW/GLOBE_V2` val + test).

Streams ONLY the 4 tiny `val` + `test` parquet shards of `MushanW/GLOBE_V2` via
`pyarrow` + `huggingface_hub`, keeping 1 clean 2.5-8.0s 16 kHz mono clip per unique
`speaker_id` across ALL accents present.

Outputs inside `--out-dir` (e.g. `/root/tiny_dsp_tts/data/globe_refs`):
  - `audio_16k.ogg.bin`  : flat concatenated 16 kHz mono OGG/Vorbis archive
  - `audio_offsets.npy`  : [N] int64 byte offsets into `audio_16k.ogg.bin`
  - `audio_lens.npy`     : [N] int64 byte lengths in `audio_16k.ogg.bin`
  - `pcm_lens_16k.npy`   : [N] int64 sample counts at 16 kHz
  - `ws_embs.npy`        : [N, 256] float32 L2-normalized WeSpeaker ResNet34-LM embeddings
  - `alkove_embs.npy`    : [N, 192] float32 L2-normalized Alkove Timbre embeddings
  - `lf0_means.npy`      : [N] float32 mean voiced log-F0 of each speaker clip
  - `split.npy`          : [N] int32 (0 = train, 2 = unseen_eval ~30 diverse-accent speakers)
  - `meta.json`          : speaker count, raw unique accents dict, unseen speaker indices
"""

from __future__ import annotations

import argparse
import collections
import ctypes
import gc
import io
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from chotu_tts.core.dsp import _estimate_f0_autocorr

GLOBE_REPO = "MushanW/GLOBE_V2"
GLOBE_VAL_TEST_SHARDS: tuple[str, ...] = (
    "data/val-00000-of-00002.parquet",
    "data/val-00001-of-00002.parquet",
    "data/test-00000-of-00002.parquet",
    "data/test-00001-of-00002.parquet",
)
WESPEAKER_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
WESPEAKER_FILE = "voxceleb_resnet34_LM.onnx"
SR_16K = 16000
WESPEAKER_DIM = 256
ALKOVE_DIM = 192


def configure_cpu_threads(num_threads: int = 2) -> None:
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(num_threads)
    if hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))[:num_threads]
        if allowed:
            try:
                os.sched_setaffinity(0, set(allowed))
            except OSError:
                pass
    try:
        import torch

        torch.set_num_threads(num_threads)
    except Exception:
        pass


def get_rss_mb() -> float:
    if resource is None:
        return 0.0
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def trim_memory() -> None:
    gc.collect()
    try:
        import pyarrow as pa

        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def decode_audio_16k(audio_bytes: bytes) -> np.ndarray | None:
    try:
        wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    except Exception:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    sr_i = int(sr)
    if sr_i <= 0:
        return None
    if sr_i != SR_16K:
        g = math.gcd(sr_i, SR_16K)
        wav = resample_poly(wav, SR_16K // g, sr_i // g).astype(np.float32)
    return np.asarray(wav, dtype=np.float32).ravel()


def encode_ogg_16k(pcm_16k: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, pcm_16k, SR_16K, format="OGG", subtype="VORBIS")
    return buf.getvalue()


def compute_mean_voiced_lf0_16k(pcm_16k: np.ndarray) -> float | None:
    """Compute mean voiced log-F0 from a 16 kHz mono waveform using autocorr F0."""
    x = np.asarray(pcm_16k, dtype=np.float32).ravel()
    n_fft = 1024
    hop = 400  # 25 ms (40 Hz)
    if len(x) < n_fft:
        return None
    t_len = 1 + (len(x) - n_fft) // hop
    if t_len < 5:
        return None
    stride = x.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(t_len, n_fft), strides=(hop * stride, stride)
    )
    win = np.hanning(n_fft).astype(np.float32)
    f0, voi = _estimate_f0_autocorr(frames * win[None, :], fs=SR_16K)
    vm = (voi > 0.5) & (f0 > 45.0)
    if int(vm.sum()) < 5:
        return None
    val = float(np.mean(np.log(np.clip(f0[vm], 50.0, 500.0))))
    return val if math.isfinite(val) else None


def ensure_wespeaker_onnx(out_dir: Path, wespeaker_onnx: Path | None = None) -> Path:
    from huggingface_hub import hf_hub_download

    out_dir.mkdir(parents=True, exist_ok=True)
    ws_dst = out_dir / WESPEAKER_FILE
    if ws_dst.is_file():
        return ws_dst
    if wespeaker_onnx is not None and wespeaker_onnx.is_file():
        try:
            ws_dst.symlink_to(wespeaker_onnx.resolve())
        except OSError:
            shutil.copy2(wespeaker_onnx, ws_dst)
        return ws_dst
    hf_hub_download(WESPEAKER_REPO, WESPEAKER_FILE, local_dir=str(out_dir))
    return ws_dst


def load_wespeaker_session(ws_path: Path, num_threads: int = 2) -> Any:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(ws_path), sess_options=so, providers=["CPUExecutionProvider"])


def extract_wespeaker_emb_16k(sess: Any, x16: np.ndarray) -> np.ndarray | None:
    import torch
    import torchaudio

    if len(x16) < 4000:
        x16 = np.pad(x16, (0, 4000 - len(x16)))
    with torch.no_grad():
        wav_t = torch.from_numpy(x16).unsqueeze(0) * 32768.0
        fbank = torchaudio.compliance.kaldi.fbank(
            wav_t,
            num_mel_bins=80,
            frame_length=25,
            frame_shift=10,
            dither=0.0,
            sample_frequency=SR_16K,
            window_type="hamming",
        )
        fbank = fbank - fbank.mean(dim=0, keepdim=True)
        inp_name = sess.get_inputs()[0].name
        emb = sess.run(None, {inp_name: fbank.unsqueeze(0).numpy().astype(np.float32)})[0][0]
    norm = float(np.linalg.norm(emb))
    if not np.isfinite(norm) or norm < 1e-6:
        return None
    out = (emb / norm).astype(np.float32)
    return out if np.all(np.isfinite(out)) else None


def load_alkove_timbre() -> Any:
    import alkove

    models = alkove.Models.load(["timbre"])
    return alkove.Timbre(models)


def extract_alkove_emb_16k(timbre: Any, x16: np.ndarray) -> np.ndarray | None:
    wav = x16 if len(x16) >= 24000 else np.pad(x16, (0, 24000 - len(x16)), mode="constant")
    emb = np.asarray(timbre.embed(wav).embedding, dtype=np.float32).reshape(ALKOVE_DIM)
    norm = float(np.linalg.norm(emb))
    if not np.isfinite(norm) or norm < 1e-6:
        return None
    out = (emb / norm).astype(np.float32)
    return out if np.all(np.isfinite(out)) else None


def select_diverse_unseen_indices(
    accents: Sequence[str],
    n_unseen: int = 30,
    seed: int = 42,
) -> list[int]:
    """Select `n_unseen` speaker indices maximizing unique raw accent diversity."""
    n_total = len(accents)
    target = min(max(0, int(n_unseen)), max(0, n_total - 1)) if n_total > 1 else 0
    if target <= 0:
        return []

    rng = np.random.default_rng(seed)
    by_accent: dict[str, list[int]] = {}
    for idx, acc in enumerate(accents):
        by_accent.setdefault(acc, []).append(idx)

    # Shuffle indices within each accent, and order accents rarest-first (ties broken deterministically)
    for acc_list in by_accent.values():
        rng.shuffle(acc_list)
    accent_keys = sorted(by_accent.keys(), key=lambda a: (len(by_accent[a]), a))

    selected: list[int] = []
    # Keep at least 1 speaker in train for accents with >= 2 speakers on first pass if possible
    while len(selected) < target:
        progressed = False
        for acc in accent_keys:
            if len(selected) >= target:
                break
            pool = by_accent[acc]
            if pool:
                selected.append(pool.pop())
                progressed = True
        if not progressed:
            break
    return sorted(selected)


def discover_val_test_shards() -> list[str]:
    """Return the 4 `val` + `test` parquet shard paths in `MushanW/GLOBE_V2`."""
    try:
        from huggingface_hub import HfApi

        files = HfApi().list_repo_files(GLOBE_REPO, repo_type="dataset")
        shards = sorted(
            f
            for f in files
            if (f.startswith("data/val-") or f.startswith("data/test-")) and f.endswith(".parquet")
        )
        if shards:
            return shards
    except Exception:
        pass
    return list(GLOBE_VAL_TEST_SHARDS)


def discover_train_shards(num_shards: int) -> list[str]:
    """Return the first `num_shards` `train` parquet shard paths in `MushanW/GLOBE_V2`."""
    n = max(0, int(num_shards))
    if n == 0:
        return []
    try:
        from huggingface_hub import HfApi

        files = HfApi().list_repo_files(GLOBE_REPO, repo_type="dataset")
        shards = sorted(
            f
            for f in files
            if f.startswith("data/train-") and f.endswith(".parquet")
        )
        if shards:
            return shards[:n]
    except Exception:
        pass
    return [f"data/train-{i:05d}.parquet" for i in range(n)]


def extract_globe_refs(
    out_dir: Path,
    wespeaker_onnx: Path | None = None,
    min_sec: float = 2.5,
    max_sec: float = 8.0,
    unseen_speakers: int = 30,
    train_shards: int = 0,
    max_speakers: int = 4000,
    threads: int = 2,
    seed: int = 42,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Stream GLOBE_V2 val+test (and optional train) shards and save 1 clean clip per unique speaker."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    t0 = time.perf_counter()
    configure_cpu_threads(threads)
    out_dir.mkdir(parents=True, exist_ok=True)

    ws_path = ensure_wespeaker_onnx(out_dir, wespeaker_onnx=wespeaker_onnx)
    ws_sess = load_wespeaker_session(ws_path, num_threads=threads)
    alkove_timbre = load_alkove_timbre()

    val_test_shards = discover_val_test_shards()
    extra_train_shards = discover_train_shards(train_shards) if train_shards > 0 else []
    shards = [*val_test_shards, *extra_train_shards]
    n_val_test_shards = len(val_test_shards)
    max_spks = 10 if smoke_test else max(0, int(max_speakers))
    if smoke_test:
        unseen_speakers = 2

    print(
        f"[globe_refs] Streaming {len(shards)} shards ({n_val_test_shards} val/test + "
        f"{len(extra_train_shards)} train) from {GLOBE_REPO}: {shards} | "
        f"dur={min_sec}..{max_sec}s | max_speakers={max_spks} | unseen={unseen_speakers} | "
        f"RSS={get_rss_mb():.1f}MB",
        flush=True,
    )

    ogg_path = out_dir / "audio_16k.ogg.bin"
    ogg_cursor = 0
    audio_offsets: list[int] = []
    audio_lens: list[int] = []
    pcm_lens_16k: list[int] = []
    ws_embs: list[np.ndarray] = []
    alk_embs: list[np.ndarray] = []
    lf0_means: list[float] = []
    speaker_ids: list[str] = []
    raw_accents: list[str] = []
    seen_speakers: set[str] = set()
    accent_counts: collections.Counter[str] = collections.Counter()

    n_val_test_speakers = 0
    with open(ogg_path, "wb") as ogg_f:
        for shard_idx, shard in enumerate(shards, start=1):
            if max_spks > 0 and len(seen_speakers) >= max_spks:
                break
            local_shard = Path(
                hf_hub_download(
                    repo_id=GLOBE_REPO,
                    filename=shard,
                    repo_type="dataset",
                )
            )
            pf = pq.ParquetFile(str(local_shard))
            print(
                f"[globe_refs] Shard {shard_idx}/{len(shards)}: {shard} "
                f"({pf.num_row_groups} row groups, {pf.metadata.num_rows} rows) | "
                f"RSS={get_rss_mb():.1f}MB",
                flush=True,
            )

            for rg in range(pf.num_row_groups):
                if max_spks > 0 and len(seen_speakers) >= max_spks:
                    break
                tbl = pf.read_row_group(
                    rg,
                    columns=["audio", "speaker_id", "accent", "duration"],
                )
                aud_col = tbl["audio"]
                spk_col = tbl["speaker_id"]
                acc_col = tbl["accent"]
                dur_col = tbl["duration"]

                for ri in range(tbl.num_rows):
                    if max_spks > 0 and len(seen_speakers) >= max_spks:
                        break
                    spk_raw = str(spk_col[ri].as_py() or "").strip()
                    if not spk_raw or spk_raw in seen_speakers:
                        continue

                    meta_dur = dur_col[ri].as_py()
                    if meta_dur is not None:
                        md = float(meta_dur)
                        if md < min_sec - 0.15 or md > max_sec + 0.15:
                            continue

                    aud_obj = aud_col[ri].as_py()
                    if not aud_obj or not aud_obj.get("bytes"):
                        continue

                    x16 = decode_audio_16k(aud_obj["bytes"])
                    if x16 is None:
                        continue
                    dur_s = len(x16) / float(SR_16K)
                    if dur_s < min_sec or dur_s > max_sec:
                        continue
                    rms = float(np.sqrt(np.mean(x16**2)))
                    if not math.isfinite(rms) or rms < 0.01:
                        continue
                    peak = float(np.max(np.abs(x16)))
                    if peak > 0.99:
                        x16 = x16 * (0.95 / peak)

                    lf0_m = compute_mean_voiced_lf0_16k(x16)
                    if lf0_m is None:
                        continue

                    ws_e = extract_wespeaker_emb_16k(ws_sess, x16)
                    if ws_e is None:
                        continue
                    alk_e = extract_alkove_emb_16k(alkove_timbre, x16)
                    if alk_e is None:
                        continue

                    ogg_bytes = encode_ogg_16k(x16)
                    ogg_f.write(ogg_bytes)
                    audio_offsets.append(ogg_cursor)
                    audio_lens.append(len(ogg_bytes))
                    ogg_cursor += len(ogg_bytes)
                    pcm_lens_16k.append(len(x16))

                    ws_embs.append(ws_e)
                    alk_embs.append(alk_e)
                    lf0_means.append(lf0_m)
                    raw_acc = str(acc_col[ri].as_py() or "").strip() or "unknown"
                    speaker_ids.append(spk_raw)
                    raw_accents.append(raw_acc)
                    seen_speakers.add(spk_raw)
                    accent_counts[raw_acc] += 1

                    if len(seen_speakers) % 250 == 0:
                        elapsed = max(time.perf_counter() - t0, 1e-6)
                        print(
                            f"  [globe_refs] speakers={len(seen_speakers)} "
                            f"unique_accents={len(accent_counts)} "
                            f"({len(seen_speakers) / elapsed:.1f} spk/s) | "
                            f"ogg={ogg_cursor / (1024 * 1024):.1f}MB | RSS={get_rss_mb():.1f}MB",
                            flush=True,
                        )
                del tbl
            del pf
            if shard_idx <= n_val_test_shards:
                n_val_test_speakers = len(speaker_ids)
            trim_memory()

    n_spks = len(speaker_ids)
    if n_spks == 0:
        raise RuntimeError("No valid speakers extracted from GLOBE_V2 shards!")

    # Sample held-out unseen eval speakers ONLY from val+test so globe_unseen[30] stays 100% comparable
    unseen_pool_accents = raw_accents[:n_val_test_speakers] if n_val_test_speakers > 0 else raw_accents
    unseen_idx = select_diverse_unseen_indices(unseen_pool_accents, n_unseen=unseen_speakers, seed=seed)
    split = np.zeros(n_spks, dtype=np.int32)
    if unseen_idx:
        split[np.asarray(unseen_idx, dtype=np.int64)] = 2

    np.save(out_dir / "audio_offsets.npy", np.asarray(audio_offsets, dtype=np.int64))
    np.save(out_dir / "audio_lens.npy", np.asarray(audio_lens, dtype=np.int64))
    np.save(out_dir / "pcm_lens_16k.npy", np.asarray(pcm_lens_16k, dtype=np.int64))
    np.save(out_dir / "ws_embs.npy", np.stack(ws_embs, axis=0).astype(np.float32))
    np.save(out_dir / "alkove_embs.npy", np.stack(alk_embs, axis=0).astype(np.float32))
    np.save(out_dir / "lf0_means.npy", np.asarray(lf0_means, dtype=np.float32))
    np.save(out_dir / "split.npy", split)

    unseen_accents = collections.Counter(raw_accents[i] for i in unseen_idx)
    meta: dict[str, Any] = {
        "source_repo": GLOBE_REPO,
        "shards": shards,
        "train_shards": int(train_shards),
        "max_speakers": int(max_spks),
        "sample_rate": SR_16K,
        "num_speakers": n_spks,
        "num_val_test_speakers": int(n_val_test_speakers),
        "num_train_speakers": int((split == 0).sum()),
        "num_unseen_speakers": int((split == 2).sum()),
        "num_unique_accents": len(accent_counts),
        "accents": dict(sorted(accent_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "unseen_speaker_indices": unseen_idx,
        "unseen_accents": dict(sorted(unseen_accents.items(), key=lambda kv: (-kv[1], kv[0]))),
        "speaker_ids": speaker_ids,
        "speaker_accents": raw_accents,
        "ogg_bytes": ogg_cursor,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"[globe_refs] DONE in {meta['elapsed_s']:.1f}s | speakers={n_spks} "
        f"(train={meta['num_train_speakers']}, unseen={meta['num_unseen_speakers']}) | "
        f"unique_accents={meta['num_unique_accents']} | "
        f"ogg={ogg_cursor / (1024 * 1024):.1f}MB | RSS={get_rss_mb():.1f}MB",
        flush=True,
    )
    return meta


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Extract 1-clip-per-speaker GLOBE_V2 reference bank.")
    ap.add_argument("--out-dir", type=Path, default=Path("data/globe_refs"))
    ap.add_argument("--wespeaker-onnx", type=Path, default=None)
    ap.add_argument("--min-sec", type=float, default=2.5)
    ap.add_argument("--max-sec", type=float, default=8.0)
    ap.add_argument("--unseen-speakers", type=int, default=30)
    ap.add_argument("--train-shards", type=int, default=0)
    ap.add_argument("--max-speakers", type=int, default=4000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args(argv)

    extract_globe_refs(
        out_dir=args.out_dir,
        wespeaker_onnx=args.wespeaker_onnx,
        min_sec=args.min_sec,
        max_sec=args.max_sec,
        unseen_speakers=args.unseen_speakers,
        train_shards=args.train_shards,
        max_speakers=args.max_speakers,
        threads=args.threads,
        seed=args.seed,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()


__all__ = [
    "extract_globe_refs",
    "compute_mean_voiced_lf0_16k",
    "select_diverse_unseen_indices",
    "main",
]
