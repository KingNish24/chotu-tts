"""Streaming Multi-Accent Data Extractor for Chotu TTS v0.6 (`MushanW/GLOBE_V2`).

Streams public, ungated `MushanW/GLOBE_V2` parquet shards directly via `pyarrow`
(zero `datasets` bloat, peak RSS < 900 MB) into the exact `v04_data` packed format
consumed by `V04Dataset` and `train_v06_12h.py`:
  - Accent-balanced speaker selection across Indian, UK, US, Australian, Canadian,
    New Zealand, Scottish, Irish, Filipino, African, SE Asian, and other English accents
  - Strictly disjoint unseen speakers (`split=2`) from `val`/`test` shards and seen
    speakers (`split=0`, with 1 clip/speaker held out as `split=1` seen_eval) from `train`
  - Frozen 256d L2-normalized WeSpeaker ResNet34-LM (`clip_embs.npy`, `spk_embs.npy`)
  - Frozen 192d L2-normalized Alkove Timbre (`alkove_clip_embs.npy`, `alkove_spk_embs.npy`)
  - Exact Parseval-normalized 40 Hz DSP features (`mcep`, `bap`, `log_f0`, `voicing`)
  - Kokoro-compatible Misaki IPA phoneme IDs (`vocab.json`, 178 tokens + `pad_id=178`)
  - Incremental OGG/Vorbis flat binary archive (`audio.ogg.bin`)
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
import resource
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Any

import alkove
import numpy as np
import onnxruntime as ort
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly

from chotu_tts.core.dsp import FS, HOP, N_BAP, N_MCEP, DSPVocoder, extract_features

GLOBE_REPO = "MushanW/GLOBE_V2"
WESPEAKER_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
WESPEAKER_FILE = "voxceleb_resnet34_LM.onnx"
VOCAB_REPO = "KingNish/Chotu-TTS-v0.3"
ALKOVE_DIM = 192
WESPEAKER_DIM = 256


def configure_cpu_threads(num_threads: int = 2) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", str(num_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(num_threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(num_threads))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(num_threads))
    if hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))[:num_threads]
        if allowed:
            try:
                os.sched_setaffinity(0, set(allowed))
            except OSError:
                pass
    torch.set_num_threads(num_threads)


def get_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def trim_memory() -> None:
    gc.collect()
    try:
        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def canonical_accent(raw: str | None) -> str:
    s = (raw or "").strip().lower()
    if not s:
        return "other"
    if any(k in s for k in ("india", "south asia", "pakistan", "sri lanka", "bangladesh")):
        return "indian"
    if any(k in s for k in ("scottish", "scotland")):
        return "scottish"
    if any(k in s for k in ("irish", "ireland")):
        return "irish"
    if any(k in s for k in ("england", "british", "uk", "welsh", "wales")):
        return "uk"
    if any(k in s for k in ("australian", "australia")):
        return "australian"
    if "new zealand" in s:
        return "new_zealand"
    if any(k in s for k in ("canadian", "canada")):
        return "canadian"
    if any(k in s for k in ("african", "south africa", "nigeria", "kenya", "zimbabwe", "ghana")):
        return "african"
    if any(k in s for k in ("filipino", "philippine")):
        return "filipino"
    if any(k in s for k in ("singapore", "malaysian", "hong kong")):
        return "se_asian"
    if any(k in s for k in ("united states", "american", "midwest", "southern")):
        return "us"
    return "other"


def ensure_assets(
    out_dir: Path,
    wespeaker_onnx: Path | None = None,
    vocab_json: Path | None = None,
) -> tuple[Path, Path]:
    """Ensure WeSpeaker ONNX and Kokoro vocab.json exist inside out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ws_dst = out_dir / WESPEAKER_FILE
    if not ws_dst.is_file():
        if wespeaker_onnx is not None and wespeaker_onnx.is_file():
            try:
                ws_dst.symlink_to(wespeaker_onnx.resolve())
                print(f"[assets] Symlinked {wespeaker_onnx} -> {ws_dst}", flush=True)
            except OSError:
                shutil.copy2(wespeaker_onnx, ws_dst)
                print(f"[assets] Copied {wespeaker_onnx} -> {ws_dst}", flush=True)
        else:
            print(f"[assets] Downloading {WESPEAKER_REPO}/{WESPEAKER_FILE} -> {ws_dst}", flush=True)
            hf_hub_download(WESPEAKER_REPO, WESPEAKER_FILE, local_dir=str(out_dir))

    vocab_dst = out_dir / "vocab.json"
    if not vocab_dst.is_file():
        if vocab_json is not None and vocab_json.is_file():
            shutil.copy2(vocab_json, vocab_dst)
            print(f"[assets] Copied {vocab_json} -> {vocab_dst}", flush=True)
        else:
            print(f"[assets] Downloading {VOCAB_REPO}/vocab.json -> {vocab_dst}", flush=True)
            hf_hub_download(VOCAB_REPO, "vocab.json", local_dir=str(out_dir))
    return ws_dst, vocab_dst


def load_wespeaker_session(ws_path: Path, num_threads: int = 2) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(ws_path), sess_options=so, providers=["CPUExecutionProvider"])


def load_alkove_timbre() -> Any:
    models = alkove.Models.load(["timbre"])
    return alkove.Timbre(models)


def resample_to_16k(pcm: np.ndarray, sr: int = FS) -> np.ndarray:
    x = np.asarray(pcm, dtype=np.float32).ravel()
    if sr == 16000:
        return x
    g = math.gcd(sr, 16000)
    return resample_poly(x, 16000 // g, sr // g).astype(np.float32)


def extract_wespeaker_emb_16k(sess: ort.InferenceSession, x16: np.ndarray) -> np.ndarray | None:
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
            sample_frequency=16000,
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


def extract_alkove_emb_16k(timbre: Any, x16: np.ndarray) -> np.ndarray | None:
    wav = x16 if len(x16) >= 24000 else np.pad(x16, (0, 24000 - len(x16)), mode="constant")
    emb = np.asarray(timbre.embed(wav).embedding, dtype=np.float32).reshape(ALKOVE_DIM)
    norm = float(np.linalg.norm(emb))
    if not np.isfinite(norm) or norm < 1e-6:
        return None
    out = (emb / norm).astype(np.float32)
    return out if np.all(np.isfinite(out)) else None


def build_g2p() -> Any:
    """Create Kokoro-compatible Misaki G2P with espeak-ng fallback."""
    from misaki import en, espeak

    fallback = espeak.EspeakFallback(british=False)
    return en.G2P(trf=False, british=False, fallback=fallback)


def text_to_ids(g2p: Any, text: str, vocab: dict[str, int]) -> np.ndarray:
    ps, _ = g2p(text.strip())
    if not ps:
        return np.empty((0,), dtype=np.int32)
    ids = [vocab[c] for c in ps if c in vocab]
    return np.asarray(ids, dtype=np.int32)


def list_globe_shards(prefix: str) -> list[str]:
    url = f"https://huggingface.co/api/datasets/{GLOBE_REPO}"
    req = urllib.request.Request(url, headers={"User-Agent": "ChotuTTS-v0.6/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        info = json.loads(r.read().decode("utf-8"))
    return sorted(
        s["rfilename"]
        for s in info.get("siblings", [])
        if s["rfilename"].startswith(prefix) and s["rfilename"].endswith(".parquet")
    )


def download_shard_to_file(rfilename: str, local_path: Path, retries: int = 4) -> None:
    url = f"https://huggingface.co/datasets/{GLOBE_REPO}/resolve/main/{rfilename}"
    for att in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ChotuTTS-v0.6/1.0"})
            with urllib.request.urlopen(req, timeout=90) as r, open(local_path, "wb") as f:
                while True:
                    chunk = r.read(131072)
                    if not chunk:
                        break
                    f.write(chunk)
            return
        except Exception as exc:
            if local_path.is_file():
                try:
                    local_path.unlink()
                except OSError:
                    pass
            if att == retries - 1:
                raise
            print(f"[warn] retry {att + 1} for {rfilename}: {exc}", flush=True)
            time.sleep(3 * (att + 1))
    raise RuntimeError(f"Failed to download {rfilename}")


def decode_audio_24k(audio_bytes: bytes) -> np.ndarray | None:
    try:
        wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    except Exception:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != FS:
        g = math.gcd(int(sr), FS)
        wav = resample_poly(wav, FS // g, int(sr) // g).astype(np.float32)
    return np.asarray(wav, dtype=np.float32).ravel()


def encode_ogg_vorbis(pcm_f32: np.ndarray, sr: int = FS) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, pcm_f32, sr, format="OGG", subtype="VORBIS")
    return buf.getvalue()


def verify_gt_copy_synth(clips_sample: list[tuple[np.ndarray, dict[str, np.ndarray]]]) -> None:
    """Verify exact Parseval feature scale via DSPVocoder GT copy-synth."""
    dsp = DSPVocoder().eval()
    print("[verify] Checking GT copy-synth on extracted DSP features...", flush=True)
    for idx, (pcm_gt, feats) in enumerate(clips_sample):
        with torch.no_grad():
            lf0 = torch.from_numpy(feats["log_f0"]).unsqueeze(0)
            voi = torch.from_numpy(feats["voicing"]).unsqueeze(0)
            mcep = torch.from_numpy(feats["mcep"]).unsqueeze(0)
            bap = torch.from_numpy(feats["bap"]).unsqueeze(0)
            wav_rec = dsp(lf0, voi, mcep, bap).squeeze(0).numpy()
        assert np.all(np.isfinite(wav_rec)), f"Non-finite copy-synth at sample {idx}"
        gt_rms = float(np.sqrt(np.mean(pcm_gt**2)))
        rec_rms = float(np.sqrt(np.mean(wav_rec**2)))
        rec_peak = float(np.max(np.abs(wav_rec)))
        clip_pct = float(np.mean(np.abs(wav_rec) >= 0.999) * 100.0)
        print(
            f"  [GT copy-synth #{idx}] gt_rms={gt_rms:.4f} rec_rms={rec_rms:.4f} "
            f"ratio={rec_rms / max(gt_rms, 1e-6):.2f} peak={rec_peak:.4f} clip={clip_pct:.2f}%",
            flush=True,
        )
        assert rec_rms > 0.01, f"Copy-synth too quiet: {rec_rms}"
        assert clip_pct < 0.5, f"Copy-synth clipping: {clip_pct:.2f}%"


def compact_bin_to_npy(
    bin_path: Path,
    npy_path: Path,
    dtype: np.dtype,
    kept_ranges: list[tuple[int, int]],
    total_units: int,
    trailing_dims: tuple[int, ...] = (),
) -> None:
    """Stream-copy only kept clip slices from flat .bin into a .npy memmap (~0 MB RAM)."""
    shape = (total_units, *trailing_dims)
    out = np.lib.format.open_memmap(npy_path, mode="w+", dtype=dtype, shape=shape)
    unit_elems = math.prod(trailing_dims) if trailing_dims else 1
    unit_bytes = unit_elems * np.dtype(dtype).itemsize

    cursor = 0
    with open(bin_path, "rb") as f:
        for start_u, end_u in kept_ranges:
            n_u = end_u - start_u
            if n_u <= 0:
                continue
            f.seek(start_u * unit_bytes)
            buf = f.read(n_u * unit_bytes)
            arr = np.frombuffer(buf, dtype=dtype)
            if trailing_dims:
                arr = arr.reshape((n_u, *trailing_dims))
            out[cursor : cursor + n_u] = arr
            cursor += n_u
    assert cursor == total_units, f"Compaction mismatch for {npy_path.name}: {cursor} != {total_units}"
    out.flush()
    del out
    bin_path.unlink()


def extract_dataset(
    out_dir: Path,
    target_speakers: int = 1600,
    min_clips_per_spk: int = 3,
    max_clips_per_spk: int = 5,
    unseen_speakers: int = 20,
    min_sec: float = 2.0,
    max_sec: float = 8.0,
    wespeaker_onnx: Path | None = None,
    vocab_json: Path | None = None,
    smoke_test: bool = False,
) -> Path:
    t0 = time.perf_counter()
    configure_cpu_threads(2)

    if smoke_test:
        target_speakers = 8
        unseen_speakers = 2
        min_clips_per_spk = 3
        max_clips_per_spk = 3

    ws_path, vocab_path = ensure_assets(out_dir, wespeaker_onnx=wespeaker_onnx, vocab_json=vocab_json)
    vocab: dict[str, int] = json.loads(vocab_path.read_text(encoding="utf-8"))
    ws_sess = load_wespeaker_session(ws_path, num_threads=2)
    alkove_timbre = load_alkove_timbre()
    g2p = build_g2p()

    val_shards = list_globe_shards("data/val-")
    test_shards = list_globe_shards("data/test-")
    train_shards = list_globe_shards("data/train-")
    print(
        f"[extract] GLOBE_V2 shards: val={len(val_shards)}, test={len(test_shards)}, train={len(train_shards)} | "
        f"target: {target_speakers} seen + {unseen_speakers} unseen | "
        f"clips/spk={min_clips_per_spk}..{max_clips_per_spk} | dur={min_sec}..{max_sec}s",
        flush=True,
    )

    ogg_path = out_dir / "audio.ogg.bin"
    ogg_f = open(ogg_path, "wb")
    f_ids = open(out_dir / "ids.bin", "wb")
    f_lf0 = open(out_dir / "log_f0.bin", "wb")
    f_voi = open(out_dir / "voicing.bin", "wb")
    f_mcep = open(out_dir / "mcep.bin", "wb")
    f_bap = open(out_dir / "bap.bin", "wb")

    ogg_cursor = 0
    total_phonemes_raw = 0
    total_frames_raw = 0

    raw_p_offs = [0]
    raw_f_offs = [0]
    raw_a_offs: list[int] = []
    raw_a_lens: list[int] = []
    raw_pcm_lens: list[int] = []
    raw_clip_embs: list[np.ndarray] = []
    raw_alkove_embs: list[np.ndarray] = []
    raw_spk_keys: list[str] = []
    raw_is_unseen: list[bool] = []
    raw_texts: list[str] = []
    raw_clip_f0_sum: list[float] = []
    raw_clip_f0_cnt: list[int] = []
    raw_clip_rate: list[float] = []

    spk_clip_counts: dict[str, int] = {}
    spk_accent_raw: dict[str, str] = {}
    spk_accent_bucket: dict[str, str] = {}
    spk_unseen_flag: dict[str, bool] = {}

    copy_synth_samples: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
    temp_shard_path = out_dir / "_temp_globe_shard.parquet"

    def process_shards(
        shards: list[str],
        max_spks: int,
        is_unseen: bool,
        forbidden_spks: set[str],
    ) -> set[str]:
        nonlocal ogg_cursor, total_phonemes_raw, total_frames_raw
        qualified_spks: set[str] = set()
        full_spks: set[str] = set()
        accent_qual_counts: collections.Counter[str] = collections.Counter()

        base_cap = max(2, math.ceil(max_spks * 0.15)) if not smoke_test else 2
        relaxed_cap = max(3, math.ceil(max_spks * 0.30)) if not smoke_test else max_spks
        relax_after_shard = max(1, int(len(shards) * 0.70))

        for shard_idx, shard in enumerate(shards):
            if len(qualified_spks) >= max_spks:
                break

            accent_cap = base_cap if shard_idx < relax_after_shard else relaxed_cap
            download_shard_to_file(shard, temp_shard_path)
            pf = pq.ParquetFile(str(temp_shard_path))

            for rg in range(pf.num_row_groups):
                if len(full_spks) >= max_spks:
                    break
                tbl = pf.read_row_group(
                    rg,
                    columns=["audio", "speaker_id", "transcript", "accent", "duration"],
                )
                n_rows = tbl.num_rows
                aud_col = tbl["audio"]
                spk_col = tbl["speaker_id"]
                txt_col = tbl["transcript"]
                acc_col = tbl["accent"]
                dur_col = tbl["duration"]

                for ri in range(n_rows):
                    if len(full_spks) >= max_spks:
                        break
                    spk_raw = str(spk_col[ri].as_py() or "").strip()
                    if not spk_raw:
                        continue
                    spk_key = f"globe_{spk_raw}"
                    if spk_key in forbidden_spks:
                        continue

                    cur_cnt = spk_clip_counts.get(spk_key, 0)
                    if cur_cnt >= max_clips_per_spk:
                        full_spks.add(spk_key)
                        continue

                    raw_acc = str(acc_col[ri].as_py() or "").strip()
                    acc_bucket = spk_accent_bucket.get(spk_key) or canonical_accent(raw_acc)

                    if cur_cnt == 0:
                        if len(qualified_spks) >= max_spks:
                            continue
                        if accent_qual_counts[acc_bucket] >= accent_cap:
                            continue

                    meta_dur = dur_col[ri].as_py()
                    if meta_dur is not None:
                        meta_dur_f = float(meta_dur)
                        if meta_dur_f < min_sec - 0.15 or meta_dur_f > max_sec + 0.15:
                            continue

                    text = str(txt_col[ri].as_py() or "").strip()
                    if not text or len(text) < 8:
                        continue

                    aud_obj = aud_col[ri].as_py()
                    if not aud_obj or not aud_obj.get("bytes"):
                        continue

                    pcm = decode_audio_24k(aud_obj["bytes"])
                    if pcm is None:
                        continue
                    dur_s = len(pcm) / float(FS)
                    if dur_s < min_sec or dur_s > max_sec:
                        continue
                    rms = float(np.sqrt(np.mean(pcm**2)))
                    if rms < 0.01:
                        continue
                    peak = float(np.max(np.abs(pcm)))
                    if peak > 0.99:
                        pcm = pcm * (0.95 / peak)

                    t_frames = len(pcm) // HOP
                    if t_frames < 40:
                        continue
                    pcm = pcm[: t_frames * HOP]

                    ids = text_to_ids(g2p, text, vocab)
                    if len(ids) < 4 or len(ids) > 220 or len(ids) >= t_frames:
                        continue

                    feats = extract_features(pcm, prosody_2ch=None)
                    lf0 = feats["log_f0"].astype(np.float32)
                    voi = feats["voicing"].astype(np.float32)
                    mcep = feats["mcep"].astype(np.float16)
                    bap = feats["bap"].astype(np.float16)
                    if len(lf0) != t_frames:
                        continue
                    if not (
                        np.all(np.isfinite(lf0))
                        and np.all(np.isfinite(voi))
                        and np.all(np.isfinite(mcep))
                        and np.all(np.isfinite(bap))
                    ):
                        continue

                    x16 = resample_to_16k(pcm, sr=FS)
                    ws_emb = extract_wespeaker_emb_16k(ws_sess, x16)
                    if ws_emb is None:
                        continue
                    alk_emb = extract_alkove_emb_16k(alkove_timbre, x16)
                    if alk_emb is None:
                        continue

                    ogg_bytes = encode_ogg_vorbis(pcm, sr=FS)
                    ogg_f.write(ogg_bytes)
                    raw_a_offs.append(ogg_cursor)
                    raw_a_lens.append(len(ogg_bytes))
                    ogg_cursor += len(ogg_bytes)
                    raw_pcm_lens.append(len(pcm))

                    f_ids.write(ids.astype(np.int32).tobytes())
                    f_lf0.write(lf0.astype(np.float32).tobytes())
                    f_voi.write(voi.astype(np.float32).tobytes())
                    f_mcep.write(mcep.astype(np.float16).tobytes())
                    f_bap.write(bap.astype(np.float16).tobytes())

                    total_phonemes_raw += len(ids)
                    total_frames_raw += t_frames
                    raw_p_offs.append(total_phonemes_raw)
                    raw_f_offs.append(total_frames_raw)

                    raw_clip_embs.append(ws_emb)
                    raw_alkove_embs.append(alk_emb)
                    raw_spk_keys.append(spk_key)
                    raw_is_unseen.append(is_unseen)
                    raw_texts.append(text)

                    vm = voi > 0.5
                    if np.any(vm):
                        raw_clip_f0_sum.append(float(np.exp(lf0[vm]).sum()))
                        raw_clip_f0_cnt.append(int(vm.sum()))
                    else:
                        raw_clip_f0_sum.append(0.0)
                        raw_clip_f0_cnt.append(0)
                    raw_clip_rate.append(len(ids) / dur_s)

                    new_cnt = cur_cnt + 1
                    spk_clip_counts[spk_key] = new_cnt
                    if spk_key not in spk_accent_raw:
                        spk_accent_raw[spk_key] = raw_acc or "unknown"
                        spk_accent_bucket[spk_key] = acc_bucket
                        spk_unseen_flag[spk_key] = is_unseen

                    if new_cnt == min_clips_per_spk:
                        qualified_spks.add(spk_key)
                        accent_qual_counts[acc_bucket] += 1
                    if new_cnt >= max_clips_per_spk:
                        full_spks.add(spk_key)

                    if len(copy_synth_samples) < 3:
                        copy_synth_samples.append((pcm.copy(), feats))

                    n_done = len(raw_clip_embs)
                    if n_done % 100 == 0 or (smoke_test and n_done % 10 == 0):
                        el = time.perf_counter() - t0
                        acc_summary = " ".join(
                            f"{k}:{v}" for k, v in accent_qual_counts.most_common(8)
                        )
                        print(
                            f"  [extract] shard={shard_idx + 1}/{len(shards)} clips={n_done} "
                            f"qual_spks={len(qualified_spks)}/{max_spks} (full={len(full_spks)}, unseen={is_unseen}) "
                            f"{n_done / max(el, 1e-3):.1f} clips/s | ogg={ogg_cursor / 1e6:.1f}MB | "
                            f"RSS={get_rss_mb():.1f}MB | accents=[{acc_summary}]",
                            flush=True,
                        )
                    if n_done % 50 == 0:
                        trim_memory()

                del tbl
            del pf
            if temp_shard_path.is_file():
                temp_shard_path.unlink()
            trim_memory()
        return qualified_spks

    try:
        unseen_qualified = process_shards(val_shards + test_shards, unseen_speakers, True, set())
        seen_qualified = process_shards(train_shards, target_speakers, False, unseen_qualified)
    finally:
        ogg_f.close()
        f_ids.close()
        f_lf0.close()
        f_voi.close()
        f_mcep.close()
        f_bap.close()
        if temp_shard_path.is_file():
            temp_shard_path.unlink()
        trim_memory()

    # Keep only clips from speakers with >= min_clips_per_spk
    valid_spks = unseen_qualified | seen_qualified
    kept_clip_indices = [i for i, sk in enumerate(raw_spk_keys) if sk in valid_spks]
    assert kept_clip_indices, "No valid clips extracted!"

    spk_name_to_id: dict[str, int] = {}
    spk_names: list[str] = []
    spk_is_unseen: list[bool] = []
    spk_kept_counts: list[int] = []
    spk_ws_sums: list[np.ndarray] = []
    spk_alk_sums: list[np.ndarray] = []
    spk_f0_sums: list[float] = []
    spk_f0_cnts: list[int] = []
    spk_rate_sums: list[float] = []

    p_ranges: list[tuple[int, int]] = []
    f_ranges: list[tuple[int, int]] = []
    phoneme_offsets = [0]
    frame_offsets = [0]
    audio_off_list: list[int] = []
    audio_len_list: list[int] = []
    pcm_nsamples_list: list[int] = []
    clip_embs_list: list[np.ndarray] = []
    alkove_clip_embs_list: list[np.ndarray] = []
    spk_idx_list: list[int] = []
    split_list: list[int] = []
    clip_text_list: list[str] = []

    for ci in kept_clip_indices:
        sk = raw_spk_keys[ci]
        if sk not in spk_name_to_id:
            sid = len(spk_names)
            spk_name_to_id[sk] = sid
            spk_names.append(sk)
            spk_is_unseen.append(spk_unseen_flag[sk])
            spk_kept_counts.append(0)
            spk_ws_sums.append(np.zeros(WESPEAKER_DIM, dtype=np.float64))
            spk_alk_sums.append(np.zeros(ALKOVE_DIM, dtype=np.float64))
            spk_f0_sums.append(0.0)
            spk_f0_cnts.append(0)
            spk_rate_sums.append(0.0)
        sid = spk_name_to_id[sk]

        p0, p1 = raw_p_offs[ci], raw_p_offs[ci + 1]
        f0, f1 = raw_f_offs[ci], raw_f_offs[ci + 1]
        p_ranges.append((p0, p1))
        f_ranges.append((f0, f1))
        phoneme_offsets.append(phoneme_offsets[-1] + (p1 - p0))
        frame_offsets.append(frame_offsets[-1] + (f1 - f0))

        audio_off_list.append(raw_a_offs[ci])
        audio_len_list.append(raw_a_lens[ci])
        pcm_nsamples_list.append(raw_pcm_lens[ci])
        clip_embs_list.append(raw_clip_embs[ci])
        alkove_clip_embs_list.append(raw_alkove_embs[ci])
        spk_idx_list.append(sid)
        split_list.append(2 if raw_is_unseen[ci] else 0)
        clip_text_list.append(raw_texts[ci])

        spk_kept_counts[sid] += 1
        spk_ws_sums[sid] += raw_clip_embs[ci].astype(np.float64)
        spk_alk_sums[sid] += raw_alkove_embs[ci].astype(np.float64)
        spk_f0_sums[sid] += raw_clip_f0_sum[ci]
        spk_f0_cnts[sid] += raw_clip_f0_cnt[ci]
        spk_rate_sums[sid] += raw_clip_rate[ci]

    # Assign 1 clip per seen speaker to seen_eval (split=1)
    max_seen_eval = len(seen_qualified) if smoke_test else min(40, len(seen_qualified))
    seen_eval_assigned: set[int] = set()
    for ci in range(len(split_list) - 1, -1, -1):
        if split_list[ci] == 0:
            sid = spk_idx_list[ci]
            if sid not in seen_eval_assigned and spk_kept_counts[sid] >= 2:
                split_list[ci] = 1
                seen_eval_assigned.add(sid)
                if len(seen_eval_assigned) >= max_seen_eval:
                    break

    verify_gt_copy_synth(copy_synth_samples)
    copy_synth_samples.clear()
    trim_memory()

    total_phonemes = phoneme_offsets[-1]
    total_frames = frame_offsets[-1]
    print(
        f"[convert] Compacting {len(kept_clip_indices)}/{len(raw_clip_embs)} clips "
        f"({total_frames} frames, {total_phonemes} phonemes) into .npy...",
        flush=True,
    )
    compact_bin_to_npy(out_dir / "ids.bin", out_dir / "ids.npy", np.int32, p_ranges, total_phonemes)
    compact_bin_to_npy(out_dir / "log_f0.bin", out_dir / "log_f0.npy", np.float32, f_ranges, total_frames)
    compact_bin_to_npy(out_dir / "voicing.bin", out_dir / "voicing.npy", np.float32, f_ranges, total_frames)
    compact_bin_to_npy(out_dir / "mcep.bin", out_dir / "mcep.npy", np.float16, f_ranges, total_frames, (N_MCEP,))
    compact_bin_to_npy(out_dir / "bap.bin", out_dir / "bap.npy", np.float16, f_ranges, total_frames, (N_BAP,))

    n_clips = len(clip_embs_list)
    n_spks = len(spk_names)
    clip_embs = np.stack(clip_embs_list, axis=0).astype(np.float32)
    alkove_clip_embs = np.stack(alkove_clip_embs_list, axis=0).astype(np.float32)

    spk_embs = np.zeros((n_spks, WESPEAKER_DIM), dtype=np.float32)
    alkove_spk_embs = np.zeros((n_spks, ALKOVE_DIM), dtype=np.float32)
    for sid in range(n_spks):
        vw = spk_ws_sums[sid]
        spk_embs[sid] = (vw / (np.linalg.norm(vw) + 1e-12)).astype(np.float32)
        va = spk_alk_sums[sid]
        alkove_spk_embs[sid] = (va / (np.linalg.norm(va) + 1e-12)).astype(np.float32)

    np.save(out_dir / "clip_embs.npy", clip_embs)
    np.save(out_dir / "spk_embs.npy", spk_embs)
    np.save(out_dir / "alkove_clip_embs.npy", alkove_clip_embs)
    np.save(out_dir / "alkove_spk_embs.npy", alkove_spk_embs)
    np.save(out_dir / "speaker_id.npy", np.asarray(spk_idx_list, dtype=np.int32))
    np.save(out_dir / "split.npy", np.asarray(split_list, dtype=np.int8))
    np.save(out_dir / "phoneme_offsets.npy", np.asarray(phoneme_offsets, dtype=np.int32))
    np.save(out_dir / "frame_offsets.npy", np.asarray(frame_offsets, dtype=np.int32))
    np.save(out_dir / "audio_offsets.npy", np.asarray(audio_off_list, dtype=np.int64))
    np.save(out_dir / "audio_lens.npy", np.asarray(audio_len_list, dtype=np.int32))
    np.save(out_dir / "pcm_lens.npy", np.asarray(pcm_nsamples_list, dtype=np.int32))

    # Global normalization stats over train split via memmap
    print("[stats] Computing global stats via memmap...", flush=True)
    mcep_mmap = np.load(out_dir / "mcep.npy", mmap_mode="r")
    lf0_mmap = np.load(out_dir / "log_f0.npy", mmap_mode="r")
    voi_mmap = np.load(out_dir / "voicing.npy", mmap_mode="r")

    tr_lf0_sum, tr_lf0_sq, tr_v_cnt = 0.0, 0.0, 0
    tr_mcep_sum = np.zeros(N_MCEP, dtype=np.float64)
    tr_mcep_sq = np.zeros(N_MCEP, dtype=np.float64)
    tr_f_cnt = 0
    for i in range(n_clips):
        if split_list[i] != 0:
            continue
        f0, f1 = int(frame_offsets[i]), int(frame_offsets[i + 1])
        m64 = mcep_mmap[f0:f1].astype(np.float64)
        tr_mcep_sum += m64.sum(axis=0)
        tr_mcep_sq += (m64 * m64).sum(axis=0)
        tr_f_cnt += f1 - f0
        vm = voi_mmap[f0:f1] > 0.5
        if np.any(vm):
            lv = lf0_mmap[f0:f1][vm].astype(np.float64)
            tr_lf0_sum += float(lv.sum())
            tr_lf0_sq += float((lv * lv).sum())
            tr_v_cnt += int(lv.size)

    del mcep_mmap, lf0_mmap, voi_mmap
    trim_memory()

    g_lf0_mean = tr_lf0_sum / max(tr_v_cnt, 1)
    g_lf0_std = math.sqrt(max(tr_lf0_sq / max(tr_v_cnt, 1) - g_lf0_mean**2, 1e-6))
    g_mcep_mean = (tr_mcep_sum / max(tr_f_cnt, 1)).tolist()
    g_mcep_std = np.sqrt(np.maximum(tr_mcep_sq / max(tr_f_cnt, 1) - np.square(g_mcep_mean), 1e-6)).tolist()

    accent_counts_seen: collections.Counter[str] = collections.Counter()
    accent_counts_unseen: collections.Counter[str] = collections.Counter()
    speakers_meta = []
    for sid, sname in enumerate(spk_names):
        cnt = spk_kept_counts[sid]
        mean_f0 = spk_f0_sums[sid] / max(spk_f0_cnts[sid], 1)
        mean_rate = spk_rate_sums[sid] / max(cnt, 1)
        bucket = spk_accent_bucket[sname]
        if spk_is_unseen[sid]:
            accent_counts_unseen[bucket] += 1
        else:
            accent_counts_seen[bucket] += 1
        speakers_meta.append(
            {
                "id": sid,
                "name": sname,
                "unseen": bool(spk_is_unseen[sid]),
                "accent": spk_accent_raw[sname],
                "accent_bucket": bucket,
                "n_clips": int(cnt),
                "mean_f0_hz": round(float(mean_f0), 2),
                "mean_phonemes_per_sec": round(float(mean_rate), 2),
            }
        )

    n_train = sum(1 for s in split_list if s == 0)
    n_seen_eval = sum(1 for s in split_list if s == 1)
    n_unseen_eval = sum(1 for s in split_list if s == 2)
    meta = {
        "dataset": GLOBE_REPO,
        "wespeaker_model": f"{WESPEAKER_REPO}/{WESPEAKER_FILE}",
        "alkove_model": "alkove.Timbre",
        "vocab_size": 178,
        "pad_id": 178,
        "sample_rate": FS,
        "hop": HOP,
        "n_mcep": N_MCEP,
        "n_bap": N_BAP,
        "voice_dim": WESPEAKER_DIM,
        "alkove_dim": ALKOVE_DIM,
        "n_clips": n_clips,
        "n_train": n_train,
        "n_seen_eval": n_seen_eval,
        "n_unseen_eval": n_unseen_eval,
        "n_speakers_total": n_spks,
        "n_speakers_seen": len(seen_qualified),
        "n_speakers_unseen": len(unseen_qualified),
        "accent_counts_seen": dict(accent_counts_seen.most_common()),
        "accent_counts_unseen": dict(accent_counts_unseen.most_common()),
        "total_frames": int(frame_offsets[-1]),
        "total_phonemes": int(phoneme_offsets[-1]),
        "global_stats": {
            "log_f0_mean": round(float(g_lf0_mean), 5),
            "log_f0_std": round(float(g_lf0_std), 5),
            "mcep_mean": [round(float(x), 5) for x in g_mcep_mean],
            "mcep_std": [round(float(x), 5) for x in g_mcep_std],
        },
        "speakers": speakers_meta,
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "texts.json").write_text(json.dumps(clip_text_list), encoding="utf-8")

    disk_mb = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file()) / (1024 * 1024)
    el = time.perf_counter() - t0
    print(
        f"EXTRACT_GLOBE_V06_OK | clips={n_clips} (train={n_train}, seen_eval={n_seen_eval}, unseen_eval={n_unseen_eval}) | "
        f"speakers={len(seen_qualified)} seen + {len(unseen_qualified)} unseen | frames={int(frame_offsets[-1])} | "
        f"time={el:.1f}s ({n_clips / max(el, 1e-3):.1f} clips/s) | dir={disk_mb:.1f}MB | peak_RSS={get_rss_mb():.1f}MB",
        flush=True,
    )
    print(f"[accents seen]   {dict(accent_counts_seen.most_common())}", flush=True)
    print(f"[accents unseen] {dict(accent_counts_unseen.most_common())}", flush=True)
    return meta_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream MushanW/GLOBE_V2 into packed v04_data format.")
    ap.add_argument("--out-dir", type=str, default="data/globe_v06_data")
    ap.add_argument("--target-speakers", type=int, default=1600)
    ap.add_argument("--min-clips-per-spk", type=int, default=3)
    ap.add_argument("--max-clips-per-spk", type=int, default=5)
    ap.add_argument("--unseen-speakers", type=int, default=20)
    ap.add_argument("--min-sec", type=float, default=2.0)
    ap.add_argument("--max-sec", type=float, default=8.0)
    ap.add_argument("--wespeaker-onnx", type=str, default="")
    ap.add_argument("--vocab-json", type=str, default="")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    extract_dataset(
        out_dir=Path(args.out_dir),
        target_speakers=args.target_speakers,
        min_clips_per_spk=args.min_clips_per_spk,
        max_clips_per_spk=args.max_clips_per_spk,
        unseen_speakers=args.unseen_speakers,
        min_sec=args.min_sec,
        max_sec=args.max_sec,
        wespeaker_onnx=Path(args.wespeaker_onnx) if args.wespeaker_onnx else None,
        vocab_json=Path(args.vocab_json) if args.vocab_json else None,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()
