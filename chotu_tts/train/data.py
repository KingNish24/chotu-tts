"""Dataset loaders, streaming feature extractor (F0/mcep/bap/c0/WeSpeaker), and collate utilities.

Refactored from `extract_v04_data.py` and `train_chotu_v04_overnight.py` with clean CLI arguments
and zero hardcoded environment paths.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch

from chotu_tts.train.losses import get_rss_mb, trim_memory

FS = 24000
HOP = 600
N_MCEP = 36
N_BAP = 5
VOICE_DIM = 256

WESPEAKER_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
WESPEAKER_FILE = "voxceleb_resnet34_LM.onnx"
VOCAB_REPO = "KingNish/Chotu-TTS-v0.3"
LIBRITTS_REPO = "mythicinfinity/libritts_r"


def ensure_assets(out_dir: Path) -> tuple[Path, Path]:
    """Download WeSpeaker ResNet34-LM ONNX and Kokoro vocab.json into out_dir if missing."""
    from huggingface_hub import hf_hub_download

    out_dir.mkdir(parents=True, exist_ok=True)
    ws_path = out_dir / WESPEAKER_FILE
    if not ws_path.is_file():
        print(f"[assets] Downloading {WESPEAKER_REPO}/{WESPEAKER_FILE} -> {ws_path}", flush=True)
        hf_hub_download(WESPEAKER_REPO, WESPEAKER_FILE, local_dir=str(out_dir))

    vocab_path = out_dir / "vocab.json"
    if not vocab_path.is_file():
        print(f"[assets] Downloading {VOCAB_REPO}/vocab.json -> {vocab_path}", flush=True)
        hf_hub_download(VOCAB_REPO, "vocab.json", local_dir=str(out_dir))
    return ws_path, vocab_path


def load_wespeaker_session(ws_path: Path, threads: int = 2):
    """Create a CPU ONNX Runtime session for WeSpeaker ResNet34-LM."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(ws_path), sess_options=so, providers=["CPUExecutionProvider"])


def extract_wespeaker_emb(sess, pcm_audio: np.ndarray, sr: int = FS) -> np.ndarray:
    """Compute 256-d L2-normalized WeSpeaker ResNet34-LM embedding from float32 audio."""
    from scipy.signal import resample_poly

    x = np.asarray(pcm_audio, dtype=np.float32).ravel()
    if sr != 16000:
        g = math.gcd(sr, 16000)
        x16 = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    else:
        x16 = x
    if len(x16) < 4000:
        x16 = np.pad(x16, (0, 4000 - len(x16)))

    try:
        from chotu_tts.core.wespeaker import compute_fbank_80

        fbank = compute_fbank_80(torch.from_numpy(x16).unsqueeze(0))
        fbank = fbank - fbank.mean(dim=1, keepdim=True)
        fbank_np = fbank.numpy().astype(np.float32)
    except Exception:
        import torchaudio

        with torch.no_grad():
            wav_t = torch.from_numpy(x16).unsqueeze(0) * 32768.0
            fb = torchaudio.compliance.kaldi.fbank(
                wav_t,
                num_mel_bins=80,
                frame_length=25,
                frame_shift=10,
                dither=0.0,
                sample_frequency=16000,
                window_type="hamming",
            )
            fb = fb - fb.mean(dim=0, keepdim=True)
            fbank_np = fb.unsqueeze(0).numpy().astype(np.float32)

    inp_name = sess.get_inputs()[0].name
    emb = sess.run(None, {inp_name: fbank_np})[0][0]
    norm = float(np.linalg.norm(emb)) + 1e-12
    return (emb / norm).astype(np.float32)


def list_libritts_shards(prefix: str, repo_id: str = LIBRITTS_REPO) -> list[str]:
    """List parquet shard paths under prefix in a Hugging Face dataset repo."""
    url = f"https://huggingface.co/api/datasets/{repo_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "ChotuTTS/0.5"})
    with urllib.request.urlopen(req, timeout=30) as r:
        info = json.loads(r.read().decode("utf-8"))
    return sorted(
        s["rfilename"]
        for s in info.get("siblings", [])
        if s["rfilename"].startswith(prefix) and s["rfilename"].endswith(".parquet")
    )


def download_shard_to_file(
    rfilename: str,
    local_path: Path,
    repo_id: str = LIBRITTS_REPO,
    retries: int = 3,
) -> None:
    """Stream-download a single parquet shard to disk with retry."""
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{rfilename}"
    for att in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ChotuTTS/0.5"})
            with urllib.request.urlopen(req, timeout=60) as r, open(local_path, "wb") as f:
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


def decode_audio_24k(audio_bytes: bytes, target_sr: int = FS) -> np.ndarray | None:
    """Decode encoded audio bytes and resample to mono 24 kHz float32."""
    import soundfile as sf
    from scipy.signal import resample_poly

    try:
        wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    except Exception:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        g = math.gcd(sr, target_sr)
        wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
    return np.asarray(wav, dtype=np.float32).ravel()


def encode_ogg_vorbis(pcm_f32: np.ndarray, sr: int = FS) -> bytes:
    """Encode float32 PCM to compact OGG/Vorbis bytes."""
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, pcm_f32, sr, format="OGG", subtype="VORBIS")
    return buf.getvalue()


def bin_to_npy(bin_path: Path, npy_path: Path, dtype: np.dtype | type, shape: tuple[int, ...]) -> None:
    """Stream-convert a flat binary file to a standard .npy file using chunked memmap."""
    out = np.lib.format.open_memmap(npy_path, mode="w+", dtype=dtype, shape=shape)
    with open(bin_path, "rb") as f:
        chunk_items = 65536
        flat_shape = math.prod(shape)
        item_size = np.dtype(dtype).itemsize
        flat_out = out.reshape(-1)
        offset = 0
        while offset < flat_shape:
            n_items = min(chunk_items, flat_shape - offset)
            buf = f.read(n_items * item_size)
            flat_out[offset : offset + n_items] = np.frombuffer(buf, dtype=dtype)
            offset += n_items
    out.flush()
    del out
    bin_path.unlink()


def extract_acoustic_features(pcm: np.ndarray, sr: int = FS, hop: int = HOP) -> dict[str, np.ndarray]:
    """Extract Parseval-normalized 40 Hz DSP features: log_f0, voicing, mcep (incl. c0), bap.

    Uses `chotu_tts.core.dsp.extract_features` when available, with a self-contained fallback.
    """
    try:
        from chotu_tts.core.dsp import extract_features  # type: ignore[attr-defined]

        return extract_features(pcm, prosody_2ch=None)
    except Exception:
        pass

    # Clean fallback: frame-level log-energy (c0), mel-cepstrum approximation, autocorrelation F0
    n_frames = len(pcm) // hop
    n_fft = 1024
    win = np.hanning(n_fft).astype(np.float32)
    padded = np.pad(pcm, (n_fft // 2, n_fft // 2))

    mcep = np.zeros((n_frames, N_MCEP), dtype=np.float32)
    bap = np.full((n_frames, N_BAP), 0.2, dtype=np.float32)
    log_f0 = np.full((n_frames,), math.log(180.0), dtype=np.float32)
    voicing = np.zeros((n_frames,), dtype=np.float32)

    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)
    u = (2595.0 * np.log10(1.0 + freqs / 700.0)) / (2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0))
    m_idx = np.arange(N_MCEP, dtype=np.float64)[:, None]
    phi = np.cos(np.pi * m_idx * u[None, :])
    du = np.maximum(np.gradient(u), 1e-6)
    w = du / du.sum()
    phi_w = phi * w[None, :]
    w_ana = np.linalg.solve(phi_w @ phi.T + 1e-6 * np.eye(N_MCEP), phi_w).T.astype(np.float32)

    min_lag = int(sr / 450.0)
    max_lag = int(sr / 65.0)
    for t in range(n_frames):
        center = t * hop + n_fft // 2
        frame = padded[center - n_fft // 2 : center + n_fft // 2] * win
        spec = np.abs(np.fft.rfft(frame, n=n_fft)) + 1e-6
        mcep[t] = np.log(spec).astype(np.float32) @ w_ana

        energy = float(np.mean(frame * frame))
        if energy > 1e-5:
            ac = np.correlate(frame, frame, mode="full")[n_fft - 1 :]
            ac0 = float(ac[0]) + 1e-8
            seg = ac[min_lag : min(max_lag, len(ac))]
            if len(seg) > 0:
                best_i = int(np.argmax(seg))
                peak_r = float(seg[best_i]) / ac0
                if peak_r > 0.35:
                    voicing[t] = 1.0
                    f0_hz = sr / float(min_lag + best_i)
                    log_f0[t] = float(np.log(np.clip(f0_hz, 55.0, 500.0)))

    return {"log_f0": log_f0, "voicing": voicing, "mcep": mcep, "bap": bap}


def extract_dataset(
    out_dir: Path,
    target_speakers: int = 520,
    clips_per_speaker: int = 15,
    unseen_speakers: int = 10,
    unseen_clips: int = 4,
    min_dur_s: float = 2.0,
    max_dur_s: float = 9.0,
    smoke_test: bool = False,
) -> Path:
    """Stream LibriTTS-R shards from HF and build a memory-mapped v0.4/v0.5 dataset directory."""
    import pyarrow.parquet as pq

    from chotu_tts.core.g2p import text_to_ids

    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    if smoke_test:
        target_speakers = 8
        clips_per_speaker = 5
        unseen_speakers = 2
        unseen_clips = 2

    ws_path, _vocab_path = ensure_assets(out_dir)
    ws_sess = load_wespeaker_session(ws_path)

    dev_shards = list_libritts_shards("data/dev.clean/")
    tr100_shards = list_libritts_shards("data/train.clean.100/")
    tr360_shards = list_libritts_shards("data/train.clean.360/")
    print(
        f"[extract] Shards: dev.clean={len(dev_shards)}, train.clean.100={len(tr100_shards)}, "
        f"train.clean.360={len(tr360_shards)} | target={target_speakers}x{clips_per_speaker} seen "
        f"+ {unseen_speakers}x{unseen_clips} unseen",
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
    total_phonemes = 0
    total_frames = 0
    phoneme_offsets = [0]
    frame_offsets = [0]
    audio_off_list: list[int] = []
    audio_len_list: list[int] = []
    pcm_nsamples_list: list[int] = []
    clip_embs_list: list[np.ndarray] = []
    spk_idx_list: list[int] = []
    split_list: list[int] = []
    clip_text_list: list[str] = []

    spk_name_to_id: dict[str, int] = {}
    spk_names: list[str] = []
    spk_is_unseen: list[bool] = []
    spk_clip_counts: dict[str, int] = {}
    spk_emb_sums: list[np.ndarray] = []
    spk_f0_sums: list[float] = []
    spk_f0_cnts: list[int] = []
    spk_rate_sums: list[float] = []

    temp_shard_path = out_dir / "_temp_shard.parquet"

    def process_shards(
        shards: list[str],
        max_spks: int,
        max_clips_per_spk: int,
        is_unseen: bool,
        forbidden_spks: set[str],
    ) -> set[str]:
        nonlocal ogg_cursor, total_phonemes, total_frames
        collected_spks: set[str] = set()
        full_spks: set[str] = set()

        for shard in shards:
            if len(full_spks) >= max_spks:
                break
            download_shard_to_file(shard, temp_shard_path)
            pf = pq.ParquetFile(str(temp_shard_path))
            for rg in range(pf.num_row_groups):
                if len(full_spks) >= max_spks:
                    break
                tbl = pf.read_row_group(rg, columns=["audio", "text_normalized", "speaker_id"])
                aud_col, txt_col, spk_col = tbl["audio"], tbl["text_normalized"], tbl["speaker_id"]

                for ri in range(tbl.num_rows):
                    if len(full_spks) >= max_spks:
                        break
                    spk_key = f"libritts_{spk_col[ri].as_py()}"
                    if spk_key in forbidden_spks:
                        continue
                    if spk_key not in collected_spks and len(collected_spks) >= max_spks:
                        continue
                    cur_cnt = spk_clip_counts.get(spk_key, 0)
                    if cur_cnt >= max_clips_per_spk:
                        full_spks.add(spk_key)
                        continue

                    text = str(txt_col[ri].as_py() or "").strip()
                    if len(text) < 8:
                        continue
                    aud_obj = aud_col[ri].as_py()
                    if not aud_obj or not aud_obj.get("bytes"):
                        continue

                    pcm = decode_audio_24k(aud_obj["bytes"])
                    if pcm is None:
                        continue
                    dur_s = len(pcm) / float(FS)
                    if dur_s < min_dur_s or dur_s > max_dur_s:
                        continue
                    if float(np.sqrt(np.mean(pcm * pcm))) < 0.01:
                        continue
                    peak = float(np.max(np.abs(pcm)))
                    if peak > 0.99:
                        pcm = pcm * (0.95 / peak)

                    t_frames = len(pcm) // HOP
                    if t_frames < 40:
                        continue
                    pcm = pcm[: t_frames * HOP]

                    ids = np.asarray(text_to_ids(text), dtype=np.int32)
                    if len(ids) < 4 or len(ids) > 220 or len(ids) >= t_frames:
                        continue

                    feats = extract_acoustic_features(pcm)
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

                    emb = extract_wespeaker_emb(ws_sess, pcm, sr=FS)
                    if not np.all(np.isfinite(emb)):
                        continue

                    if spk_key not in spk_name_to_id:
                        sid = len(spk_names)
                        spk_name_to_id[spk_key] = sid
                        spk_names.append(spk_key)
                        spk_is_unseen.append(is_unseen)
                        spk_emb_sums.append(np.zeros(VOICE_DIM, dtype=np.float64))
                        spk_f0_sums.append(0.0)
                        spk_f0_cnts.append(0)
                        spk_rate_sums.append(0.0)
                        collected_spks.add(spk_key)
                    sid = spk_name_to_id[spk_key]

                    ogg_bytes = encode_ogg_vorbis(pcm, sr=FS)
                    ogg_f.write(ogg_bytes)
                    audio_off_list.append(ogg_cursor)
                    audio_len_list.append(len(ogg_bytes))
                    ogg_cursor += len(ogg_bytes)
                    pcm_nsamples_list.append(len(pcm))

                    f_ids.write(ids.tobytes())
                    f_lf0.write(lf0.tobytes())
                    f_voi.write(voi.tobytes())
                    f_mcep.write(mcep.tobytes())
                    f_bap.write(bap.tobytes())

                    total_phonemes += len(ids)
                    total_frames += t_frames
                    phoneme_offsets.append(total_phonemes)
                    frame_offsets.append(total_frames)

                    clip_embs_list.append(emb)
                    spk_idx_list.append(sid)
                    split_list.append(2 if is_unseen else 0)
                    clip_text_list.append(text)

                    spk_clip_counts[spk_key] = cur_cnt + 1
                    spk_emb_sums[sid] += emb.astype(np.float64)
                    vm = voi > 0.5
                    if np.any(vm):
                        spk_f0_sums[sid] += float(np.exp(lf0[vm]).sum())
                        spk_f0_cnts[sid] += int(vm.sum())
                    spk_rate_sums[sid] += len(ids) / dur_s

                    if spk_clip_counts[spk_key] >= max_clips_per_spk:
                        full_spks.add(spk_key)

                    n_done = len(clip_embs_list)
                    if n_done % 200 == 0 or (smoke_test and n_done % 10 == 0):
                        el = time.perf_counter() - t0
                        print(
                            f"  [extract] clips={n_done} spks={len(spk_names)} "
                            f"{n_done / max(el, 1e-3):.1f} clips/s | ogg={ogg_cursor / 1e6:.1f}MB "
                            f"| RSS={get_rss_mb():.1f}MB",
                            flush=True,
                        )
                    if n_done % 50 == 0:
                        trim_memory()
                del tbl
            del pf
            if temp_shard_path.is_file():
                temp_shard_path.unlink()
            trim_memory()
        return collected_spks

    try:
        unseen_set = process_shards(dev_shards, unseen_speakers, unseen_clips, True, set())
        seen_set = process_shards(tr100_shards + tr360_shards, target_speakers, clips_per_speaker, False, unseen_set)
    finally:
        for fh in (ogg_f, f_ids, f_lf0, f_voi, f_mcep, f_bap):
            fh.close()
        if temp_shard_path.is_file():
            temp_shard_path.unlink()
        trim_memory()

    max_seen_eval = len(seen_set) if smoke_test else min(30, len(seen_set))
    seen_eval_assigned: set[int] = set()
    for ci in range(len(split_list) - 1, -1, -1):
        if split_list[ci] == 0:
            sid = spk_idx_list[ci]
            if sid not in seen_eval_assigned and spk_clip_counts[spk_names[sid]] >= 2:
                split_list[ci] = 1
                seen_eval_assigned.add(sid)
                if len(seen_eval_assigned) >= max_seen_eval:
                    break

    bin_to_npy(out_dir / "ids.bin", out_dir / "ids.npy", np.int32, (total_phonemes,))
    bin_to_npy(out_dir / "log_f0.bin", out_dir / "log_f0.npy", np.float32, (total_frames,))
    bin_to_npy(out_dir / "voicing.bin", out_dir / "voicing.npy", np.float32, (total_frames,))
    bin_to_npy(out_dir / "mcep.bin", out_dir / "mcep.npy", np.float16, (total_frames, N_MCEP))
    bin_to_npy(out_dir / "bap.bin", out_dir / "bap.npy", np.float16, (total_frames, N_BAP))

    n_clips = len(clip_embs_list)
    n_spks = len(spk_names)
    clip_embs = np.stack(clip_embs_list, axis=0).astype(np.float32)
    spk_embs = np.zeros((n_spks, VOICE_DIM), dtype=np.float32)
    for sid in range(n_spks):
        v = spk_emb_sums[sid]
        spk_embs[sid] = (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)

    np.save(out_dir / "clip_embs.npy", clip_embs)
    np.save(out_dir / "spk_embs.npy", spk_embs)
    np.save(out_dir / "speaker_id.npy", np.asarray(spk_idx_list, dtype=np.int32))
    np.save(out_dir / "split.npy", np.asarray(split_list, dtype=np.int8))
    np.save(out_dir / "phoneme_offsets.npy", np.asarray(phoneme_offsets, dtype=np.int32))
    np.save(out_dir / "frame_offsets.npy", np.asarray(frame_offsets, dtype=np.int32))
    np.save(out_dir / "audio_offsets.npy", np.asarray(audio_off_list, dtype=np.int64))
    np.save(out_dir / "audio_lens.npy", np.asarray(audio_len_list, dtype=np.int32))
    np.save(out_dir / "pcm_lens.npy", np.asarray(pcm_nsamples_list, dtype=np.int32))

    # Global train normalization stats
    mcep_mmap = np.load(out_dir / "mcep.npy", mmap_mode="r")
    lf0_mmap = np.load(out_dir / "log_f0.npy", mmap_mode="r")
    voi_mmap = np.load(out_dir / "voicing.npy", mmap_mode="r")
    tr_lf0_sum = tr_lf0_sq = 0.0
    tr_v_cnt = tr_f_cnt = 0
    tr_mcep_sum = np.zeros(N_MCEP, dtype=np.float64)
    tr_mcep_sq = np.zeros(N_MCEP, dtype=np.float64)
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

    speakers_meta = [
        {
            "id": sid,
            "name": sname,
            "unseen": bool(spk_is_unseen[sid]),
            "n_clips": int(spk_clip_counts[sname]),
            "mean_f0_hz": round(float(spk_f0_sums[sid] / max(spk_f0_cnts[sid], 1)), 2),
            "mean_phonemes_per_sec": round(float(spk_rate_sums[sid] / max(spk_clip_counts[sname], 1)), 2),
        }
        for sid, sname in enumerate(spk_names)
    ]

    meta = {
        "dataset": LIBRITTS_REPO,
        "wespeaker_model": f"{WESPEAKER_REPO}/{WESPEAKER_FILE}",
        "vocab_size": 178,
        "pad_id": 178,
        "sample_rate": FS,
        "hop": HOP,
        "n_mcep": N_MCEP,
        "n_bap": N_BAP,
        "voice_dim": VOICE_DIM,
        "n_clips": n_clips,
        "n_train": sum(1 for s in split_list if s == 0),
        "n_seen_eval": sum(1 for s in split_list if s == 1),
        "n_unseen_eval": sum(1 for s in split_list if s == 2),
        "n_speakers_total": n_spks,
        "n_speakers_seen": len(seen_set),
        "n_speakers_unseen": len(unseen_set),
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
    return meta_path


class V04Dataset:
    """Memory-safe memmap + OGG/Vorbis seek+decode multi-speaker dataset for v0.4/v0.5."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.meta = json.loads((self.data_dir / "meta.json").read_text(encoding="utf-8"))
        self.ids = np.load(self.data_dir / "ids.npy", mmap_mode="r")
        self.log_f0 = np.load(self.data_dir / "log_f0.npy", mmap_mode="r")
        self.voicing = np.load(self.data_dir / "voicing.npy", mmap_mode="r")
        self.mcep = np.load(self.data_dir / "mcep.npy", mmap_mode="r")
        self.bap = np.load(self.data_dir / "bap.npy", mmap_mode="r")
        self.clip_embs = np.load(self.data_dir / "clip_embs.npy")
        self.spk_embs = np.load(self.data_dir / "spk_embs.npy")
        self.speaker_id = np.load(self.data_dir / "speaker_id.npy")
        self.split = np.load(self.data_dir / "split.npy")
        self.p_offs = np.load(self.data_dir / "phoneme_offsets.npy")
        self.f_offs = np.load(self.data_dir / "frame_offsets.npy")
        self.a_offs = np.load(self.data_dir / "audio_offsets.npy")
        self.a_lens = np.load(self.data_dir / "audio_lens.npy")
        self.pcm_lens = np.load(self.data_dir / "pcm_lens.npy")
        self.ogg_file = open(self.data_dir / "audio.ogg.bin", "rb")

        self.train_idx = np.where(self.split == 0)[0]
        self.seen_eval_idx = np.where(self.split == 1)[0]
        self.unseen_eval_idx = np.where(self.split == 2)[0]

        tr_spks = self.speaker_id[self.train_idx]
        uniq, cnts = np.unique(tr_spks, return_counts=True)
        cnt_map = {int(u): int(c) for u, c in zip(uniq, cnts)}
        w = np.array([1.0 / max(cnt_map[int(s)], 1) for s in tr_spks], dtype=np.float64)
        self.balanced_probs = w / max(w.sum(), 1e-12)

    def get_clip(self, ci: int) -> dict[str, Any]:
        p0, p1 = int(self.p_offs[ci]), int(self.p_offs[ci + 1])
        f0, f1 = int(self.f_offs[ci]), int(self.f_offs[ci + 1])
        sid = int(self.speaker_id[ci])
        return {
            "ci": ci,
            "speaker_id": sid,
            "ids": np.array(self.ids[p0:p1], dtype=np.int64),
            "lf0": np.array(self.log_f0[f0:f1], dtype=np.float32),
            "v": np.array(self.voicing[f0:f1], dtype=np.float32),
            "mcep": np.array(self.mcep[f0:f1], dtype=np.float32),
            "bap": np.array(self.bap[f0:f1], dtype=np.float32),
            "clip_emb": self.clip_embs[ci].astype(np.float32),
            "spk_emb": self.spk_embs[sid].astype(np.float32),
            "a_off": int(self.a_offs[ci]),
            "a_len": int(self.a_lens[ci]),
            "pcm_len": int(self.pcm_lens[ci]),
        }

    def read_pcm_slice(self, a_off: int, a_len: int, start_sample: int, n_samples: int) -> np.ndarray:
        import soundfile as sf

        self.ogg_file.seek(a_off)
        raw = self.ogg_file.read(a_len)
        wav, _ = sf.read(io.BytesIO(raw), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        end = start_sample + n_samples
        if len(wav) >= end:
            return wav[start_sample:end].astype(np.float32)
        out = np.zeros((n_samples,), dtype=np.float32)
        avail = max(0, len(wav) - start_sample)
        if avail > 0:
            out[:avail] = wav[start_sample : start_sample + avail]
        return out

    def close(self) -> None:
        self.ogg_file.close()


class FeatureMemmapDataset:
    """Memory-mapped 8-voice Kokoro-style dataset loader for v0.2/v0.3 training."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.ids = np.load(self.data_dir / "ids.npy", mmap_mode="r")
        self.durs = np.load(self.data_dir / "durs.npy", mmap_mode="r")
        self.log_f0 = np.load(self.data_dir / "log_f0.npy", mmap_mode="r")
        self.voicing = np.load(self.data_dir / "voicing.npy", mmap_mode="r")
        self.mcep = np.load(self.data_dir / "mcep.npy", mmap_mode="r")
        self.bap = np.load(self.data_dir / "bap.npy", mmap_mode="r")
        self.voice_id = np.load(self.data_dir / "voice_id.npy")
        self.split = np.load(self.data_dir / "split.npy")
        self.p_offs = np.load(self.data_dir / "phoneme_offsets.npy")
        self.f_offs = np.load(self.data_dir / "frame_offsets.npy")
        self.pcm_offs = np.load(self.data_dir / "pcm_offsets.npy")
        self.pcm_lens = np.load(self.data_dir / "pcm_lens.npy")
        self.pcm_file = open(self.data_dir / "audio.pcm.i16", "rb", buffering=0)

        self.train_idx = np.where(self.split == 0)[0]
        self.eval_idx = np.where(self.split == 1)[0]

    def get_clip(self, ci: int) -> dict[str, Any]:
        p0, p1 = int(self.p_offs[ci]), int(self.p_offs[ci + 1])
        f0, f1 = int(self.f_offs[ci]), int(self.f_offs[ci + 1])
        return {
            "ci": ci,
            "voice_id": int(self.voice_id[ci]),
            "ids": np.array(self.ids[p0:p1], dtype=np.int64),
            "durs": np.array(self.durs[p0:p1], dtype=np.int64),
            "lf0": np.array(self.log_f0[f0:f1], dtype=np.float32),
            "v": np.array(self.voicing[f0:f1], dtype=np.float32),
            "mcep": np.array(self.mcep[f0:f1], dtype=np.float32),
            "bap": np.array(self.bap[f0:f1], dtype=np.float32),
            "pcm_offset": int(self.pcm_offs[ci]),
            "pcm_len": int(self.pcm_lens[ci]),
        }

    def read_pcm(self, pcm_offset: int, pcm_len: int, start: int, n_samples: int) -> np.ndarray:
        out = np.zeros((n_samples,), dtype=np.float32)
        avail = max(0, min(n_samples, pcm_len - start))
        if avail > 0:
            self.pcm_file.seek((pcm_offset + start) * 2)
            raw = self.pcm_file.read(avail * 2)
            out[:avail] = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return out

    def close(self) -> None:
        self.pcm_file.close()


def uniform_durations(length: int, total_frames: int) -> np.ndarray:
    """Fallback uniform integer durations >= 1 summing to total_frames."""
    base = max(1, total_frames // max(length, 1))
    rem = max(0, total_frames - base * length)
    d = np.full((length,), base, dtype=np.int32)
    d[:rem] += 1
    return d


def build_pos_from_durs(durs: np.ndarray, start_f: int, crop_f: int) -> tuple[np.ndarray, np.ndarray]:
    """Build phoneme-to-frame map [crop_f] and 6D positional features [crop_f, 6] for a frame slice."""
    total_f = int(durs.sum())
    p2f = np.repeat(np.arange(len(durs), dtype=np.int64), durs)
    starts = np.cumsum(durs) - durs
    j_within = np.arange(total_f, dtype=np.float32) - starts[p2f].astype(np.float32)
    dur_f = durs[p2f].astype(np.float32)
    frac = np.where(dur_f > 1.0, j_within / np.maximum(dur_f - 1.0, 1.0), 0.5)
    pos_start = np.minimum(j_within, 10.0) / 10.0
    pos_end = np.minimum(dur_f - 1.0 - j_within, 10.0) / 10.0
    log_dur = np.log(np.maximum(dur_f, 1.0))
    stream_pos = np.tanh(np.arange(total_f, dtype=np.float32) / 150.0)
    pos = np.stack([frac, frac * frac, pos_start, pos_end, log_dur, stream_pos], axis=-1).astype(np.float32)

    end_f = start_f + crop_f
    if end_f <= total_f:
        return p2f[start_f:end_f], pos[start_f:end_f]
    p2f_out = np.full((crop_f,), p2f[-1], dtype=np.int64)
    pos_out = np.zeros((crop_f, 6), dtype=np.float32)
    avail = max(0, total_f - start_f)
    if avail > 0:
        p2f_out[:avail] = p2f[start_f : start_f + avail]
        pos_out[:avail] = pos[start_f : start_f + avail]
    return p2f_out, pos_out


def augment_voice_vec(
    clip_emb: np.ndarray, spk_emb: np.ndarray, rng: np.random.Generator, noise_std: float = 0.03
) -> np.ndarray:
    """Mix clip embedding & speaker centroid + Gaussian noise + L2-renorm for zero-shot robustness."""
    alpha = float(rng.uniform(0.3, 1.0))
    v = alpha * clip_emb + (1.0 - alpha) * spk_emb
    if noise_std > 0.0:
        v = v + rng.normal(0.0, noise_std, size=v.shape).astype(np.float32)
    v = v / (float(np.linalg.norm(v)) + 1e-12)
    return v.astype(np.float32)


def prepare_full_batch(
    ds: V04Dataset,
    cids: np.ndarray,
    pad_id: int,
    lf0_mean: float,
    lf0_std: float,
    mcep_mean: np.ndarray,
    mcep_std: np.ndarray,
    rng: np.random.Generator,
    noise_std: float = 0.02,
) -> dict[str, Any]:
    """Collate full clips for MASAligner + padded encoder/acoustic tensors."""
    clips = [ds.get_clip(int(ci)) for ci in cids]
    bsz = len(clips)
    l_max = max(len(c["ids"]) for c in clips)
    t_max = max(len(c["lf0"]) for c in clips)

    ids = torch.full((bsz, l_max), pad_id, dtype=torch.long)
    p_mask = torch.zeros((bsz, l_max), dtype=torch.float32)
    p_lens = torch.zeros((bsz,), dtype=torch.long)
    f_lens = torch.zeros((bsz,), dtype=torch.long)
    ac_feats = torch.zeros((bsz, t_max, N_MCEP + 2), dtype=torch.float32)
    voice_vecs = np.zeros((bsz, VOICE_DIM), dtype=np.float32)

    for bi, c in enumerate(clips):
        l_i = len(c["ids"])
        t_i = len(c["lf0"])
        ids[bi, :l_i] = torch.from_numpy(c["ids"])
        p_mask[bi, :l_i] = 1.0
        p_lens[bi] = l_i
        f_lens[bi] = t_i
        m_norm = (c["mcep"] - mcep_mean[None, :]) / np.maximum(mcep_std[None, :], 1e-4)
        l_norm = ((c["lf0"] - lf0_mean) / max(lf0_std, 1e-4))[:, None]
        v_ch = c["v"][:, None]
        ac_feats[bi, :t_i] = torch.from_numpy(np.concatenate([m_norm, l_norm, v_ch], axis=-1).astype(np.float32))
        voice_vecs[bi] = augment_voice_vec(c["clip_emb"], c["spk_emb"], rng, noise_std=noise_std)

    return {
        "clips": clips,
        "ids": ids,
        "p_mask": p_mask,
        "p_lens": p_lens,
        "f_lens": f_lens,
        "ac_feats": ac_feats,
        "voice_vec": torch.from_numpy(voice_vecs),
    }


def build_crop_tensors(
    ds: V04Dataset,
    clips: list[dict[str, Any]],
    durs_list: list[np.ndarray],
    crop_f: int,
    lf0_mean: float,
    rng: np.random.Generator,
) -> dict[str, torch.Tensor]:
    """Slice random crop_f frames + aligned OGG audio for vocoder/E2E training."""
    bsz = len(clips)
    p2f = torch.zeros((bsz, crop_f), dtype=torch.long)
    pos = torch.zeros((bsz, crop_f, 6), dtype=torch.float32)
    f_mask = torch.zeros((bsz, crop_f), dtype=torch.float32)
    lf0 = torch.full((bsz, crop_f), lf0_mean, dtype=torch.float32)
    voi = torch.zeros((bsz, crop_f), dtype=torch.float32)
    mcep = torch.zeros((bsz, crop_f, N_MCEP), dtype=torch.float32)
    bap = torch.ones((bsz, crop_f, N_BAP), dtype=torch.float32)
    wav = torch.zeros((bsz, crop_f * HOP), dtype=torch.float32)

    for bi, (c, durs) in enumerate(zip(clips, durs_list)):
        t_i = len(c["lf0"])
        s = int(rng.integers(0, t_i - crop_f + 1)) if t_i > crop_f else 0
        avail = min(crop_f, t_i - s)
        p2f_i, pos_i = build_pos_from_durs(durs, s, crop_f)
        p2f[bi] = torch.from_numpy(p2f_i)
        pos[bi] = torch.from_numpy(pos_i)
        f_mask[bi, :avail] = 1.0
        lf0[bi, :avail] = torch.from_numpy(c["lf0"][s : s + avail])
        voi[bi, :avail] = torch.from_numpy(c["v"][s : s + avail])
        mcep[bi, :avail] = torch.from_numpy(c["mcep"][s : s + avail])
        bap[bi, :avail] = torch.from_numpy(c["bap"][s : s + avail])
        pcm = ds.read_pcm_slice(c["a_off"], c["a_len"], s * HOP, crop_f * HOP)
        wav[bi] = torch.from_numpy(pcm)

    return {
        "p2f": p2f,
        "pos": pos,
        "f_mask": f_mask,
        "lf0": lf0,
        "v": voi,
        "mcep": mcep,
        "bap": bap,
        "wav": wav,
    }


def sample_gt_voc_batch(
    ds: V04Dataset,
    cids: np.ndarray,
    crop_f: int,
    lf0_mean: float,
    rng: np.random.Generator,
    noise_std: float = 0.03,
) -> dict[str, torch.Tensor]:
    """Build a GT-feature crop batch for Stage-0 vocoder pretraining."""
    bs = len(cids)
    lf0_b = torch.full((bs, crop_f), float(lf0_mean), dtype=torch.float32)
    v_b = torch.zeros((bs, crop_f), dtype=torch.float32)
    mcep_b = torch.zeros((bs, crop_f, N_MCEP), dtype=torch.float32)
    bap_b = torch.full((bs, crop_f, N_BAP), 0.5, dtype=torch.float32)
    wav_b = torch.zeros((bs, crop_f * HOP), dtype=torch.float32)
    vv_b = torch.zeros((bs, VOICE_DIM), dtype=torch.float32)

    for bi, ci in enumerate(cids):
        c = ds.get_clip(int(ci))
        t_i = len(c["lf0"])
        start_f = int(rng.integers(0, t_i - crop_f + 1)) if t_i > crop_f else 0
        end_f = min(t_i, start_f + crop_f)
        cf = end_f - start_f

        lf0_b[bi, :cf] = torch.from_numpy(c["lf0"][start_f:end_f].copy())
        v_b[bi, :cf] = torch.from_numpy(c["v"][start_f:end_f].copy())
        mcep_b[bi, :cf] = torch.from_numpy(c["mcep"][start_f:end_f].copy())
        bap_b[bi, :cf] = torch.from_numpy(c["bap"][start_f:end_f].copy())

        wav_sl = ds.read_pcm_slice(c["a_off"], c["a_len"], start_f * HOP, crop_f * HOP)
        wav_b[bi, : len(wav_sl)] = torch.from_numpy(wav_sl.copy())

        vv = c["spk_emb"].astype(np.float32).copy()
        if noise_std > 0.0:
            vv = vv + rng.normal(0.0, noise_std, size=vv.shape).astype(np.float32)
            vv = vv / (float(np.linalg.norm(vv)) + 1e-12)
        vv_b[bi] = torch.from_numpy(vv)

    return {"lf0": lf0_b, "v": v_b, "mcep": mcep_b, "bap": bap_b, "wav": wav_b, "voice_vec": vv_b}


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract Chotu TTS multi-speaker acoustic + WeSpeaker dataset.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for memmap dataset.")
    ap.add_argument("--target-speakers", type=int, default=520)
    ap.add_argument("--clips-per-speaker", type=int, default=15)
    ap.add_argument("--unseen-speakers", type=int, default=10)
    ap.add_argument("--unseen-clips", type=int, default=4)
    ap.add_argument("--min-dur", type=float, default=2.0)
    ap.add_argument("--max-dur", type=float, default=9.0)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    extract_dataset(
        out_dir=args.out_dir,
        target_speakers=args.target_speakers,
        clips_per_speaker=args.clips_per_speaker,
        unseen_speakers=args.unseen_speakers,
        unseen_clips=args.unseen_clips,
        min_dur_s=args.min_dur,
        max_dur_s=args.max_dur,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()
