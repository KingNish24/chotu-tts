"""Manifest-backed dataset for Chotu-TTS v0.3 predictor training.

Manifest format (JSONL, one row per sample):
    {"id": "...", "text": "...", "audio_path": "...", "feat_path": "...npz", "spk_id": 0}

Feature npz contract (produced by data/extract_features.py):
    ids      int64   [P]        phoneme ids
    spk_id   int      scalar   speaker/voice index
    durs     int64   [P]        duration in 80 Hz frames per phoneme
    mcep     float32 [T, 48]
    bap      float32 [T, 5]
    log_f0   float32 [T]
    voicing  float32 [T]
    energy   float32 [T]
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from threading import Thread
from typing import Any, Callable, Iterator

import numpy as np
import torch

PAD_ID = 178
N_POS_FEAT = 6
HOP_80HZ = 300  # samples per 80 Hz frame at 24 kHz


@dataclass
class Sample:
    ids: np.ndarray
    spk_id: int
    durs: np.ndarray
    mcep: np.ndarray
    bap: np.ndarray
    log_f0: np.ndarray
    voicing: np.ndarray
    energy: np.ndarray

    @property
    def frames(self) -> int:
        return int(min(len(self.mcep), len(self.log_f0), len(self.energy), len(self.voicing)))


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


def load_sample(row: dict[str, Any]) -> Sample:
    feat_path = row.get("feat_path")
    if not feat_path:
        raise ValueError(
            f"Manifest row {row.get('id')!r} has no 'feat_path'. "
            "Run data/extract_features.py first."
        )
    with np.load(feat_path) as z:
        return Sample(
            ids=np.asarray(z["ids"], dtype=np.int64),
            spk_id=int(z["spk_id"]) if "spk_id" in z else int(row.get("spk_id", 0)),
            durs=np.asarray(z["durs"], dtype=np.int64),
            mcep=np.asarray(z["mcep"], dtype=np.float32),
            bap=np.asarray(z["bap"], dtype=np.float32),
            log_f0=np.asarray(z["log_f0"], dtype=np.float32),
            voicing=np.asarray(z["voicing"], dtype=np.float32),
            energy=np.asarray(z["energy"], dtype=np.float32),
        )


def frame_positions(durs: np.ndarray, start: int, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Map global frame indices to phoneme indices + 6 position features.

    Returns (phoneme_idx [n_frames], pos_feats [n_frames, 6]).
    """
    durs = np.clip(durs, 1, None).astype(np.int64)
    ends = np.cumsum(durs)
    starts = ends - durs
    frames = np.arange(start, start + n_frames, dtype=np.int64)

    phon = np.searchsorted(ends, frames, side="right")
    phon = np.clip(phon, 0, len(durs) - 1)
    j = (frames - starts[phon]).astype(np.float32)
    dur_f = durs[phon].astype(np.float32)

    frac = np.where(dur_f > 1.0, j / np.clip(dur_f - 1.0, 1.0, None), 0.5)
    pos_start = np.clip(j, 0, 10.0) / 10.0
    pos_end = np.clip(dur_f - 1.0 - j, 0, 10.0) / 10.0
    log_dur = np.log(dur_f)
    stream_pos = np.tanh(frames.astype(np.float32) / 300.0)
    pos = np.stack([frac, frac * frac, pos_start, pos_end, log_dur, stream_pos], axis=-1)
    return phon, pos.astype(np.float32)


def build_batch(
    rows: list[dict[str, Any]], crop_frames: int, rng: np.random.Generator
) -> dict[str, torch.Tensor]:
    samples = [load_sample(r) for r in rows]
    bsz = len(samples)
    max_p = max(len(s.ids) for s in samples)

    ids = torch.full((bsz, max_p), PAD_ID, dtype=torch.long)
    p_mask = torch.zeros((bsz, max_p), dtype=torch.float32)
    durs_t = torch.ones((bsz, max_p), dtype=torch.float32)
    spk = torch.zeros((bsz,), dtype=torch.long)

    p2f = torch.zeros((bsz, crop_frames), dtype=torch.long)
    pos = torch.zeros((bsz, crop_frames, N_POS_FEAT), dtype=torch.float32)
    f_mask = torch.zeros((bsz, crop_frames), dtype=torch.float32)
    starts = torch.zeros((bsz,), dtype=torch.long)
    mcep = torch.zeros((bsz, crop_frames, samples[0].mcep.shape[-1]), dtype=torch.float32)
    bap = torch.ones((bsz, crop_frames, samples[0].bap.shape[-1]), dtype=torch.float32)
    lf0 = torch.zeros((bsz, crop_frames), dtype=torch.float32)
    voi = torch.zeros((bsz, crop_frames), dtype=torch.float32)
    energy = torch.zeros((bsz, crop_frames), dtype=torch.float32)

    for bi, s in enumerate(samples):
        p_len = len(s.ids)
        ids[bi, :p_len] = torch.from_numpy(s.ids)
        p_mask[bi, :p_len] = 1.0
        durs_t[bi, :p_len] = torch.from_numpy(s.durs.astype(np.float32))
        spk[bi] = s.spk_id

        t_len = s.frames
        start = int(rng.integers(0, max(1, t_len - crop_frames + 1))) if t_len > crop_frames else 0
        starts[bi] = start
        avail = min(crop_frames, max(0, t_len - start))
        if avail <= 0:
            continue
        phon, pos_f = frame_positions(s.durs, start, avail)
        p2f[bi, :avail] = torch.from_numpy(phon)
        pos[bi, :avail] = torch.from_numpy(pos_f)
        f_mask[bi, :avail] = 1.0
        mcep[bi, :avail] = torch.from_numpy(s.mcep[start : start + avail])
        bap[bi, :avail] = torch.from_numpy(s.bap[start : start + avail])
        lf0[bi, :avail] = torch.from_numpy(s.log_f0[start : start + avail])
        voi[bi, :avail] = torch.from_numpy(s.voicing[start : start + avail])
        energy[bi, :avail] = torch.from_numpy(s.energy[start : start + avail])

    return {
        "ids": ids,
        "p_mask": p_mask,
        "durs": durs_t,
        "spk": spk,
        "p2f": p2f,
        "pos": pos,
        "f_mask": f_mask,
        "mcep": mcep,
        "bap": bap,
        "lf0": lf0,
        "voi": voi,
        "energy": energy,
        "starts": starts,
    }


def build_vocoder_batch(
    rows: list[dict[str, Any]], crop_frames: int, rng: np.random.Generator
) -> dict[str, torch.Tensor]:
    """Like build_batch, but also crops the ground-truth waveform (for vocoder GAN)."""
    import soundfile as sf

    batch = build_batch(rows, crop_frames, rng)
    wavs = []
    max_len = crop_frames * HOP_80HZ
    starts = batch["starts"]
    for bi, row in enumerate(rows):
        audio_path = row.get("audio_path")
        if not audio_path:
            raise ValueError(f"Manifest row {row.get('id')!r} has no 'audio_path' (needed for vocoder training).")
        wav, sr = sf.read(str(audio_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != 24000:
            raise ValueError(f"{audio_path}: expected 24000 Hz, got {sr}")
        # Same region as the feature crop, so waveform and features align.
        s = int(starts[bi]) * HOP_80HZ
        wav = wav[s : s + max_len]
        if len(wav) < max_len:
            wav = np.pad(wav, (0, max_len - len(wav)))
        wavs.append(wav.astype(np.float32))
    batch["wav"] = torch.from_numpy(np.stack(wavs))
    return batch


def prefetch(make: Callable[[], Any], depth: int = 3) -> Iterator[Any]:
    """Yield make() forever, building the next items on a background thread.

    One thread calls make() in order, so a seeded generator inside it yields the
    same batches as calling it inline.
    """
    queue: Queue = Queue(maxsize=depth)

    def work() -> None:
        while True:
            try:
                item = (make(), None)
            except BaseException as e:  # noqa: BLE001 - re-raised in the training loop
                item = (None, e)
            queue.put(item)
            if item[1] is not None:
                return

    Thread(target=work, daemon=True).start()
    while True:
        value, error = queue.get()
        if error is not None:
            raise error
        yield value
