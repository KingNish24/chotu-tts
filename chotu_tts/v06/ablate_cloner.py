"""Phase 1 ablation trainer for Chotu TTS v0.6 voice cloners (Arm A vs Arm B).

Trains either `AlkoveHybridCloner` (Arm A) or `CustomConvNeXtCloner` (Arm B)
against a frozen `ChotuV05Model` FiLM teacher using same-speaker,
different-utterance pairs, evaluates on held-out unseen speakers, and writes
`ablation_results.json`.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from chotu_tts.models.v05 import ChotuV05Config, ChotuV05Model
from chotu_tts.v06.cloner import (
    AlkoveHybridCloner,
    ClonerOutput,
    CustomConvNeXtCloner,
    FrozenV05FiLMBridge,
    MelF0FeatureExtractor,
)
from chotu_tts.v06.export_cloner import export_cloner_onnx
from chotu_tts.v06.voicepack import PROSODY_DIM, SPK_ID_DIM

AUDIO_EXTS = {".wav", ".flac", ".ogg"}
VOICE_VEC_DIM = 256


@dataclass
class AblationConfig:
    """Configuration for v0.6 Arm A vs Arm B voice-cloner ablation."""

    arm: str = "both"
    data_dir: str = ""
    v05_ckpt: str = ""
    alkove_cache: str = ""
    out_dir: str = "runs/v06_ablation"
    hours: float = 2.0
    batch_size: int = 8
    lr: float = 1e-3
    seed: int = 42
    smoke_test: bool = False
    max_steps: int = 0


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _deterministic_unit_vec(key: str, dim: int, salt: int) -> np.ndarray:
    seed = (hash((key, salt)) & 0xFFFFFFFF)
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    norm = float(np.linalg.norm(vec)) + 1e-8
    return vec / norm


def _postprocess_wav(
    wav: np.ndarray,
    sr: int,
    sample_rate: int,
    clip_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != sample_rate and len(wav) > 0:
        from scipy.signal import resample_poly

        gcd = math.gcd(int(sr), int(sample_rate))
        wav = resample_poly(wav, sample_rate // gcd, sr // gcd).astype(np.float32)

    if len(wav) >= clip_samples:
        start = int(rng.integers(0, len(wav) - clip_samples + 1))
        wav = wav[start : start + clip_samples]
    else:
        wav = np.pad(wav, (0, clip_samples - len(wav)), mode="constant")
    return wav.astype(np.float32, copy=False)


def _load_audio_clip(path: Path, sample_rate: int, clip_samples: int, rng: np.random.Generator) -> np.ndarray:
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return _postprocess_wav(wav, int(sr), sample_rate, clip_samples, rng)


def _decode_audio_bytes(
    raw_bytes: bytes,
    sample_rate: int,
    clip_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    import soundfile as sf

    wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    return _postprocess_wav(wav, int(sr), sample_rate, clip_samples, rng)


def _synth_speaker_utterance(
    spk_idx: int,
    utt_idx: int,
    sample_rate: int,
    clip_samples: int,
) -> np.ndarray:
    """Generate a deterministic harmonic speech-like clip for a synthetic speaker."""
    rng = np.random.default_rng(10_000 + spk_idx * 97 + utt_idx * 13)
    t = np.arange(clip_samples, dtype=np.float32) / float(sample_rate)

    base_f0 = 95.0 + (spk_idx % 12) * 16.0
    vibrato = 1.0 + 0.04 * np.sin(2.0 * np.pi * (3.0 + (utt_idx % 4)) * t)
    phase = 2.0 * np.pi * np.cumsum(base_f0 * vibrato) / float(sample_rate)
    phase_offset = float(rng.uniform(0.0, 2.0 * np.pi))

    sig = (
        0.55 * np.sin(phase + phase_offset)
        + 0.25 * np.sin(2.0 * phase + 0.3 * spk_idx)
        + 0.12 * np.sin(3.0 * phase + 0.7 * utt_idx)
    )
    syllable_rate = 2.5 + 0.5 * ((spk_idx + utt_idx) % 5)
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * syllable_rate * t + float(rng.uniform(0.0, np.pi)))
    noise = 0.02 * rng.standard_normal(clip_samples).astype(np.float32)
    return (0.4 * sig * env + noise).astype(np.float32)


class SameSpeakerPairDataset(Dataset):
    """Pairs `(ref_clip, target_clip)` from the same speaker, different utterance.

    Supports:
      1. Packed `v04_data` format (`audio.ogg.bin`, `audio_offsets.npy`, `audio_lens.npy`,
         `speaker_id.npy`, `split.npy`, `clip_embs.npy`/`spk_embs.npy`, `alkove_clip_embs.npy`).
         Uses `split == 0` for `"train"` (seen speakers) and `split == 2` for `"val"` (unseen speakers).
      2. LibriTTS-R directory layouts (`<data_dir>/<speaker_id>/**/*.wav`).
      3. Fast deterministic synthetic fallback for `--smoke-test`.
    """

    def __init__(
        self,
        data_dir: str | Path = "",
        alkove_cache: str | Path = "",
        split: str = "train",
        sample_rate: int = 16000,
        clip_samples: int = 48000,
        smoke_test: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.split = split
        self.sample_rate = int(sample_rate)
        self.clip_samples = int(clip_samples)
        self.smoke_test = bool(smoke_test)
        self.alkove_cache = Path(alkove_cache) if alkove_cache else None
        self.seed = int(seed)

        self._speaker_files: dict[str, list[Path]] = {}
        self._speaker_ids: list[str] = []
        self._pairs: list[tuple[str, int, int]] = []
        self._mode: str = "synthetic"
        self._use_synthetic = True

        # Packed v04_data fields
        self._ogg_path: Path | None = None
        self._audio_offsets: np.ndarray | None = None
        self._audio_lens: np.ndarray | None = None
        self._speaker_id_arr: np.ndarray | None = None
        self._spk_to_clips: dict[int, list[int]] = {}
        self._clip_embs: np.ndarray | None = None
        self._spk_embs: np.ndarray | None = None
        self._alkove_clip_embs: np.ndarray | None = None
        self._train_rng = np.random.default_rng(self.seed + (0 if split == "train" else 99991))

        if not self.smoke_test and data_dir:
            root = Path(data_dir)
            if root.is_dir():
                if self._has_v04_packed_files(root):
                    self._load_v04_packed(root)
                else:
                    self._scan_real_dataset(root)

        if self._use_synthetic:
            self._build_synthetic_split()

    @staticmethod
    def _has_v04_packed_files(root: Path) -> bool:
        required = (
            "audio.ogg.bin",
            "audio_offsets.npy",
            "audio_lens.npy",
            "speaker_id.npy",
            "split.npy",
        )
        return all((root / name).is_file() for name in required)

    @staticmethod
    def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        return arr / np.maximum(norms, 1e-8)

    def _load_v04_packed(self, root: Path) -> None:
        self._ogg_path = root / "audio.ogg.bin"
        self._audio_offsets = np.load(root / "audio_offsets.npy")
        self._audio_lens = np.load(root / "audio_lens.npy")
        self._speaker_id_arr = np.load(root / "speaker_id.npy")
        split_arr = np.load(root / "split.npy")

        n_clips = int(self._audio_offsets.shape[0])
        clip_embs_path = root / "clip_embs.npy"
        spk_embs_path = root / "spk_embs.npy"
        if spk_embs_path.is_file():
            self._spk_embs = self._l2_normalize_rows(np.load(spk_embs_path))
        if clip_embs_path.is_file():
            self._clip_embs = self._l2_normalize_rows(np.load(clip_embs_path))
        if self._spk_embs is None and self._clip_embs is None:
            raise FileNotFoundError(
                f"Expected clip_embs.npy or spk_embs.npy in packed v04_data dir: {root}"
            )

        alkove_path: Path | None = None
        if self.alkove_cache is not None:
            if self.alkove_cache.is_file():
                alkove_path = self.alkove_cache
            elif (self.alkove_cache / "alkove_clip_embs.npy").is_file():
                alkove_path = self.alkove_cache / "alkove_clip_embs.npy"
            else:
                raise FileNotFoundError(f"alkove_cache not found: {self.alkove_cache}")
        elif (root / "alkove_clip_embs.npy").is_file():
            alkove_path = root / "alkove_clip_embs.npy"

        if alkove_path is None:
            raise FileNotFoundError(
                f"Expected alkove_clip_embs.npy in {root} or via --alkove-cache"
            )
        alkove_arr = np.load(alkove_path)
        if alkove_arr.shape != (n_clips, SPK_ID_DIM):
            raise ValueError(
                f"alkove_clip_embs shape {alkove_arr.shape} != expected ({n_clips}, {SPK_ID_DIM})"
            )
        if np.isnan(alkove_arr).any():
            raise ValueError(f"alkove_clip_embs contains NaNs: {alkove_path}")
        self._alkove_clip_embs = self._l2_normalize_rows(alkove_arr)

        target_split = 0 if self.split == "train" else 2
        clip_indices = np.where(split_arr == target_split)[0]
        spk_to_clips: dict[int, list[int]] = {}
        for ci in clip_indices.tolist():
            spk_int = int(self._speaker_id_arr[ci])
            spk_to_clips.setdefault(spk_int, []).append(ci)

        valid_spks = sorted(s for s, clips in spk_to_clips.items() if len(clips) >= 2)
        if not valid_spks:
            raise ValueError(
                f"No speakers with >= 2 clips found for split={self.split!r} (code {target_split}) in {root}"
            )

        self._spk_to_clips = {s: spk_to_clips[s] for s in valid_spks}
        self._speaker_ids = [f"spk_{s:04d}" for s in valid_spks]
        self._pairs = []
        for s in valid_spks:
            clips = self._spk_to_clips[s]
            spk_str = f"spk_{s:04d}"
            n_c = len(clips)
            for i in range(n_c):
                ref_ci = clips[i]
                tgt_ci = clips[(i + 1) % n_c]
                self._pairs.append((spk_str, ref_ci, tgt_ci))

        self._mode = "v04_packed"
        self._use_synthetic = False

    def _scan_real_dataset(self, root: Path) -> None:
        spk_map: dict[str, list[Path]] = {}
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in AUDIO_EXTS:
                rel = path.relative_to(root)
                spk_id = rel.parts[0] if len(rel.parts) > 1 else path.stem.split("_")[0]
                spk_map.setdefault(spk_id, []).append(path)

        valid_spks = sorted(s for s, files in spk_map.items() if len(files) >= 2)
        if len(valid_spks) < 2:
            return

        rng = random.Random(self.seed)
        shuffled = list(valid_spks)
        rng.shuffle(shuffled)
        n_val = max(1, int(round(0.1 * len(shuffled))))
        selected = shuffled[:n_val] if self.split == "val" else shuffled[n_val:]
        if not selected:
            selected = shuffled[:1]

        self._speaker_ids = sorted(selected)
        self._speaker_files = {s: spk_map[s] for s in self._speaker_ids}
        self._pairs = []
        for spk in self._speaker_ids:
            n_files = len(self._speaker_files[spk])
            for i in range(n_files):
                j = (i + 1) % n_files
                self._pairs.append((spk, i, j))
        self._mode = "directory"
        self._use_synthetic = False

    def _build_synthetic_split(self) -> None:
        spk_indices = list(range(0, 6)) if self.split == "train" else list(range(6, 8))
        utts_per_spk = 4
        self._speaker_ids = [f"synth_spk_{i:03d}" for i in spk_indices]
        self._pairs = []
        for spk in self._speaker_ids:
            for i in range(utts_per_spk):
                j = (i + 1) % utts_per_spk
                self._pairs.append((spk, i, j))
        self._mode = "synthetic"
        self._use_synthetic = True

    def _load_cached_vec(self, spk_id: str, suffix: str, dim: int, salt: int) -> np.ndarray:
        if self.alkove_cache is not None and self.alkove_cache.is_dir():
            npy_path = self.alkove_cache / f"{spk_id}{suffix}.npy"
            if npy_path.is_file():
                arr = np.load(npy_path).astype(np.float32).reshape(-1)
                if arr.shape[0] == dim:
                    norm = float(np.linalg.norm(arr)) + 1e-8
                    return arr / norm
        return _deterministic_unit_vec(spk_id, dim=dim, salt=salt)

    def _read_packed_clip(self, clip_idx: int, rng: np.random.Generator) -> np.ndarray:
        assert self._ogg_path is not None
        assert self._audio_offsets is not None
        assert self._audio_lens is not None
        offset = int(self._audio_offsets[clip_idx])
        length = int(self._audio_lens[clip_idx])
        with self._ogg_path.open("rb") as f:
            f.seek(offset)
            raw_bytes = f.read(length)
        return _decode_audio_bytes(raw_bytes, self.sample_rate, self.clip_samples, rng)

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        spk_id, ref_i, tgt_i = self._pairs[idx]
        if self._mode == "v04_packed":
            assert self._speaker_id_arr is not None
            assert self._alkove_clip_embs is not None
            spk_int = int(self._speaker_id_arr[ref_i])
            if self.split == "train":
                clips = self._spk_to_clips[spk_int]
                if len(clips) > 1:
                    cand = clips[int(self._train_rng.integers(0, len(clips)))]
                    if cand == ref_i:
                        cand = tgt_i
                    tgt_i = cand
                rng = self._train_rng
            else:
                rng = np.random.default_rng(self.seed + idx)

            ref_wav = self._read_packed_clip(ref_i, rng)
            tgt_wav = self._read_packed_clip(tgt_i, rng)

            if self._spk_embs is not None:
                voice_vec = self._spk_embs[spk_int]
            else:
                assert self._clip_embs is not None
                voice_vec = self._clip_embs[tgt_i]
            alkove_emb = self._alkove_clip_embs[ref_i]
        elif self._mode == "synthetic":
            spk_num = int(spk_id.rsplit("_", 1)[-1])
            ref_wav = _synth_speaker_utterance(spk_num, ref_i, self.sample_rate, self.clip_samples)
            tgt_wav = _synth_speaker_utterance(spk_num, tgt_i, self.sample_rate, self.clip_samples)
            voice_vec = self._load_cached_vec(spk_id, "_wespeaker", VOICE_VEC_DIM, salt=101)
            alkove_emb = self._load_cached_vec(spk_id, "_alkove", SPK_ID_DIM, salt=202)
        else:
            files = self._speaker_files[spk_id]
            rng = np.random.default_rng(self.seed + idx)
            ref_wav = _load_audio_clip(files[ref_i], self.sample_rate, self.clip_samples, rng)
            tgt_wav = _load_audio_clip(files[tgt_i], self.sample_rate, self.clip_samples, rng)
            voice_vec = self._load_cached_vec(spk_id, "_wespeaker", VOICE_VEC_DIM, salt=101)
            alkove_emb = self._load_cached_vec(spk_id, "_alkove", SPK_ID_DIM, salt=202)

        return {
            "speaker_id": spk_id,
            "ref_wav": torch.from_numpy(ref_wav),
            "target_wav": torch.from_numpy(tgt_wav),
            "voice_vec": torch.from_numpy(np.ascontiguousarray(voice_vec, dtype=np.float32)),
            "alkove_emb": torch.from_numpy(np.ascontiguousarray(alkove_emb, dtype=np.float32)),
        }


def _extract_features_and_prosody(
    extractor: MelF0FeatureExtractor,
    wav: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `MelF0FeatureExtractor` and return `(mel_f0_feats, prosody_stats [B, 16])`."""
    res = extractor(wav)
    if isinstance(res, tuple):
        feats = res[0]
        prosody = res[1] if len(res) > 1 and isinstance(res[1], torch.Tensor) else None
    elif isinstance(res, dict):
        feats = res.get("feats", res.get("mel_f0"))
        prosody = res.get("prosody_stats", res.get("prosody"))
    else:
        feats = res
        prosody = None

    if prosody is None:
        if hasattr(extractor, "extract_prosody"):
            prosody = extractor.extract_prosody(wav)
        else:
            # Deterministic 16-d acoustic summary derived from extracted features.
            mean_c = feats.mean(dim=-1)
            std_c = feats.std(dim=-1, unbiased=False)
            summary = torch.cat([mean_c, std_c], dim=-1)
            if summary.shape[-1] >= PROSODY_DIM:
                prosody = summary[:, :PROSODY_DIM]
            else:
                pad = PROSODY_DIM - summary.shape[-1]
                prosody = F.pad(summary, (0, pad))
    return feats, prosody


def compute_cloner_losses(
    out: ClonerOutput,
    teacher_film: torch.Tensor,
    target_prosody: torch.Tensor,
    alkove_target: torch.Tensor | None = None,
    tts_loss: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute multi-objective Phase 1 voice-cloner training losses."""
    film_l1 = F.l1_loss(out.film_pack, teacher_film)
    film_cos_loss = (1.0 - F.cosine_similarity(out.film_pack, teacher_film, dim=-1)).mean()
    film_loss = film_l1 + film_cos_loss

    prosody_loss = F.mse_loss(out.prosody_stats, target_prosody)

    if alkove_target is not None:
        pred_spk = F.normalize(out.spk_id, dim=-1, eps=1e-8)
        tgt_spk = F.normalize(alkove_target, dim=-1, eps=1e-8)
        alkove_loss = (1.0 - F.cosine_similarity(pred_spk, tgt_spk, dim=-1)).mean()
    else:
        alkove_loss = out.film_pack.new_zeros(())

    tts_term = tts_loss if tts_loss is not None else out.film_pack.new_zeros(())
    total = film_loss + 0.5 * prosody_loss + alkove_loss + 0.25 * tts_term

    return {
        "total": total,
        "film_loss": film_loss,
        "film_l1": film_l1,
        "film_cos_loss": film_cos_loss,
        "prosody_loss": prosody_loss,
        "alkove_loss": alkove_loss,
        "tts_loss": tts_term,
    }


def _load_v05_teacher(v05_ckpt: str) -> ChotuV05Model:
    """Load a ChotuV05Model teacher checkpoint with strict weight verification."""
    if not v05_ckpt:
        return ChotuV05Model()

    ckpt_path = Path(v05_ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"v0.5 teacher checkpoint not found: {ckpt_path}")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "pred_state_dict" in state and "vocoder_state_dict" in state:
        cfg_kwargs: dict[str, Any] = {}
        valid_fields = {f.name for f in dataclasses.fields(ChotuV05Config)}
        pred_cfg = state.get("predictor_config") or {}
        for k, v in pred_cfg.items():
            if k in valid_fields:
                cfg_kwargs[k] = v
        voc_cfg = state.get("vocoder_config") or {}
        voc_map = {
            "dim": "voc_dim",
            "mid_dim": "voc_mid_dim",
            "head_mid": "head_mid",
            "latent_dim": "n_latent",
            "lookahead": "lookahead",
            "noise_bank_len": "noise_bank_len",
        }
        for k, v in voc_cfg.items():
            mapped = voc_map.get(k, k)
            if mapped in valid_fields:
                cfg_kwargs[mapped] = v
        cfg_kwargs["use_aligner"] = False

        v05_model = ChotuV05Model(ChotuV05Config(**cfg_kwargs))
        v05_model.predictor.load_state_dict(state["pred_state_dict"], strict=True)
        v05_model.vocoder.load_state_dict(state["vocoder_state_dict"], strict=True)
        print(
            f"[v06] Loaded v0.5 teacher from {ckpt_path} "
            f"(pred={len(state['pred_state_dict'])} keys, "
            f"voc={len(state['vocoder_state_dict'])} keys, strict=True)",
            flush=True,
        )
        return v05_model

    v05_model = ChotuV05Model()
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    v05_model.load_state_dict(state, strict=True)
    print(f"[v06] Loaded unified v0.5 teacher from {ckpt_path} (strict=True)", flush=True)
    return v05_model


def _build_frozen_bridge(v05_ckpt: str) -> FrozenV05FiLMBridge:
    return FrozenV05FiLMBridge(_load_v05_teacher(v05_ckpt))


def _forward_cloner(
    arm: str,
    model: torch.nn.Module,
    ref_feats: torch.Tensor,
    alkove_emb: torch.Tensor,
) -> ClonerOutput:
    if arm == "A":
        return model(alkove_emb, ref_feats)
    return model(ref_feats)


def _measure_cpu_latency_ms(
    arm: str,
    model: torch.nn.Module,
    sample_feats: torch.Tensor,
    sample_alkove: torch.Tensor,
    n_warmup: int = 2,
    n_runs: int = 5,
) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(n_warmup):
            _forward_cloner(arm, model, sample_feats, sample_alkove)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            _forward_cloner(arm, model, sample_feats, sample_alkove)
        dt = time.perf_counter() - t0
    return (dt / float(n_runs)) * 1000.0


def run_arm(arm: str, cfg: AblationConfig) -> dict[str, Any]:
    """Train and evaluate Arm A (`AlkoveHybridCloner`) or Arm B (`CustomConvNeXtCloner`)."""
    arm_key = arm.strip().upper()
    if arm_key not in {"A", "B"}:
        raise ValueError(f"Unsupported arm {arm!r}; expected 'A' or 'B'.")

    _seed_everything(cfg.seed)
    t_start = time.monotonic()

    bridge = _build_frozen_bridge(cfg.v05_ckpt)
    extractor = MelF0FeatureExtractor()
    model: torch.nn.Module = AlkoveHybridCloner() if arm_key == "A" else CustomConvNeXtCloner()
    model_name = type(model).__name__

    clip_samples = 8000 if cfg.smoke_test else 48000
    batch_size = min(cfg.batch_size, 2) if cfg.smoke_test else cfg.batch_size

    train_ds = SameSpeakerPairDataset(
        data_dir=cfg.data_dir,
        alkove_cache=cfg.alkove_cache,
        split="train",
        clip_samples=clip_samples,
        smoke_test=cfg.smoke_test,
        seed=cfg.seed,
    )
    val_ds = SameSpeakerPairDataset(
        data_dir=cfg.data_dir,
        alkove_cache=cfg.alkove_cache,
        split="val",
        clip_samples=clip_samples,
        smoke_test=cfg.smoke_test,
        seed=cfg.seed,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    print(
        f"[Arm {arm_key}] model={model_name} params={sum(p.numel() for p in model.parameters()):,d} "
        f"dataset={train_ds._mode} train_pairs={len(train_ds)} ({len(train_ds._speaker_ids)} spks) "
        f"val_pairs={len(val_ds)} ({len(val_ds._speaker_ids)} spks) "
        f"bs={batch_size} clip_samples={clip_samples} hours={cfg.hours}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    if cfg.max_steps > 0:
        max_steps = cfg.max_steps
    elif cfg.smoke_test:
        max_steps = 3
    else:
        max_steps = 10**9
    deadline = t_start + max(cfg.hours, 0.0) * 3600.0

    model.train()
    steps = 0
    last_loss = 0.0
    last_log_t = t_start
    while steps < max_steps and (cfg.smoke_test or cfg.max_steps > 0 or time.monotonic() < deadline):
        for batch in train_loader:
            if steps >= max_steps or (
                not cfg.smoke_test and cfg.max_steps <= 0 and time.monotonic() >= deadline
            ):
                break
            ref_wav = batch["ref_wav"]
            tgt_wav = batch["target_wav"]
            voice_vec = batch["voice_vec"]
            alkove_emb = batch["alkove_emb"]

            with torch.no_grad():
                ref_feats, _ = _extract_features_and_prosody(extractor, ref_wav)
                _, tgt_prosody = _extract_features_and_prosody(extractor, tgt_wav)
                teacher_film = bridge.extract_teacher_film(voice_vec)

            out = _forward_cloner(arm_key, model, ref_feats, alkove_emb)
            alkove_target = alkove_emb if arm_key == "B" else None
            losses = compute_cloner_losses(
                out=out,
                teacher_film=teacher_film,
                target_prosody=tgt_prosody,
                alkove_target=alkove_target,
            )

            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            last_loss = float(losses["total"].detach().item())
            steps += 1
            now = time.monotonic()
            if steps == 1 or steps % 25 == 0 or (now - last_log_t) >= 30.0 or steps == max_steps:
                elapsed = max(now - t_start, 1e-6)
                print(
                    f"[Arm {arm_key}] step={steps} loss={last_loss:.4f} "
                    f"film={float(losses['film_loss'].detach().item()):.4f} "
                    f"pros={float(losses['prosody_loss'].detach().item()):.4f} "
                    f"spk={float(losses['alkove_loss'].detach().item()):.4f} "
                    f"speed={steps / elapsed:.2f} step/s elapsed={elapsed:.1f}s",
                    flush=True,
                )
                last_log_t = now

    # Held-out unseen-speaker evaluation
    model.eval()
    film_cos_vals: list[float] = []
    prosody_mse_vals: list[float] = []
    spk_cos_vals: list[float] = []
    sample_feats: torch.Tensor | None = None
    sample_alkove: torch.Tensor | None = None

    with torch.no_grad():
        for batch in val_loader:
            ref_wav = batch["ref_wav"]
            tgt_wav = batch["target_wav"]
            voice_vec = batch["voice_vec"]
            alkove_emb = batch["alkove_emb"]

            ref_feats, _ = _extract_features_and_prosody(extractor, ref_wav)
            _, tgt_prosody = _extract_features_and_prosody(extractor, tgt_wav)
            teacher_film = bridge.extract_teacher_film(voice_vec)

            if sample_feats is None:
                sample_feats = ref_feats[:1]
                sample_alkove = alkove_emb[:1]

            out = _forward_cloner(arm_key, model, ref_feats, alkove_emb)
            film_cos_vals.append(
                float(F.cosine_similarity(out.film_pack, teacher_film, dim=-1).mean().item())
            )
            prosody_mse_vals.append(float(F.mse_loss(out.prosody_stats, tgt_prosody).item()))
            pred_spk = F.normalize(out.spk_id, dim=-1, eps=1e-8)
            tgt_spk = F.normalize(alkove_emb, dim=-1, eps=1e-8)
            spk_cos_vals.append(float(F.cosine_similarity(pred_spk, tgt_spk, dim=-1).mean().item()))

    param_count = int(sum(p.numel() for p in model.parameters()))
    cpu_latency_ms = 0.0
    if sample_feats is not None and sample_alkove is not None:
        cpu_latency_ms = _measure_cpu_latency_ms(
            arm_key,
            model,
            sample_feats,
            sample_alkove,
            n_warmup=1 if cfg.smoke_test else 3,
            n_runs=3 if cfg.smoke_test else 10,
        )

    arm_dir = Path(cfg.out_dir) / f"arm_{arm_key.lower()}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = arm_dir / f"cloner_arm_{arm_key.lower()}.pt"
    torch.save(
        {
            "arm": arm_key,
            "model_name": model_name,
            "state_dict": model.state_dict(),
            "config": dataclasses.asdict(cfg),
        },
        ckpt_path,
    )

    onnx_path_str = ""
    if not cfg.smoke_test:
        exported = export_cloner_onnx(
            model,
            arm=arm_key,
            out_dir=arm_dir / "onnx",
            quantize=False,
        )
        onnx_path_str = str(exported.get("fp32_path", ""))

    elapsed_s = time.monotonic() - t_start
    return {
        "arm": arm_key,
        "model_name": model_name,
        "steps": steps,
        "train_loss": round(last_loss, 6),
        "film_cos": round(float(np.mean(film_cos_vals)) if film_cos_vals else 0.0, 6),
        "prosody_rmse": round(
            math.sqrt(float(np.mean(prosody_mse_vals))) if prosody_mse_vals else 0.0, 6
        ),
        "spk_distill_cos": round(float(np.mean(spk_cos_vals)) if spk_cos_vals else 0.0, 6),
        "param_count": param_count,
        "cpu_latency_ms": round(cpu_latency_ms, 3),
        "ckpt_path": str(ckpt_path),
        "onnx_path": onnx_path_str,
        "elapsed_s": round(elapsed_s, 3),
    }


def _format_comparison_table(arm_results: dict[str, dict[str, Any]]) -> str:
    header = (
        f"{'Arm':<5} {'Model':<22} {'Params':>10} {'FiLM Cos':>10} "
        f"{'Pros RMSE':>10} {'Spk Cos':>10} {'CPU ms':>9}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for arm_key, m in arm_results.items():
        lines.append(
            f"{arm_key:<5} {m['model_name']:<22} {m['param_count']:>10,d} "
            f"{m['film_cos']:>10.4f} {m['prosody_rmse']:>10.4f} "
            f"{m['spk_distill_cos']:>10.4f} {m['cpu_latency_ms']:>9.2f}"
        )
    return "\n".join(lines)


def run_ablation(cfg: AblationConfig) -> dict[str, Any]:
    """Run requested ablation arm(s), print comparison table, and write JSON results."""
    arm_choice = cfg.arm.strip().lower()
    if arm_choice == "both":
        arms = ["A", "B"]
    elif arm_choice in {"a", "b"}:
        arms = [arm_choice.upper()]
    else:
        raise ValueError(f"Invalid arm {cfg.arm!r}; choose 'A', 'B', or 'both'.")

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    arm_results: dict[str, dict[str, Any]] = {}
    for arm_key in arms:
        arm_results[arm_key] = run_arm(arm_key, cfg)

    print(_format_comparison_table(arm_results))

    payload: dict[str, Any] = {
        "config": dataclasses.asdict(cfg),
        "arms": arm_results,
    }
    results_path = out_dir / "ablation_results.json"
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chotu TTS v0.6 Phase 1 Voice Cloner Ablation (Arm A vs Arm B)"
    )
    parser.add_argument("--arm", choices=["A", "B", "both"], default="both")
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--v05-ckpt", default="")
    parser.add_argument("--alkove-cache", default="")
    parser.add_argument("--out-dir", default="runs/v06_ablation")
    parser.add_argument("--hours", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = AblationConfig(
        arm=args.arm,
        data_dir=args.data_dir,
        v05_ckpt=args.v05_ckpt,
        alkove_cache=args.alkove_cache,
        out_dir=args.out_dir,
        hours=args.hours,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        smoke_test=args.smoke_test,
        max_steps=args.max_steps,
    )
    run_ablation(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
