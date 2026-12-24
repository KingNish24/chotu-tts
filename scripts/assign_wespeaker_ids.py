"""Cluster audio utterances with WeSpeaker embeddings and initialize a v0.4 voice_table.

Usage:
    python scripts/assign_wespeaker_ids.py \
        --labels data/labels.jsonl \
        --out-labels data/labels_with_spk.jsonl \
        --out-dir artifacts/wespeaker \
        --sim-threshold 0.72 \
        --max-speakers 128 \
        --model Wespeaker/wespeaker-voxceleb-resnet34 \
        --device cpu \
        --voice-floats 5312 \
        --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

# Ensure local src/ is importable when run directly as a script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from chotu_tts.models.v04_ipa.voice_layout import VoiceLayout  # noqa: E402

_EPS = 1e-12


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, _EPS)


def _random_orthogonal_projection(
    rng: np.random.Generator, d_in: int, d_out: int
) -> np.ndarray:
    """Build a seeded projection matrix [d_in, d_out] preserving cosine geometry.

    When d_out >= d_in, rows are orthonormal (exact isometry).
    When d_out < d_in, columns are orthonormal scaled by sqrt(d_in / d_out).
    """
    if d_out >= d_in:
        q, _ = np.linalg.qr(rng.standard_normal((d_out, d_in)), mode="reduced")
        return q.T.astype(np.float32)
    q, _ = np.linalg.qr(rng.standard_normal((d_in, d_out)), mode="reduced")
    return (q * np.sqrt(d_in / d_out)).astype(np.float32)


def cluster_embeddings(
    embs: np.ndarray,
    sim_threshold: float = 0.72,
    max_speakers: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic greedy cosine clustering of speaker embeddings.

    Args:
        embs: Embedding matrix of shape [N, D].
        sim_threshold: Minimum cosine similarity to join an existing cluster.
        max_speakers: Maximum number of clusters; once reached, remaining items
            are assigned to the nearest existing centroid.

    Returns:
        Tuple of (spk_ids [N] int64, centroids [K, D] float32 L2-normalized).
    """
    arr = np.asarray(embs, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings [N, D], got shape {arr.shape}")
    n, d = arr.shape
    if max_speakers < 1:
        raise ValueError(f"max_speakers must be >= 1, got {max_speakers}")
    if n == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, d), dtype=np.float32)
    if d == 0:
        raise ValueError("Embedding dimension D must be > 0, got 0")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embeddings contain NaN or Inf values")
    norms = np.linalg.norm(arr, axis=-1)
    bad = np.flatnonzero(norms <= _EPS)
    if bad.size > 0:
        raise ValueError(f"Zero-norm embedding at index {int(bad[0])}")

    normed = arr / norms[:, None]
    spk_ids = np.empty((n,), dtype=np.int64)
    cluster_sums: list[np.ndarray] = []
    cluster_centroids: list[np.ndarray] = []

    for i in range(n):
        vec = normed[i]
        if not cluster_centroids:
            spk_ids[i] = 0
            cluster_sums.append(vec.copy())
            cluster_centroids.append(vec.copy())
            continue

        centroids_mat = np.stack(cluster_centroids, axis=0)
        sims = centroids_mat @ vec
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])

        if best_sim >= sim_threshold or len(cluster_centroids) >= max_speakers:
            spk_ids[i] = best_idx
            new_sum = cluster_sums[best_idx] + vec
            cluster_sums[best_idx] = new_sum
            if float(np.linalg.norm(new_sum)) > _EPS:
                cluster_centroids[best_idx] = _l2_normalize(new_sum)
        else:
            new_idx = len(cluster_centroids)
            spk_ids[i] = new_idx
            cluster_sums.append(vec.copy())
            cluster_centroids.append(vec.copy())

    k = len(cluster_centroids)
    final_centroids = np.empty((k, d), dtype=np.float32)
    for cid in range(k):
        members = normed[spk_ids == cid]
        mean_vec = members.mean(axis=0)
        if float(np.linalg.norm(mean_vec)) > _EPS:
            final_centroids[cid] = _l2_normalize(mean_vec)
        else:
            final_centroids[cid] = members[0]

    return spk_ids, final_centroids


def build_init_voice_table(
    centroids: np.ndarray,
    layout: VoiceLayout | None = None,
    seed: int = 0,
    scale: float = 0.05,
) -> np.ndarray:
    """Project speaker centroids into an initial v0.4 voice_table [K, total].

    Populates only ``enc_spk`` and ``dec_proj`` with seeded orthogonal-ish
    projections scaled by ``scale`` so similar voices start close.
    FiLM slices (``enc_film``, ``dec_film``, ``voc_film``) and attention sinks
    (``sink_k``, ``sink_v``) are left strictly at 0.0.
    """
    if layout is None:
        layout = VoiceLayout.from_config()

    arr = np.asarray(centroids, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D centroids [K, D], got shape {arr.shape}")
    k, d = arr.shape
    table = np.zeros((k, layout.total), dtype=np.float32)
    if k == 0:
        return table
    if d == 0:
        raise ValueError("Centroid dimension D must be > 0, got 0")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Centroids contain NaN or Inf values")
    norms = np.linalg.norm(arr, axis=-1)
    bad = np.flatnonzero(norms <= _EPS)
    if bad.size > 0:
        raise ValueError(f"Zero-norm centroid at index {int(bad[0])}")

    normed = arr / norms[:, None]
    rng = np.random.default_rng(seed)
    slices = layout.slices()

    w_enc = _random_orthogonal_projection(rng, d, layout.enc_spk)
    w_dec = _random_orthogonal_projection(rng, d, layout.dec_proj)

    table[:, slices["enc_spk"]] = (normed @ w_enc) * np.float32(scale)
    table[:, slices["dec_proj"]] = (normed @ w_dec) * np.float32(scale)
    return table


def _resolve_wespeaker_model(model_name: str) -> str:
    """Resolve a local dir, a WeSpeaker Hub asset, or a Hugging Face repo id."""
    path = Path(model_name)
    if path.is_dir():
        return str(path)
    if "/" not in model_name:
        return model_name  # WeSpeaker Hub asset name (english, chinese, ...)
    from huggingface_hub import hf_hub_download

    root = Path(os.environ.get("WESPEAKER_HOME", Path.home() / ".wespeaker"))
    model_dir = root / model_name.replace("/", "--")
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in ("avg_model.pt", "config.yaml"):
        hf_hub_download(model_name, name, local_dir=str(model_dir))
    return str(model_dir)


def _import_wespeaker():
    """Import wespeaker with shims for optional / torch-incompatible deps.

    We only use the fbank frontend and never enable VAD, but the package imports
    s3prl/whisper/w2vbert and eagerly loads Silero VAD. The shims keep those
    optional pieces from breaking the import on modern torch builds.
    """
    import importlib.util
    import types

    try:
        spec = importlib.util.find_spec("wespeaker")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.submodule_search_locations:
        if "wespeaker.frontend" not in sys.modules:
            frontend_dir = Path(list(spec.submodule_search_locations)[0]) / "frontend"
            fake_frontend = types.ModuleType("wespeaker.frontend")
            fake_frontend.__path__ = [str(frontend_dir)]
            fake_frontend.frontend_class_dict = {"fbank": None}
            sys.modules["wespeaker.frontend"] = fake_frontend

    prev_silero = sys.modules.get("silero_vad")
    fake_silero = types.ModuleType("silero_vad")
    fake_silero.load_silero_vad = lambda *a, **k: None
    fake_silero.read_audio = lambda *a, **k: None
    fake_silero.get_speech_timestamps = lambda *a, **k: []
    sys.modules["silero_vad"] = fake_silero
    try:
        import wespeaker  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "wespeaker is not installed. Install it with: "
            "pip install git+https://github.com/wenet-e2e/wespeaker.git"
        ) from exc
    finally:
        if prev_silero is None:
            sys.modules.pop("silero_vad", None)
        else:
            sys.modules["silero_vad"] = prev_silero
    return wespeaker


def _patch_torchaudio_load() -> None:
    """Use soundfile when torchaudio requires the optional torchcodec package."""
    import soundfile as sf
    import torch
    import torchaudio

    def _load(path, normalize=True, **kwargs):
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        pcm = torch.from_numpy(data.T.copy())
        if not normalize:
            # torchaudio returns int16-range samples when normalize=False.
            pcm = pcm * 32768.0
        return pcm, sr

    torchaudio.load = _load


def extract_wespeaker_embeddings(
    paths: Sequence[str | Path],
    model_name: str = "Wespeaker/wespeaker-voxceleb-resnet34",
    device: str = "cpu",
) -> np.ndarray:
    """Extract WeSpeaker embeddings for audio paths (lazy import)."""
    wespeaker = _import_wespeaker()

    if not paths:
        return np.zeros((0, 0), dtype=np.float32)

    model = wespeaker.load_model(_resolve_wespeaker_model(model_name))
    if device and hasattr(model, "set_device"):
        model.set_device(device)

    patched_torchaudio = False
    embs: list[np.ndarray] = []
    for path in paths:
        try:
            emb = model.extract_embedding(str(path))
        except ImportError as exc:
            if patched_torchaudio or "torchcodec" not in str(exc).lower():
                raise
            _patch_torchaudio_load()
            patched_torchaudio = True
            emb = model.extract_embedding(str(path))
        if emb is None:
            raise ValueError(f"WeSpeaker returned None for audio file: {path}")
        if hasattr(emb, "detach"):
            emb = emb.detach().cpu().numpy()
        vec = np.asarray(emb, dtype=np.float32).reshape(-1)
        if vec.size == 0 or not np.all(np.isfinite(vec)):
            raise ValueError(f"WeSpeaker returned invalid embedding for audio file: {path}")
        embs.append(vec)
    return np.stack(embs, axis=0).astype(np.float32)


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def _write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _row_audio_path(row: dict, index: int) -> str:
    value = row.get("wav") or row.get("audio_path")
    if not value:
        raise ValueError(
            f"Row {index} is missing required 'wav' or 'audio_path' field"
        )
    return str(value)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Assign WeSpeaker spk_id values and build an initial v0.4 voice_table."
    )
    parser.add_argument("--labels", type=Path, required=True, help="Input JSONL with wav or audio_path")
    parser.add_argument("--out-labels", type=Path, required=True, help="Output JSONL with spk_id added")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for .npy outputs")
    parser.add_argument(
        "--sim-threshold",
        type=float,
        default=0.72,
        help="Cosine similarity threshold for clustering (default: 0.72)",
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        default=128,
        help="Maximum number of speaker clusters (default: 128)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Wespeaker/wespeaker-voxceleb-resnet34",
        help=(
            "WeSpeaker model: a local directory, a Hub asset name "
            "(english, chinese, campplus, eres2net, vblinkp, vblinkf, w2vbert2_mfa), "
            "or a Hugging Face repo id (default: Wespeaker/wespeaker-voxceleb-resnet34)"
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device for WeSpeaker, e.g. 'cpu', 'cuda', 'mps' (default: cpu)",
    )
    parser.add_argument(
        "--voice-floats",
        type=int,
        default=5312,
        help="Expected voice_table row size (default: 5312)",
    )
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for voice projection (default: 0)")
    parser.add_argument("--scale", type=float, default=0.05, help="Projection scale (default: 0.05)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    layout = VoiceLayout.from_config()
    if args.voice_floats != layout.total:
        raise ValueError(
            f"--voice-floats={args.voice_floats} does not match VoiceLayout total ({layout.total})"
        )

    rows = _read_jsonl(args.labels)
    audio_paths = [_row_audio_path(row, i) for i, row in enumerate(rows)]

    embs = extract_wespeaker_embeddings(
        audio_paths, model_name=args.model, device=args.device
    )
    spk_ids, centroids = cluster_embeddings(
        embs, sim_threshold=args.sim_threshold, max_speakers=args.max_speakers
    )
    voice_table = build_init_voice_table(
        centroids, layout=layout, seed=args.seed, scale=args.scale
    )

    out_rows = []
    for row, spk_id in zip(rows, spk_ids.tolist()):
        updated = dict(row)
        updated["spk_id"] = int(spk_id)
        out_rows.append(updated)

    _write_jsonl(args.out_labels, out_rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "speaker_centroids.npy", centroids)
    np.save(args.out_dir / "init_voice_table.npy", voice_table)

    print(
        f"Assigned {len(out_rows)} utterances into {len(centroids)} speakers "
        f"-> {args.out_labels} & {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
