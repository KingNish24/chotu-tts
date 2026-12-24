"""Unit tests for scripts/assign_wespeaker_ids.py (no network or wespeaker needed)."""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import assign_wespeaker_ids as awi  # noqa: E402
from chotu_tts.models.v04_ipa.voice_layout import VoiceLayout  # noqa: E402


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_cluster_embeddings_merges_similar_and_separates_dissimilar() -> None:
    embs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.98, 0.1, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.99, 0.05, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    spk_ids, centroids = awi.cluster_embeddings(embs, sim_threshold=0.72, max_speakers=128)

    assert spk_ids.shape == (5,)
    assert spk_ids[0] == spk_ids[1]
    assert spk_ids[2] == spk_ids[3]
    assert len({int(spk_ids[0]), int(spk_ids[2]), int(spk_ids[4])}) == 3
    assert centroids.shape == (3, 4)
    assert centroids.dtype == np.float32

    norms = np.linalg.norm(centroids, axis=1)
    np.testing.assert_allclose(norms, np.ones(3, dtype=np.float32), atol=1e-5)


def test_cluster_embeddings_respects_max_speakers_cap() -> None:
    rng = np.random.default_rng(42)
    embs = np.eye(6, dtype=np.float32)
    embs = np.vstack([embs, embs[0] + 0.01 * rng.standard_normal(6).astype(np.float32)])

    spk_ids, centroids = awi.cluster_embeddings(embs, sim_threshold=0.95, max_speakers=3)

    assert centroids.shape == (3, 6)
    assert int(spk_ids.min()) == 0
    assert int(spk_ids.max()) == 2
    norms = np.linalg.norm(centroids, axis=1)
    np.testing.assert_allclose(norms, np.ones(3, dtype=np.float32), atol=1e-5)


def test_cluster_embeddings_empty_and_invalid() -> None:
    spk_ids, centroids = awi.cluster_embeddings(np.zeros((0, 256), dtype=np.float32))
    assert spk_ids.shape == (0,)
    assert centroids.shape == (0, 256)

    with pytest.raises(ValueError, match="max_speakers"):
        awi.cluster_embeddings(np.ones((2, 4), dtype=np.float32), max_speakers=0)

    with pytest.raises(ValueError, match="max_speakers"):
        awi.cluster_embeddings(np.zeros((0, 4), dtype=np.float32), max_speakers=0)

    with pytest.raises(ValueError, match="Embedding dimension"):
        awi.cluster_embeddings(np.zeros((2, 0), dtype=np.float32))

    with pytest.raises(ValueError, match="NaN or Inf"):
        awi.cluster_embeddings(np.array([[np.nan, 0.0], [1.0, 0.0]], dtype=np.float32))

    with pytest.raises(ValueError, match="Zero-norm embedding at index 0"):
        awi.cluster_embeddings(np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32))


def test_cluster_embeddings_opposite_vectors_keep_unit_centroid() -> None:
    embs = np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
    spk_ids, centroids = awi.cluster_embeddings(embs, sim_threshold=0.9, max_speakers=1)
    assert spk_ids.tolist() == [0, 0]
    assert centroids.shape == (1, 2)
    np.testing.assert_allclose(np.linalg.norm(centroids, axis=1), [1.0], atol=1e-5)


def test_build_init_voice_table_shape_zeros_and_similarity_order() -> None:
    layout = VoiceLayout.from_config()
    rng = np.random.default_rng(7)
    base = rng.standard_normal(256).astype(np.float32)
    similar = base + 0.1 * rng.standard_normal(256).astype(np.float32)
    dissimilar = rng.standard_normal(256).astype(np.float32)

    centroids = np.stack([base, similar, dissimilar], axis=0)
    table = awi.build_init_voice_table(centroids, layout=layout, seed=0, scale=0.05)

    assert table.shape == (3, layout.total)
    assert table.dtype == np.float32

    slices = layout.slices()
    for name in ("enc_film", "dec_film", "voc_film", "sink_k", "sink_v"):
        np.testing.assert_array_equal(table[:, slices[name]], 0.0)

    enc_spk = table[:, slices["enc_spk"]]
    dec_proj = table[:, slices["dec_proj"]]
    assert np.any(enc_spk != 0.0)
    assert np.any(dec_proj != 0.0)

    src_sim_close = _cosine_sim(base, similar)
    src_sim_far = _cosine_sim(base, dissimilar)
    assert src_sim_close > src_sim_far

    proj_sim_close = _cosine_sim(enc_spk[0], enc_spk[1])
    proj_sim_far = _cosine_sim(enc_spk[0], enc_spk[2])
    assert proj_sim_close > proj_sim_far

    dec_sim_close = _cosine_sim(dec_proj[0], dec_proj[1])
    dec_sim_far = _cosine_sim(dec_proj[0], dec_proj[2])
    assert dec_sim_close > dec_sim_far


def test_build_init_voice_table_rejects_invalid_centroids() -> None:
    with pytest.raises(ValueError, match="Centroid dimension"):
        awi.build_init_voice_table(np.zeros((2, 0), dtype=np.float32))

    with pytest.raises(ValueError, match="NaN or Inf"):
        awi.build_init_voice_table(np.array([[np.inf, 0.0]], dtype=np.float32))

    with pytest.raises(ValueError, match="Zero-norm centroid at index 1"):
        awi.build_init_voice_table(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32))


def test_extract_wespeaker_embeddings_lazy_import_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "wespeaker":
            raise ImportError("No module named 'wespeaker'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="wespeaker is not installed"):
        awi.extract_wespeaker_embeddings(["a.wav"], model_name="english")


def test_extract_wespeaker_embeddings_rejects_bad_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    for bad_val, match in [
        (None, "returned None for audio file: bad.wav"),
        (np.array([], dtype=np.float32), "invalid embedding for audio file: bad.wav"),
        (np.array([np.nan, 0.0], dtype=np.float32), "invalid embedding for audio file: bad.wav"),
    ]:
        fake_ws = types.SimpleNamespace(
            load_model=lambda _name, v=bad_val: types.SimpleNamespace(
                extract_embedding=lambda _p, v=v: v
            )
        )
        monkeypatch.setitem(sys.modules, "wespeaker", fake_ws)
        with pytest.raises(ValueError, match=match):
            awi.extract_wespeaker_embeddings(["bad.wav"], model_name="english")


def test_main_end_to_end_updates_jsonl_and_writes_npy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_labels = tmp_path / "labels.jsonl"
    out_labels = tmp_path / "out_labels.jsonl"
    out_dir = tmp_path / "artifacts"

    rows = [
        {"wav": "utt1.wav", "text": "नमस्ते"},
        {"audio_path": "utt2.wav", "text": "hello"},
        {"wav": "utt3.wav", "text": "world"},
    ]
    in_labels.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    fake_embs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.99, 0.05, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    captured: dict[str, object] = {}

    def fake_extract(paths, model_name="english", device="cpu"):
        captured["paths"] = list(paths)
        captured["model_name"] = model_name
        captured["device"] = device
        return fake_embs

    monkeypatch.setattr(awi, "extract_wespeaker_embeddings", fake_extract)

    rc = awi.main(
        [
            "--labels",
            str(in_labels),
            "--out-labels",
            str(out_labels),
            "--out-dir",
            str(out_dir),
            "--sim-threshold",
            "0.72",
            "--max-speakers",
            "16",
            "--model",
            "multilingual",
            "--voice-floats",
            "5312",
            "--seed",
            "123",
        ]
    )
    assert rc == 0
    assert captured == {
        "paths": ["utt1.wav", "utt2.wav", "utt3.wav"],
        "model_name": "multilingual",
        "device": "cpu",
    }

    out_rows = [
        json.loads(line)
        for line in out_labels.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(out_rows) == 3
    assert out_rows[0]["text"] == "नमस्ते"
    assert out_rows[0]["spk_id"] == out_rows[1]["spk_id"]
    assert out_rows[0]["spk_id"] != out_rows[2]["spk_id"]

    centroids = np.load(out_dir / "speaker_centroids.npy")
    voice_table = np.load(out_dir / "init_voice_table.npy")
    layout = VoiceLayout.from_config()

    assert centroids.shape == (2, 4)
    assert voice_table.shape == (2, layout.total)
    assert voice_table.dtype == np.float32
    slices = layout.slices()
    for name in ("enc_film", "dec_film", "voc_film", "sink_k", "sink_v"):
        np.testing.assert_array_equal(voice_table[:, slices[name]], 0.0)


def test_main_missing_audio_path_raises(tmp_path: Path) -> None:
    in_labels = tmp_path / "bad.jsonl"
    in_labels.write_text(json.dumps({"text": "no audio"}) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required 'wav' or 'audio_path'"):
        awi.main(
            [
                "--labels",
                str(in_labels),
                "--out-labels",
                str(tmp_path / "out.jsonl"),
                "--out-dir",
                str(tmp_path / "out"),
            ]
        )
