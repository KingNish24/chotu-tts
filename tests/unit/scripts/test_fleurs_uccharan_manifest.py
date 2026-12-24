"""Unit tests for scripts/fleurs_uccharan_manifest.py (no network calls)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import uccharan

SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_prep_fleurs as cpf  # noqa: E402
import fleurs_uccharan_manifest as fum  # noqa: E402


def test_build_manifest_covers_all_uccharan_languages() -> None:
    manifest = fum.build_manifest()
    expected = set(uccharan.LANGUAGES)

    supported_codes = [item["uccharan_code"] for item in manifest["supported"]]
    supported_configs = [item["fleurs_config"] for item in manifest["supported"]]
    missing_codes = manifest["missing"]

    assert len(supported_codes) == len(set(supported_codes))
    assert len(missing_codes) == len(set(missing_codes))
    assert len(supported_configs) == len(set(supported_configs))
    assert set(supported_codes).isdisjoint(missing_codes)
    assert set(supported_codes) | set(missing_codes) == expected

    assert all(isinstance(c, str) and c.strip() for c in supported_codes)
    assert all(isinstance(cfg, str) and cfg.strip() for cfg in supported_configs)
    assert all(isinstance(c, str) and c.strip() for c in missing_codes)

    assert manifest["uccharan_count"] == len(expected)
    assert manifest["supported_count"] == len(supported_codes)
    assert manifest["missing_count"] == len(missing_codes)
    assert manifest["estimates"]["sample_rate"] == 24000


def test_known_mappings_and_unsupported_codes() -> None:
    manifest = fum.build_manifest()
    mapping = {item["uccharan_code"]: item["fleurs_config"] for item in manifest["supported"]}
    missing = set(manifest["missing"])

    assert mapping["en-us"] == "en_us"
    assert mapping["hi"] == "hi_in"
    assert mapping["cmn"] == "cmn_hans_cn"
    assert mapping["yue"] == "yue_hant_hk"
    assert mapping["nb"] == "nb_no"

    for unsupported in (
        "bho",
        "mai",
        "mag",
        "doi",
        "brx",
        "sat",
        "mni",
        "kok",
        "sa",
        "en-gb",
        "pt",
        "fr-be",
        "fr-ch",
        "vi-vn-x-south",
    ):
        assert unsupported in missing
        assert unsupported not in mapping


def test_estimate_storage_math() -> None:
    est = fum.estimate_storage(n_langs=60, max_min_per_lang=30.0, sample_rate=16000)
    assert est["total_minutes"] == pytest.approx(1800.0)
    assert est["total_hours"] == pytest.approx(30.0)
    # 16 kHz * 2 bytes/sample * 1800 sec = 57,600,000 bytes (~54.93 MiB)
    assert est["mb_per_lang"] == pytest.approx(54.93, abs=0.05)
    # 60 * 57,600,000 / 1024^3 = ~3.219 GiB
    assert est["total_gb"] == pytest.approx(3.219, abs=0.01)

    zero = fum.estimate_storage(n_langs=0, max_min_per_lang=30.0, sample_rate=16000)
    assert zero["total_hours"] == 0.0
    assert zero["total_gb"] == 0.0

    with pytest.raises(ValueError):
        fum.estimate_storage(n_langs=-1)


def test_cli_writes_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_path = tmp_path / "manifest.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fleurs_uccharan_manifest.py",
            "--out",
            str(out_path),
            "--max-min-per-lang",
            "15",
        ],
    )
    fum.main()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["dataset"] == "google/fleurs"
    assert data["uccharan_count"] == len(uccharan.LANGUAGES)
    assert data["estimates"]["max_min_per_lang"] == 15.0
    assert data["estimates"]["sample_rate"] == 24000


def test_resample_mono_handles_both_channel_layouts() -> None:
    stereo_cl = np.ones((1600, 2), dtype=np.float32) * 0.5
    stereo_cf = np.ones((2, 1600), dtype=np.float32) * 0.5
    out_cl = cpf._resample_mono(np, stereo_cl, 16000, 16000)
    out_cf = cpf._resample_mono(np, stereo_cf, 16000, 16000)
    assert out_cl.shape == (1600,)
    assert out_cf.shape == (1600,)

    down = cpf._resample_mono(np, out_cl, 16000, 8000)
    assert down.shape == (800,)


def test_make_phonemizer_handles_fr_and_tl() -> None:
    import phonemizer

    cpf._wire_espeakng_loader()
    fr_fn = cpf._make_phonemizer("fr", phonemizer)
    tl_fn = cpf._make_phonemizer("tl", phonemizer)
    assert fr_fn("bonjour").strip()
    assert tl_fn("kamusta").strip()


def test_process_language_mocked_stream_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    out_dir = Path("rel_out")
    samples = [
        {"transcription": "", "audio": {"array": np.zeros(16000), "sampling_rate": 16000}},
        {"transcription": "prosody_only", "audio": {"array": np.zeros(16000), "sampling_rate": 16000}},
        {"transcription": "hello one", "audio": {"array": np.zeros(16000), "sampling_rate": 16000}},
        {"transcription": "hello two", "audio": {"array": np.zeros(16000), "sampling_rate": 16000}},
        {"transcription": "hello three", "audio": {"array": np.zeros(16000), "sampling_rate": 16000}},
    ]
    fake_datasets = SimpleNamespace(load_dataset=lambda *args, **kwargs: iter(samples))
    ipa_map = {
        "prosody_only": "ˈ",
        "hello one": "ˈa˥ bˌc",
        "hello two": "dˈe",
        "hello three": "f",
    }
    fake_phonemizer = SimpleNamespace(
        phonemize=lambda text, language, backend, strip: ipa_map[text]
    )
    written_wavs: list[str] = []

    def fake_write(path: str, wav: np.ndarray, sr: int, subtype: str) -> None:
        written_wavs.append(path)
        Path(path).write_bytes(b"WAV")

    fake_sf = SimpleNamespace(write=fake_write)

    stats = cpf._process_language(
        uccharan_code="en-us",
        fleurs_config="en_us",
        out_dir=out_dir,
        split="train",
        max_min_per_lang=2.0 / 60.0,  # cap at 2 seconds
        sample_rate=16000,
        dev_every=2,
        cleanup_wavs=True,
        post_lang_hook=None,
        datasets_mod=fake_datasets,
        np_mod=np,
        phonemizer_mod=fake_phonemizer,
        sf_mod=fake_sf,
    )
    assert stats["rows"] == 2
    assert stats["dev"] == 1
    assert stats["train"] == 1
    assert not (out_dir / "en-us" / "wavs").exists()

    rows = [
        json.loads(line)
        for line in (out_dir / "en-us" / "labels.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [r["split"] for r in rows] == ["dev", "train"]
    assert set(rows[0].keys()) == {
        "id",
        "lang",
        "text",
        "wav",
        "ipa",
        "base_ipa",
        "stress_ids",
        "tone_ids",
        "split",
    }
    assert rows[0]["ipa"] == "ˈa˥ bˌc"
    assert rows[0]["base_ipa"] == "a bc"
    assert rows[0]["stress_ids"] == [4, 0, 0, 2]
    assert rows[0]["tone_ids"] == [1, 0, 0, 0]
    assert Path(rows[0]["wav"]).is_absolute()
    assert len(written_wavs) == 2

    with pytest.raises(ValueError):
        cpf._process_language(
            uccharan_code="en-us",
            fleurs_config="en_us",
            out_dir=out_dir,
            split="train",
            max_min_per_lang=1.0,
            sample_rate=0,
            dev_every=10,
            cleanup_wavs=False,
            post_lang_hook=None,
            datasets_mod=fake_datasets,
            np_mod=np,
            phonemizer_mod=fake_phonemizer,
            sf_mod=fake_sf,
        )


def test_colab_prep_cli_default_sample_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"supported": [{"uccharan_code": "en-us", "fleurs_config": "en_us"}]}),
        encoding="utf-8",
    )
    seen: dict[str, int] = {}

    def fake_process_language(**kwargs):
        seen["sample_rate"] = kwargs["sample_rate"]
        return {
            "uccharan_code": "en-us",
            "fleurs_config": "en_us",
            "rows": 0,
            "train": 0,
            "dev": 0,
            "minutes": 0.0,
            "labels": str(tmp_path / "labels.jsonl"),
        }

    monkeypatch.setattr(cpf, "_require_deps", lambda *args, **kwargs: (None, None, None, None))
    monkeypatch.setattr(cpf, "_wire_espeakng_loader", lambda: None)
    monkeypatch.setattr(cpf, "_process_language", fake_process_language)
    monkeypatch.setattr(
        sys,
        "argv",
        ["colab_prep_fleurs.py", "--manifest", str(manifest_path), "--out-dir", str(tmp_path)],
    )
    cpf.main()
    assert seen["sample_rate"] == 24000
