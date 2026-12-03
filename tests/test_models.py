"""Tests for MODEL_SPECS registry and v0.1..v0.8 model construction & forward passes."""

from __future__ import annotations

import pytest

import chotu_tts
from chotu_tts.models.registry import MODEL_SPECS, ModelSpec, build_model, get_model_spec

ALL_VERSIONS = ("v0.1", "v0.2", "v0.3", "v0.4", "v0.5", "v0.6", "v0.7", "v0.8")


def test_package_version_and_registry() -> None:
    assert chotu_tts.__version__ == "0.5.0"
    assert tuple(MODEL_SPECS.keys()) == ALL_VERSIONS

    for ver in ALL_VERSIONS:
        spec = get_model_spec(ver)
        assert isinstance(spec, ModelSpec)
        assert spec.version == ver
        assert spec.hf_repo.startswith("KingNish/Chotu-TTS-")
        assert spec.sample_rate == 24000


@pytest.mark.parametrize("version", ALL_VERSIONS)
def test_build_model_and_forward(version: str) -> None:
    torch = pytest.importorskip("torch")

    model = build_model(version)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    assert n_params > 10_000, f"{version} has unexpectedly few params: {n_params}"

    B, L = 1, 6
    phoneme_ids = torch.randint(1, 50, (B, L), dtype=torch.long)
    gt_durs_2d = torch.full((B, L), 2, dtype=torch.long)
    gt_durs_1d = torch.full((L,), 2, dtype=torch.long)

    with torch.no_grad():
        if version == "v0.1":
            out = model(phoneme_ids, durations=gt_durs_2d)
        elif version == "v0.2":
            spk_id = torch.zeros(B, dtype=torch.long)
            out = model(phoneme_ids, speaker_id=spk_id, gt_durs=gt_durs_2d)
        elif version == "v0.3":
            spk_id = torch.zeros(B, dtype=torch.long)
            out = model(phoneme_ids, speaker_id=spk_id, gt_durs=gt_durs_1d)
        elif version in ("v0.6", "v0.7", "v0.8"):
            film_pack = torch.zeros(B, 2786)
            style_tokens = torch.zeros(B, 8, 192)
            prosody_stats = torch.zeros(B, 16)
            extra = {"lang_id": torch.ones(B, dtype=torch.long)} if version == "v0.8" else {}
            out = model(
                phoneme_ids,
                film_pack=film_pack,
                style_tokens=style_tokens,
                prosody_stats=prosody_stats,
                gt_durs=gt_durs_1d,
                **extra,
            )
        else:
            # v0.4 / v0.5 zero-shot 256-d WeSpeaker voice vector
            voice_vec = torch.randn(B, 256)
            voice_vec = voice_vec / voice_vec.norm(dim=-1, keepdim=True)
            out = model(phoneme_ids, voice_vec=voice_vec, gt_durs=gt_durs_1d)

    assert isinstance(out, dict)
    assert len(out) > 0
    for key, val in out.items():
        if isinstance(val, torch.Tensor):
            assert torch.isfinite(val).all(), f"{version} output '{key}' contains non-finite values"
