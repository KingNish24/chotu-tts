"""Tests for Chotu TTS v0.6 VoicePack, Arm A/B cloners, frozen v0.5 bridge, ONNX export, and ablation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from chotu_tts.core.onnx_opt import count_conv_integer
from chotu_tts.models.v05 import ChotuV05Model
from chotu_tts.v06.ablate_cloner import AblationConfig, run_ablation
from chotu_tts.v06.cloner import (
    AlkoveHybridCloner,
    CustomConvNeXtCloner,
    FrozenV05FiLMBridge,
    MelF0FeatureExtractor,
)
from chotu_tts.v06.export_cloner import export_cloner_onnx
from chotu_tts.v06.voicepack import (
    FILM_PACK_DIM,
    PROSODY_DIM,
    SPK_ID_DIM,
    STYLE_TOKENS_SHAPE,
    VOICEPACK_MAGIC,
    VoicePack,
    concat_film_pack,
    split_film_pack,
)


def test_voicepack_roundtrip_fp16_and_fp32(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    spk = rng.standard_normal(SPK_ID_DIM).astype(np.float32)
    spk /= np.linalg.norm(spk) + 1e-8

    vp = VoicePack(
        film_pack=rng.standard_normal(FILM_PACK_DIM).astype(np.float32) * 0.25,
        style_tokens=rng.standard_normal(STYLE_TOKENS_SHAPE).astype(np.float32) * 0.25,
        prosody_stats=rng.standard_normal(PROSODY_DIM).astype(np.float32),
        spk_id=spk,
    )

    blob_fp16 = vp.to_bytes(dtype="float16")
    blob_fp32 = vp.to_bytes(dtype="float32")

    assert blob_fp16[:4] == VOICEPACK_MAGIC == b"CHVP"
    assert blob_fp32[:4] == VOICEPACK_MAGIC
    assert 9_000 <= len(blob_fp16) <= 9_200, f"Unexpected FP16 size: {len(blob_fp16)}"
    assert 18_000 <= len(blob_fp32) <= 18_300, f"Unexpected FP32 size: {len(blob_fp32)}"

    vp16 = VoicePack.from_bytes(blob_fp16)
    vp32 = VoicePack.from_bytes(blob_fp32)

    np.testing.assert_allclose(vp16.film_pack, vp.film_pack, atol=2e-3, rtol=2e-3)
    np.testing.assert_allclose(vp16.style_tokens, vp.style_tokens, atol=2e-3, rtol=2e-3)
    np.testing.assert_allclose(vp16.prosody_stats, vp.prosody_stats, atol=5e-3, rtol=5e-3)
    np.testing.assert_allclose(vp16.spk_id, vp.spk_id, atol=2e-3, rtol=2e-3)

    np.testing.assert_allclose(vp32.film_pack, vp.film_pack, atol=1e-6)
    np.testing.assert_allclose(vp32.style_tokens, vp.style_tokens, atol=1e-6)
    np.testing.assert_allclose(vp32.prosody_stats, vp.prosody_stats, atol=1e-6)
    np.testing.assert_allclose(vp32.spk_id, vp.spk_id, atol=1e-6)

    # Save / load roundtrip
    out_file = vp.save(tmp_path / "voice.chotuvp", dtype="float16")
    loaded = VoicePack.load(out_file)
    np.testing.assert_allclose(loaded.film_pack, vp16.film_pack, atol=0.0)

    # CRC32 tamper detection
    tampered = bytearray(blob_fp16)
    tampered[len(tampered) // 2] ^= 0xFF
    with pytest.raises(ValueError):
        VoicePack.from_bytes(bytes(tampered))

    # split_film_pack / concat_film_pack exact shapes and roundtrip
    flat = torch.randn(2, FILM_PACK_DIM, dtype=torch.float32)
    enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = split_film_pack(flat)
    assert enc_spk.shape == (2, 96)
    assert dec_spk.shape == (2, 192)
    assert dec_film.shape == (2, 4, 2, 192)
    assert voc_film.shape == (2, 4, 2, 120)
    assert lf0_bias.shape == (2, 1)
    assert dur_bias.shape == (2, 1)

    rebuilt = concat_film_pack(enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias)
    assert rebuilt.shape == (2, FILM_PACK_DIM)
    assert torch.allclose(rebuilt, flat)


def test_arm_a_and_arm_b_forward_and_budgets() -> None:
    torch.manual_seed(0)
    extractor = MelF0FeatureExtractor()
    wav = torch.randn(2, 16000, dtype=torch.float32) * 0.1
    mel_f0, prosody = extractor(wav)
    assert mel_f0.ndim == 3 and mel_f0.shape[0] == 2 and mel_f0.shape[1] == 82
    assert prosody.shape == (2, PROSODY_DIM)

    alkove_emb = torch.randn(2, SPK_ID_DIM, dtype=torch.float32)
    alkove_emb = alkove_emb / alkove_emb.norm(dim=-1, keepdim=True)

    arm_a = AlkoveHybridCloner().eval()
    arm_b = CustomConvNeXtCloner().eval()

    params_a = sum(p.numel() for p in arm_a.parameters())
    params_b = sum(p.numel() for p in arm_b.parameters())
    assert params_a < 3_000_000, f"Arm A exceeded 3M param budget: {params_a}"
    assert params_b < 3_000_000, f"Arm B exceeded 3M param budget: {params_b}"

    with torch.no_grad():
        out_a = arm_a(alkove_emb, mel_f0)
        out_b = arm_b(mel_f0)

    for label, out in (("Arm A", out_a), ("Arm B", out_b)):
        assert out.film_pack.shape == (2, FILM_PACK_DIM), label
        assert out.style_tokens.shape == (2, *STYLE_TOKENS_SHAPE), label
        assert out.prosody_stats.shape == (2, PROSODY_DIM), label
        assert out.spk_id.shape == (2, SPK_ID_DIM), label
        norms = out.spk_id.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4), label


def test_frozen_v05_film_bridge() -> None:
    torch.manual_seed(1)
    v05 = ChotuV05Model()
    bridge = FrozenV05FiLMBridge(v05)

    for param in bridge.model.parameters():
        assert not param.requires_grad

    voice_vec = torch.randn(2, 256, dtype=torch.float32)
    teacher_film = bridge.extract_teacher_film(voice_vec)
    assert teacher_film.shape == (2, FILM_PACK_DIM)

    film_pack = teacher_film[:1].detach().clone().requires_grad_(True)
    pids = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)
    gt_durs = torch.tensor([2, 2, 2, 2], dtype=torch.long)

    out = bridge.forward_from_film_pack(pids, film_pack, gt_durs=gt_durs)
    loss = out["waveform"].pow(2).mean() + out["log_dur_pred"].pow(2).mean()
    loss.backward()

    assert film_pack.grad is not None
    assert float(film_pack.grad.abs().sum().item()) > 0.0
    for param in bridge.model.parameters():
        assert not param.requires_grad
        assert param.grad is None


def test_export_cloner_onnx_smoke(tmp_path: Path) -> None:
    torch.manual_seed(2)
    mel_f0 = torch.randn(1, 82, 120, dtype=torch.float32)
    alkove_emb = torch.randn(1, SPK_ID_DIM, dtype=torch.float32)
    alkove_emb = alkove_emb / alkove_emb.norm(dim=-1, keepdim=True)

    # Arm B (100% pure-ONNX ConvNeXt)
    arm_b = CustomConvNeXtCloner().eval()
    report_b = export_cloner_onnx(arm_b, arm="B", out_dir=tmp_path / "arm_b", quantize=False)
    fp32_b = Path(report_b["fp32_path"])
    assert fp32_b.is_file()
    assert count_conv_integer(fp32_b) == 0

    with torch.no_grad():
        pt_b = arm_b(mel_f0)
    sess_b = ort.InferenceSession(str(fp32_b), providers=["CPUExecutionProvider"])
    ort_b = sess_b.run(None, {"mel_f0": mel_f0.numpy()})
    assert [x.shape for x in ort_b] == [tuple(t.shape) for t in pt_b]

    # Arm A (AlkoveHybridCloner)
    arm_a = AlkoveHybridCloner().eval()
    report_a = export_cloner_onnx(arm_a, arm="A", out_dir=tmp_path / "arm_a", quantize=False)
    fp32_a = Path(report_a["fp32_path"])
    assert fp32_a.is_file()
    assert count_conv_integer(fp32_a) == 0

    with torch.no_grad():
        pt_a = arm_a(alkove_emb, mel_f0)
    sess_a = ort.InferenceSession(str(fp32_a), providers=["CPUExecutionProvider"])
    ort_a = sess_a.run(None, {"alkove_emb": alkove_emb.numpy(), "mel_f0": mel_f0.numpy()})
    assert [x.shape for x in ort_a] == [tuple(t.shape) for t in pt_a]


def test_ablation_smoke(tmp_path: Path) -> None:
    cfg = AblationConfig(arm="both", smoke_test=True, out_dir=str(tmp_path))
    result = run_ablation(cfg)

    results_file = tmp_path / "ablation_results.json"
    assert results_file.is_file()
    loaded = json.loads(results_file.read_text(encoding="utf-8"))

    assert "arms" in loaded and "A" in loaded["arms"] and "B" in loaded["arms"]
    assert set(result["arms"].keys()) == {"A", "B"}

    for arm_key in ("A", "B"):
        metrics = loaded["arms"][arm_key]
        assert metrics["steps"] == 3
        assert metrics["param_count"] < 3_000_000
        assert metrics["cpu_latency_ms"] >= 0.0
        assert "film_cos" in metrics
        assert "prosody_rmse" in metrics
        assert "spk_distill_cos" in metrics
        assert Path(metrics["ckpt_path"]).is_file()
