"""Tests for Chotu TTS v0.6 VoicePack, Arm A/B cloners, frozen v0.5 bridge, ONNX export, and ablation."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from chotu_tts.core.onnx_opt import count_conv_integer, optimize_onnx_graph
from chotu_tts.models.v05 import ChotuV05Model
from chotu_tts.models.v06 import (
    V06_STREAMING_INPUT_NAMES,
    V06_STREAMING_OUTPUT_NAMES,
    ChotuV06Model,
    StreamingChotuV06TTS,
)
from chotu_tts.v06.ablate_cloner import AblationConfig, run_ablation
from chotu_tts.v06.cloner import (
    AlkoveHybridCloner,
    CustomConvNeXtCloner,
    EndToEndVoiceCloner,
    FrozenV05FiLMBridge,
    FullVoiceCloner,
    MelF0FeatureExtractor,
    PhysicsFrontEnd86,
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


def _onnx_export_kwargs(**kwargs: object) -> dict:
    out = dict(kwargs)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        out["dynamo"] = False
    return out


def test_physics_frontend86_forward_and_onnx_parity(tmp_path: Path) -> None:
    torch.manual_seed(11)
    frontend = PhysicsFrontEnd86().eval()

    # Dynamic sample lengths (1s and 3s at 16 kHz)
    t = torch.arange(48000, dtype=torch.float32) / 16000.0
    sine_200 = 0.25 * torch.sin(2.0 * np.pi * 200.0 * t)
    wav = torch.stack([sine_200, 0.05 * torch.randn(48000)], dim=0)

    with torch.no_grad():
        feats, raw_prosody = frontend(wav)

    assert feats.ndim == 3 and feats.shape[0] == 2 and feats.shape[1] == 86
    assert 299 <= feats.shape[2] <= 303
    assert raw_prosody.shape == (2, PROSODY_DIM)
    assert torch.isfinite(feats).all()
    assert torch.isfinite(raw_prosody).all()
    # Voiced sine wave should have higher voicing proxy than white noise
    assert float(feats[0, 82].mean()) > float(feats[1, 82].mean())

    # ONNX opset 17 export & parity on dynamic length (1s vs 3s)
    onnx_path = tmp_path / "physics_frontend86.onnx"
    dummy = torch.randn(1, 32000, dtype=torch.float32) * 0.1
    with torch.no_grad():
        torch.onnx.export(
            frontend,
            (dummy,),
            str(onnx_path),
            **_onnx_export_kwargs(
                input_names=["audio"],
                output_names=["feats", "raw_prosody"],
                dynamic_axes={
                    "audio": {0: "B", 1: "samples"},
                    "feats": {0: "B", 2: "T"},
                    "raw_prosody": {0: "B"},
                },
                opset_version=17,
                do_constant_folding=True,
            ),
        )
    assert count_conv_integer(onnx_path) == 0

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for n_samples in (16000, 48000):
        test_wav = torch.randn(1, n_samples, dtype=torch.float32) * 0.1
        with torch.no_grad():
            pt_f, pt_p = frontend(test_wav)
        ort_f, ort_p = sess.run(None, {"audio": test_wav.numpy()})
        assert ort_f.shape == tuple(pt_f.shape)
        assert ort_p.shape == tuple(pt_p.shape)
        np.testing.assert_allclose(ort_f, pt_f.numpy(), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(ort_p, pt_p.numpy(), atol=1e-4, rtol=1e-4)


def test_full_voice_cloner_and_end_to_end_onnx_zero_conv_integer(tmp_path: Path) -> None:
    torch.manual_seed(12)
    cloner = FullVoiceCloner().eval()
    params = sum(p.numel() for p in cloner.parameters())
    assert 1_800_000 <= params <= 2_400_000, f"FullVoiceCloner params {params} outside 1.8M-2.4M"

    e2e = EndToEndVoiceCloner(cloner=cloner).eval()
    wav_3s = torch.randn(1, 48000, dtype=torch.float32) * 0.1
    with torch.no_grad():
        feats, _ = e2e.frontend(wav_3s)
        out_direct = cloner(feats)
        out_e2e = e2e(wav_3s)

    for a, b in zip(out_direct, out_e2e, strict=True):
        assert torch.allclose(a, b, atol=1e-6)
    assert out_e2e.film_pack.shape == (1, FILM_PACK_DIM)
    assert out_e2e.style_tokens.shape == (1, *STYLE_TOKENS_SHAPE)
    assert out_e2e.prosody_stats.shape == (1, PROSODY_DIM)
    assert out_e2e.spk_id.shape == (1, SPK_ID_DIM)
    assert torch.allclose(out_e2e.spk_id.norm(dim=-1), torch.ones(1), atol=1e-4)

    # Export EndToEndVoiceCloner to ONNX opset 17 + INT8 MatMul/Gemm quantize -> 0 ConvInteger
    raw_fp32 = tmp_path / "e2e_cloner_raw.onnx"
    fp32_path = tmp_path / "e2e_cloner_fp32.onnx"
    with torch.no_grad():
        torch.onnx.export(
            e2e,
            (wav_3s,),
            str(raw_fp32),
            **_onnx_export_kwargs(
                input_names=list(EndToEndVoiceCloner.INPUT_NAMES),
                output_names=list(EndToEndVoiceCloner.OUTPUT_NAMES),
                dynamic_axes={
                    "audio": {0: "B", 1: "samples"},
                    "film_pack": {0: "B"},
                    "style_tokens": {0: "B"},
                    "prosody_stats": {0: "B"},
                    "spk_id": {0: "B"},
                },
                opset_version=17,
                do_constant_folding=True,
            ),
        )
    optimize_onnx_graph(raw_fp32, fp32_path, run_ort_basic=True, opset=17)
    assert count_conv_integer(fp32_path) == 0

    sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, {"audio": wav_3s.numpy()})
    for pt_t, ort_a in zip(out_e2e, ort_outs, strict=True):
        assert ort_a.shape == tuple(pt_t.shape)
        np.testing.assert_allclose(ort_a, pt_t.numpy(), atol=2e-4, rtol=2e-4)

    # Verify INT8 dynamic quantization also keeps 0 ConvInteger
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8_raw = tmp_path / "e2e_cloner_int8_raw.onnx"
    int8_path = tmp_path / "e2e_cloner_int8.onnx"
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_raw),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    optimize_onnx_graph(int8_raw, int8_path, run_ort_basic=False, opset=17)
    assert count_conv_integer(int8_path) == 0


def test_chotu_v06_model_warmstart_from_v05_and_streaming_onnx(tmp_path: Path) -> None:
    torch.manual_seed(13)
    v05 = ChotuV05Model().eval()
    v05_ckpt = tmp_path / "v05_mock.pt"
    torch.save(
        {
            "pred_state_dict": v05.predictor.state_dict(),
            "vocoder_state_dict": v05.vocoder.state_dict(),
        },
        v05_ckpt,
    )

    v06 = ChotuV06Model().eval()
    assert not hasattr(v06.predictor, "shared_film")
    report = v06.warmstart_from_v05(v05_ckpt)
    assert report["pred_loaded"] > 0
    assert report["voc_loaded"] > 0
    assert any(k.startswith("shared_film.") for k in report["pred_skipped"])

    # Step-0 warmstart exact parity with v0.5 when fed v0.5's film_pack
    voice_vec = torch.randn(1, 256, dtype=torch.float32)
    with torch.no_grad():
        enc_spk, dec_spk, dec_film, voc_film, lf0_b, dur_b = v05.predictor.shared_film(voice_vec)
        film_pack = concat_film_pack(enc_spk, dec_spk, dec_film, voc_film, lf0_b, dur_b)
        style_tokens = torch.randn(1, *STYLE_TOKENS_SHAPE, dtype=torch.float32)
        prosody_stats = torch.randn(1, PROSODY_DIM, dtype=torch.float32)
        pids = torch.tensor([[5, 12, 18, 22, 9, 4]], dtype=torch.long)

        out_v05 = v05(pids, voice_vec=voice_vec)
        out_v06 = v06(pids, film_pack=film_pack, style_tokens=style_tokens, prosody_stats=prosody_stats)

    assert torch.equal(out_v05["durs"], out_v06["durs"])
    assert torch.allclose(out_v05["waveform"], out_v06["waveform"], atol=1e-5)

    # Training-mode style_dropout_p smoke check
    v06.train()
    out_drop = v06(
        pids,
        film_pack=film_pack,
        style_tokens=style_tokens,
        prosody_stats=prosody_stats,
        gt_durs=out_v05["durs"],
        style_dropout_p=0.5,
    )
    assert out_drop["waveform"].shape == out_v05["waveform"].shape
    v06.eval()

    # StreamingChotuV06TTS forward + ONNX opset 17 export
    streaming: StreamingChotuV06TTS = v06.to_streaming().eval()
    states = streaming.init_states(batch_size=1)
    phoneme_chunk = torch.randint(1, 64, (1, 12), dtype=torch.int64)
    commit_len = torch.tensor([6], dtype=torch.int64)
    dummy_inputs = (phoneme_chunk, film_pack, style_tokens, prosody_stats, commit_len, *states)

    with torch.no_grad():
        pt_stream = streaming(*dummy_inputs)
    assert pt_stream[0].ndim == 2 and pt_stream[0].shape[0] == 1 and pt_stream[0].shape[1] > 0

    onnx_stream = tmp_path / "chotu_tts_v0_6_stream.onnx"
    with torch.no_grad():
        torch.onnx.export(
            streaming,
            dummy_inputs,
            str(onnx_stream),
            **_onnx_export_kwargs(
                input_names=list(V06_STREAMING_INPUT_NAMES),
                output_names=list(V06_STREAMING_OUTPUT_NAMES),
                dynamic_axes={"phoneme_chunk": {1: "C"}, "audio_chunk": {1: "N_samples"}},
                opset_version=17,
                do_constant_folding=True,
            ),
        )
    assert count_conv_integer(onnx_stream) == 0

    sess = ort.InferenceSession(str(onnx_stream), providers=["CPUExecutionProvider"])
    feeds = {name: t.numpy() for name, t in zip(V06_STREAMING_INPUT_NAMES, dummy_inputs, strict=True)}
    ort_stream = sess.run(None, feeds)
    assert ort_stream[0].shape == tuple(pt_stream[0].shape)
    np.testing.assert_allclose(ort_stream[0], pt_stream[0].numpy(), atol=5e-3, rtol=5e-3)
