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


def test_masked_speaker_infonce_loss() -> None:
    from chotu_tts.v06.train_v06_12h import masked_speaker_infonce_loss

    torch.manual_seed(21)
    # 1) All samples from the SAME speaker -> off-diagonals masked -> loss == 0.0
    emb_a = torch.randn(4, 64, dtype=torch.float32)
    emb_b = torch.randn(4, 64, dtype=torch.float32)
    loss_same_all = masked_speaker_infonce_loss(emb_a, emb_b, spk_ids=[7, 7, 7, 7], temperature=0.07)
    assert torch.isfinite(loss_same_all)
    assert float(loss_same_all.item()) == pytest.approx(0.0, abs=1e-6)

    # 2) Same-speaker off-diagonal entry does NOT push same-speaker pairs apart
    # Construct 3 orthogonal speaker unit vectors
    u = torch.eye(3, 64, dtype=torch.float32)
    # Batch: [spk0, spk0, spk1, spk2]
    emb_tgt = torch.stack([u[0], u[0], u[1], u[2]], dim=0)
    emb_pred_same = emb_tgt.clone().requires_grad_(True)
    loss_masked = masked_speaker_infonce_loss(emb_pred_same, emb_tgt, spk_ids=[0, 0, 1, 2], temperature=0.07)
    # Compare with unmasked (all distinct IDs): unmasked penalizes (0, 1) collision heavily (~log(2) extra)
    loss_unmasked = masked_speaker_infonce_loss(emb_pred_same.detach(), emb_tgt, spk_ids=[0, 99, 1, 2], temperature=0.07)
    assert float(loss_masked.item()) < float(loss_unmasked.item()) - 0.1

    # 3) Lower loss when aligned vs shuffled across distinct speakers + valid gradients
    distinct_tgt = torch.stack([u[0], u[1], u[2]], dim=0)
    aligned_pred = distinct_tgt.clone().requires_grad_(True)
    shuffled_pred = torch.stack([u[1], u[2], u[0]], dim=0)
    loss_aligned = masked_speaker_infonce_loss(aligned_pred, distinct_tgt, spk_ids=[0, 1, 2], temperature=0.07)
    loss_shuffled = masked_speaker_infonce_loss(shuffled_pred, distinct_tgt, spk_ids=[0, 1, 2], temperature=0.07)
    assert float(loss_aligned.item()) < float(loss_shuffled.item())

    loss_aligned.backward()
    assert aligned_pred.grad is not None
    assert torch.isfinite(aligned_pred.grad).all()
    assert float(aligned_pred.grad.abs().sum().item()) > 0.0


def _write_tiny_v04_dataset(data_dir: Path, lf0_mean: float = 5.05) -> None:
    import io

    import soundfile as sf

    from chotu_tts.train.data import FS, HOP, N_BAP, N_MCEP, VOICE_DIM

    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(99)

    # 6 clips across 3 speakers: 4 train (spk 0,0,1,1), 1 seen_eval (spk 0), 1 unseen_eval (spk 2)
    spk_ids = np.array([0, 0, 1, 1, 0, 2], dtype=np.int64)
    splits = np.array([0, 0, 0, 0, 1, 2], dtype=np.int64)
    n_clips = len(spk_ids)
    n_spks = 3
    n_frames = 40  # 40 * 600 = 24000 samples (1.0s at 24 kHz)
    n_samples = n_frames * HOP
    n_phonemes = 8

    ids_list, p_offs = [], [0]
    lf0_list, voi_list, mcep_list, bap_list, f_offs = [], [], [], [], [0]
    a_offs, a_lens, pcm_lens = [], [], []
    ogg_chunks = bytearray()

    t = np.arange(n_samples, dtype=np.float32) / float(FS)
    for ci in range(n_clips):
        ids_list.append(rng.integers(1, 50, size=n_phonemes, dtype=np.int64))
        p_offs.append(p_offs[-1] + n_phonemes)

        lf0_list.append(np.full((n_frames,), lf0_mean + 0.05 * spk_ids[ci], dtype=np.float32))
        voi_list.append(np.ones((n_frames,), dtype=np.float32))
        mcep_list.append(rng.normal(0.0, 0.2, size=(n_frames, N_MCEP)).astype(np.float32))
        bap_list.append(rng.normal(-2.0, 0.2, size=(n_frames, N_BAP)).astype(np.float32))
        f_offs.append(f_offs[-1] + n_frames)

        freq = 150.0 + 40.0 * spk_ids[ci]
        wav = (0.2 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, wav, FS, format="OGG", subtype="VORBIS")
        raw = buf.getvalue()
        a_offs.append(len(ogg_chunks))
        a_lens.append(len(raw))
        pcm_lens.append(n_samples)
        ogg_chunks.extend(raw)

    spk_embs = rng.standard_normal((n_spks, VOICE_DIM)).astype(np.float32)
    spk_embs /= np.linalg.norm(spk_embs, axis=-1, keepdims=True) + 1e-12
    clip_embs = np.stack([spk_embs[s] for s in spk_ids], axis=0).astype(np.float32)
    alk_embs = rng.standard_normal((n_clips, SPK_ID_DIM)).astype(np.float32)
    alk_embs /= np.linalg.norm(alk_embs, axis=-1, keepdims=True) + 1e-12

    np.save(data_dir / "ids.npy", np.concatenate(ids_list))
    np.save(data_dir / "phoneme_offsets.npy", np.array(p_offs, dtype=np.int64))
    np.save(data_dir / "log_f0.npy", np.concatenate(lf0_list))
    np.save(data_dir / "voicing.npy", np.concatenate(voi_list))
    np.save(data_dir / "mcep.npy", np.concatenate(mcep_list, axis=0))
    np.save(data_dir / "bap.npy", np.concatenate(bap_list, axis=0))
    np.save(data_dir / "frame_offsets.npy", np.array(f_offs, dtype=np.int64))
    np.save(data_dir / "clip_embs.npy", clip_embs)
    np.save(data_dir / "spk_embs.npy", spk_embs)
    np.save(data_dir / "alkove_clip_embs.npy", alk_embs)
    np.save(data_dir / "speaker_id.npy", spk_ids)
    np.save(data_dir / "split.npy", splits)
    np.save(data_dir / "audio_offsets.npy", np.array(a_offs, dtype=np.int64))
    np.save(data_dir / "audio_lens.npy", np.array(a_lens, dtype=np.int64))
    np.save(data_dir / "pcm_lens.npy", np.array(pcm_lens, dtype=np.int64))
    (data_dir / "audio.ogg.bin").write_bytes(bytes(ogg_chunks))

    meta = {
        "pad_id": 178,
        "global_stats": {
            "log_f0_mean": float(lf0_mean),
            "log_f0_std": 0.35,
            "mcep_mean": [0.0] * N_MCEP,
            "mcep_std": [1.0] * N_MCEP,
        },
    }
    (data_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_train_v06_resume_and_sim_first_smoke(tmp_path: Path) -> None:
    from chotu_tts.v06.train_v06_12h import V06TrainConfig, main, train_v06_12h

    data_a = tmp_path / "data_a"
    ckpt_a = tmp_path / "ckpt_a"
    _write_tiny_v04_dataset(data_a, lf0_mean=5.12)

    # 1) Initial 2-step smoke with sim_first=True
    res1 = train_v06_12h(
        V06TrainConfig(
            data_dir=data_a,
            ckpt_dir=ckpt_a,
            export_dir=tmp_path / "exp_a",
            s0_hours=0.1,
            s1_hours=0.1,
            sim_first=True,
            no_upload=True,
            smoke_test=True,
            seed=7,
        )
    )
    latest_a = Path(res1["latest_ckpt"])
    best_a = Path(res1["best_ckpt"])
    assert latest_a.is_file()
    assert best_a.is_file()
    ck_a = torch.load(latest_a, map_location="cpu", weights_only=False)
    assert float(ck_a["pred_state_dict"]["lf0_mean"].item()) == pytest.approx(5.12, abs=1e-4)

    # 2) Resume onto a NEW dataset with shifted stats via CLI (--resume --sim-first --s0-hours 0.0)
    data_b = tmp_path / "data_b"
    ckpt_b = tmp_path / "ckpt_b"
    _write_tiny_v04_dataset(data_b, lf0_mean=9.99)

    main(
        [
            "--data-dir",
            str(data_b),
            "--ckpt-dir",
            str(ckpt_b),
            "--export-dir",
            str(tmp_path / "exp_b"),
            "--resume",
            str(latest_a),
            "--s0-hours",
            "0.0",
            "--s1-hours",
            "0.1",
            "--sim-first",
            "--wav-spk-every",
            "2",
            "--wav-spk-weight",
            "3.0",
            "--utmos-weight",
            "0.8",
            "--f0-spk-weight",
            "1.5",
            "--infonce-temp",
            "0.07",
            "--no-upload",
            "--smoke-test",
        ]
    )

    latest_b = ckpt_b / "v06_latest.pt"
    assert latest_b.is_file()
    assert not (ckpt_b / "v06_s0_cloner.pt").exists()
    ck_b = torch.load(latest_b, map_location="cpu", weights_only=False)
    # Resumed pred.lf0_mean MUST stay 5.12 (NOT overwritten by data_b's 9.99)
    assert float(ck_b["pred_state_dict"]["lf0_mean"].item()) == pytest.approx(5.12, abs=1e-4)


def _write_tiny_globe_refs(globe_dir: Path, n_spks: int = 8) -> None:
    import io

    import soundfile as sf

    from chotu_tts.v06.extract_globe_refs import SR_16K, select_diverse_unseen_indices

    globe_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    accents = ["Indian", "British", "American", "Australian", "Scottish", "Irish", "Canadian", "Filipino"]
    spk_accents = [accents[i % len(accents)] for i in range(n_spks)]
    unseen_idx = select_diverse_unseen_indices(spk_accents, n_unseen=2, seed=42)
    assert len(unseen_idx) == 2

    ogg_chunks = bytearray()
    a_offs: list[int] = []
    a_lens: list[int] = []
    pcm_lens: list[int] = []
    t = np.arange(int(2.6 * SR_16K), dtype=np.float32) / float(SR_16K)

    for i in range(n_spks):
        f0_hz = 120.0 + 18.0 * i
        wav = (0.15 * np.sin(2.0 * np.pi * f0_hz * t)).astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, wav, SR_16K, format="OGG", subtype="VORBIS")
        b = buf.getvalue()
        a_offs.append(len(ogg_chunks))
        a_lens.append(len(b))
        pcm_lens.append(len(wav))
        ogg_chunks.extend(b)

    ws_embs = rng.standard_normal((n_spks, 256)).astype(np.float32)
    ws_embs /= np.linalg.norm(ws_embs, axis=-1, keepdims=True) + 1e-12
    alk_embs = rng.standard_normal((n_spks, SPK_ID_DIM)).astype(np.float32)
    alk_embs /= np.linalg.norm(alk_embs, axis=-1, keepdims=True) + 1e-12
    lf0_means = np.array([float(np.log(120.0 + 18.0 * i)) for i in range(n_spks)], dtype=np.float32)
    split = np.zeros(n_spks, dtype=np.int32)
    split[unseen_idx] = 2

    (globe_dir / "audio_16k.ogg.bin").write_bytes(bytes(ogg_chunks))
    np.save(globe_dir / "audio_offsets.npy", np.array(a_offs, dtype=np.int64))
    np.save(globe_dir / "audio_lens.npy", np.array(a_lens, dtype=np.int64))
    np.save(globe_dir / "pcm_lens_16k.npy", np.array(pcm_lens, dtype=np.int64))
    np.save(globe_dir / "ws_embs.npy", ws_embs)
    np.save(globe_dir / "alkove_embs.npy", alk_embs)
    np.save(globe_dir / "lf0_means.npy", lf0_means)
    np.save(globe_dir / "split.npy", split)
    (globe_dir / "meta.json").write_text(
        json.dumps(
            {
                "num_speakers": n_spks,
                "num_unique_accents": len(set(spk_accents)),
                "unseen_speaker_indices": unseen_idx,
                "accents": {a: spk_accents.count(a) for a in sorted(set(spk_accents))},
            }
        ),
        encoding="utf-8",
    )


def test_v06_cross_text_sim_smoke(tmp_path: Path) -> None:
    from chotu_tts.v06.extract_globe_refs import SR_16K, compute_mean_voiced_lf0_16k
    from chotu_tts.v06.train_v06_12h import V06TrainConfig, train_v06_12h
    from chotu_tts.v06.train_v06_sim import main as sim_main

    # Quick F0 check on a clean 200 Hz sine wave
    t = np.arange(SR_16K, dtype=np.float32) / float(SR_16K)
    lf0_est = compute_mean_voiced_lf0_16k((0.2 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32))
    assert lf0_est is not None and abs(lf0_est - np.log(200.0)) < 0.08

    v04_dir = tmp_path / "v04"
    globe_dir = tmp_path / "globe_refs"
    base_ckpt_dir = tmp_path / "base_ckpt"
    sim_ckpt_dir = tmp_path / "sim_ckpt"
    _write_tiny_v04_dataset(v04_dir, lf0_mean=5.25)
    _write_tiny_globe_refs(globe_dir, n_spks=8)

    # Create a tiny base v0.6 checkpoint to resume from
    res_base = train_v06_12h(
        V06TrainConfig(
            data_dir=v04_dir,
            ckpt_dir=base_ckpt_dir,
            export_dir=tmp_path / "exp_base",
            s0_hours=0.0,
            s1_hours=0.1,
            no_upload=True,
            smoke_test=True,
            seed=11,
        )
    )
    resume_ckpt = Path(res_base["latest_ckpt"])
    assert resume_ckpt.is_file()

    # Run 4-step (2 even + 2 odd) cross-text similarity smoke via CLI
    sim_main(
        [
            "--v04-dir",
            str(v04_dir),
            "--globe-dir",
            str(globe_dir),
            "--ckpt-dir",
            str(sim_ckpt_dir),
            "--resume",
            str(resume_ckpt),
            "--hours",
            "0.1",
            "--eval-every",
            "4",
            "--no-upload",
            "--smoke-test",
        ]
    )

    sim_latest = sim_ckpt_dir / "v06_sim_latest.pt"
    sim_best = sim_ckpt_dir / "v06_sim_best.pt"
    assert sim_latest.is_file()
    assert sim_best.is_file()
    ck = torch.load(sim_latest, map_location="cpu", weights_only=False)
    assert ck["step"] == 4
    assert float(ck["pred_state_dict"]["lf0_mean"].item()) == pytest.approx(5.25, abs=1e-4)
    assert "globe_unseen_ws_cos" in ck["eval_metrics"]
    assert "v04_unseen_utmos" in ck["eval_metrics"]


def test_redim_cam_cloner_shapes_cmvn_and_onnx(tmp_path: Path) -> None:
    import time

    from onnxruntime.quantization import QuantType, quantize_dynamic

    from chotu_tts.v06.redim_cloner import (
        EndToEndReDimCAMCloner,
        PhysicsFrontEnd86CMVN,
        ReDimCAMCloner,
    )

    torch.manual_seed(42)
    cloner = ReDimCAMCloner().eval()
    params = sum(p.numel() for p in cloner.parameters())
    assert 1_400_000 <= params <= 2_400_000, f"ReDimCAMCloner params {params} outside 1.4M..2.4M"
    assert cloner.get_config()["cloner_arch"] == "redim_cam"

    frontend = PhysicsFrontEnd86CMVN().eval()
    e2e = EndToEndReDimCAMCloner(cloner=cloner, frontend=frontend).eval()
    assert e2e.get_config()["cloner_arch"] == "redim_cam"

    # 1) CMVN gain invariance: scaling audio by 3x produces near-identical mel
    t = torch.arange(48000, dtype=torch.float32) / 16000.0
    wav_base = (0.15 * torch.sin(2.0 * np.pi * 180.0 * t) + 0.05 * torch.randn(48000)).unsqueeze(0)
    wav_3x = wav_base * 3.0
    with torch.no_grad():
        feats_1x, _ = frontend(wav_base)
        feats_3x, _ = frontend(wav_3x)
    mel_1x = feats_1x[:, :80, :]
    mel_3x = feats_3x[:, :80, :]
    # Per-channel mean should be ~0 after CMVN
    assert float(mel_1x.mean(dim=-1).abs().max().item()) < 1e-5
    # Scaling by 3x should keep CMVN mel near-identical
    assert float((mel_1x - mel_3x).abs().mean().item()) < 1e-2

    # 2) Exact drop-in output shapes & forward_with_ws
    with torch.no_grad():
        out = e2e(wav_base)
        out_ws, ws_emb = e2e.forward_with_ws(wav_base)

    for a, b in zip(out, out_ws, strict=True):
        assert torch.allclose(a, b, atol=1e-6)
    assert out.film_pack.shape == (1, FILM_PACK_DIM)
    assert out.style_tokens.shape == (1, *STYLE_TOKENS_SHAPE)
    assert float(out.style_tokens.abs().max().item()) == 0.0
    assert out.prosody_stats.shape == (1, PROSODY_DIM)
    assert out.spk_id.shape == (1, SPK_ID_DIM)
    assert torch.allclose(out.spk_id.norm(dim=-1), torch.ones(1), atol=1e-4)
    assert ws_emb.shape == (1, 256)
    assert torch.allclose(ws_emb.norm(dim=-1), torch.ones(1), atol=1e-4)

    # 3) ONNX opset-17 export + INT8 quantization (< 2.6 MB, 0 ConvInteger, ORT parity, CPU ms)
    raw_fp32 = tmp_path / "redim_cam_raw.onnx"
    fp32_path = tmp_path / "redim_cam_fp32.onnx"
    with torch.no_grad():
        torch.onnx.export(
            e2e,
            (wav_base,),
            str(raw_fp32),
            **_onnx_export_kwargs(
                input_names=list(EndToEndReDimCAMCloner.INPUT_NAMES),
                output_names=list(EndToEndReDimCAMCloner.OUTPUT_NAMES),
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

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_fp32 = sess_fp32.run(None, {"audio": wav_base.numpy()})
    for pt_t, ort_a in zip(out, ort_fp32, strict=True):
        assert ort_a.shape == tuple(pt_t.shape)
        np.testing.assert_allclose(ort_a, pt_t.numpy(), atol=2e-4, rtol=2e-4)

    # Dynamic batch & length check (B=2, 1.5s)
    wav_b2 = torch.randn(2, 24000, dtype=torch.float32) * 0.1
    with torch.no_grad():
        pt_b2 = e2e(wav_b2)
    ort_b2 = sess_fp32.run(None, {"audio": wav_b2.numpy()})
    for pt_t, ort_a in zip(pt_b2, ort_b2, strict=True):
        assert ort_a.shape == tuple(pt_t.shape)
        np.testing.assert_allclose(ort_a, pt_t.numpy(), atol=2e-4, rtol=2e-4)

    # INT8 dynamic quantization (MatMul/Gemm only -> 0 ConvInteger)
    int8_raw = tmp_path / "redim_cam_int8_raw.onnx"
    int8_path = tmp_path / "redim_cam_int8.onnx"
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_raw),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    optimize_onnx_graph(int8_raw, int8_path, run_ort_basic=False, opset=17)
    assert count_conv_integer(int8_path) == 0
    int8_mb = int8_path.stat().st_size / (1024.0 * 1024.0)
    assert int8_mb < 2.6, f"INT8 ONNX size {int8_mb:.2f} MB exceeded 2.6 MB budget"

    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    # Warmup + measure 3s clip CPU latency
    wav_np = wav_base.numpy()
    ort_int8 = sess_int8.run(None, {"audio": wav_np})
    for pt_t, ort_a in zip(out, ort_int8, strict=True):
        assert ort_a.shape == tuple(pt_t.shape)
        assert np.isfinite(ort_a).all()
    # Cosine similarity of INT8 vs FP32 spk_id should be very high
    cos_spk = float(np.dot(ort_int8[3][0], out.spk_id[0].numpy()))
    assert cos_spk > 0.98, f"INT8 spk_id cosine {cos_spk:.4f} too low"

    n_runs = 5
    t0 = time.perf_counter()
    for _ in range(n_runs):
        sess_int8.run(None, {"audio": wav_np})
    cpu_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    assert cpu_ms > 0.0


def test_dec_spk_dispersion_loss() -> None:
    from chotu_tts.v06.train_v06_sim import dec_spk_dispersion_loss

    spk_ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    # 1) Collapsed identical dec_spk -> high loss + finite gradients
    collapsed = torch.ones((4, 192), dtype=torch.float32, requires_grad=True)
    loss_collapsed = dec_spk_dispersion_loss(collapsed, spk_ids)
    assert torch.isfinite(loss_collapsed)
    assert float(loss_collapsed.item()) > 0.8
    loss_collapsed.backward()
    assert collapsed.grad is not None
    assert torch.isfinite(collapsed.grad).all()
    assert float(collapsed.grad.abs().sum().item()) > 0.0

    # 2) Orthogonal zero-mean dec_spk -> ~0 loss + finite gradients
    u = torch.eye(2, 192, dtype=torch.float32)
    orth_zero_mean = torch.stack([u[0], -u[0], u[1], -u[1]], dim=0).clone().requires_grad_(True)
    loss_orth = dec_spk_dispersion_loss(orth_zero_mean, spk_ids)
    assert torch.isfinite(loss_orth)
    assert float(loss_orth.item()) == pytest.approx(0.0, abs=1e-6)
    loss_orth.backward()
    assert orth_zero_mean.grad is not None
    assert torch.isfinite(orth_zero_mean.grad).all()
