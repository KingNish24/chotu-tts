"""Unit and integration tests for Chotu TTS v0.7 (Architecture, Cloner, Warmstart, Trainer, Export)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from chotu_tts.core.dsp import FS, HOP
from chotu_tts.models.v06 import ChotuV06Config, ChotuV06Model
from chotu_tts.models.v07 import (
    N_MCEP_V07,
    AdaChannelNorm1d,
    ChotuV07Config,
    ChotuV07Model,
    load_v06_into_v07,
)
from chotu_tts.v06.redim_cloner import EndToEndReDimCAMCloner
from chotu_tts.v06.voicepack import FILM_PACK_DIM, PROSODY_DIM, STYLE_TOKENS_SHAPE
from chotu_tts.v07 import train_v07 as train_v07_mod
from chotu_tts.v07.cloner import (
    EndToEndReDimCAMClonerV07,
    PhysicsFrontEnd86CMVNv07,
    load_v06_cloner_into_v07,
)
from chotu_tts.v07.export_v07 import export_v07_checkpoint
from chotu_tts.v07.extract_mcep48 import extract_mcep48_clip, extract_mcep48_dataset
from chotu_tts.v07.train_v07 import (
    MoCoQueueInfoNCE,
    augment_ref_audio_v07,
    build_v07_param_groups,
    compute_f0_bucket_probs,
    compute_wsd_lr,
    f0_distribution_match_loss,
    load_mcep48_mmap_and_stats,
    mcep48_l1_loss,
    style_token_orthogonality_loss,
)


def _make_sine_wave(sr: int, duration_s: float, f0_hz: float = 160.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float32) / float(sr)
    wav = (
        0.18 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.06 * np.sin(2.0 * np.pi * 2.0 * f0_hz * t)
        + 0.005 * rng.standard_normal(n)
    )
    return wav.astype(np.float32)


def test_v07_model_params_and_forward_and_streaming() -> None:
    torch.manual_seed(0)
    model = ChotuV07Model(ChotuV07Config(use_aligner=False)).eval()
    cloner = EndToEndReDimCAMClonerV07().eval()

    # Exact parameter counts
    assert model.onnx_param_count() == 1_085_111
    cloner_total = sum(p.numel() for p in cloner.parameters())
    cloner_ws = sum(p.numel() for p in cloner.cloner.ws_proj.parameters())
    assert cloner_total - cloner_ws == 2_002_210

    # Verify True AdaLN and Vocoder AdaIN are parameter-free
    assert model.predictor.decoder.norm1.weight is None
    assert model.predictor.decoder.norm2.weight is None
    assert all(isinstance(blk.norm, AdaChannelNorm1d) for blk in model.vocoder.blocks)
    assert model.predictor.n_mcep == N_MCEP_V07 == 48

    # Full forward pass
    ids = torch.randint(1, 50, (1, 10), dtype=torch.long)
    film_pack = torch.randn(1, FILM_PACK_DIM) * 0.1
    style_tokens = torch.randn(1, *STYLE_TOKENS_SHAPE) * 0.1
    prosody_stats = torch.randn(1, PROSODY_DIM) * 0.1
    gt_durs = torch.full((10,), 2, dtype=torch.long)

    with torch.no_grad():
        out = model(ids, film_pack, style_tokens, prosody_stats, gt_durs=gt_durs)

    assert out["mcep"].shape == (1, 20, 48)
    assert out["waveform"].shape == (1, 20 * HOP)
    for k, v in out.items():
        assert torch.isfinite(v).all(), f"Non-finite output in {k}"

    # Streaming chunked forward pass via to_streaming()
    wrapper = model.to_streaming().eval()
    states = wrapper.init_states(batch_size=1)
    chunks = [ids[:, :6], ids[:, 4:]]
    commit_lens = [torch.tensor([4], dtype=torch.int64), torch.tensor([6], dtype=torch.int64)]

    wav_parts = []
    with torch.no_grad():
        for chunk_ids, c_len in zip(chunks, commit_lens):
            res = wrapper(chunk_ids, film_pack, style_tokens, prosody_stats, c_len, *states)
            audio_chunk = res[0]
            states = res[1:]
            assert audio_chunk.ndim == 2 and audio_chunk.shape[0] == 1
            assert audio_chunk.shape[1] > 0
            assert torch.isfinite(audio_chunk).all()
            wav_parts.append(audio_chunk)

    stream_wav = torch.cat(wav_parts, dim=1)
    assert stream_wav.shape[1] > 0
    assert torch.isfinite(stream_wav).all()


def test_v07_cloner_forward_and_physics_anchor() -> None:
    torch.manual_seed(1)
    cloner = EndToEndReDimCAMClonerV07().eval()
    assert isinstance(cloner.frontend, PhysicsFrontEnd86CMVNv07)
    assert cloner.frontend.wk_f0_temp == pytest.approx(40.0)

    wav_low = _make_sine_wave(16000, 2.0, f0_hz=100.0, seed=1)
    wav_high = _make_sine_wave(16000, 2.0, f0_hz=260.0, seed=2)
    batch_wav = torch.from_numpy(np.stack([wav_low, wav_high], axis=0))

    with torch.no_grad():
        feats, raw_prosody = cloner.frontend(batch_wav)
        out = cloner(batch_wav)
        out_ws, ws_emb = cloner.forward_with_ws(batch_wav)

    assert feats.shape[0] == 2 and feats.shape[1] == 86
    assert raw_prosody.shape == (2, PROSODY_DIM)
    assert out.film_pack.shape == (2, FILM_PACK_DIM)
    assert out.style_tokens.shape == (2, *STYLE_TOKENS_SHAPE)
    assert out.prosody_stats.shape == (2, PROSODY_DIM)
    assert out.spk_id.shape == (2, 192)
    assert ws_emb.shape == (2, 256)

    # style_tokens must be live (non-zero)
    assert float(out.style_tokens.abs().max().item()) > 1e-3
    assert torch.allclose(out.style_tokens, out_ws.style_tokens, atol=1e-6)
    assert torch.allclose(out.prosody_stats, out_ws.prosody_stats, atol=1e-6)

    # Physics-anchored prosody_stats: high-F0 speaker must have higher f0_mean (idx 0) than low-F0 speaker
    assert float(raw_prosody[1, 0].item()) > float(raw_prosody[0, 0].item()) + 1.0
    assert float(out.prosody_stats[1, 0].item()) > float(out.prosody_stats[0, 0].item()) + 0.5

    # Unit-norm speaker embeddings
    assert torch.allclose(out.spk_id.norm(dim=-1), torch.ones(2), atol=1e-4)
    assert torch.allclose(ws_emb.norm(dim=-1), torch.ones(2), atol=1e-4)


def test_surgical_warmstart_v06_into_v07() -> None:
    torch.manual_seed(2)
    v06_model = ChotuV06Model(ChotuV06Config(use_aligner=False))
    v06_cloner = EndToEndReDimCAMCloner()

    # Force v0.6 style_xattn.out_proj to exact zeros (as in v0.6 init)
    with torch.no_grad():
        v06_model.predictor.style_xattn.out_proj.weight.zero_()
        v06_model.predictor.style_xattn.out_proj.bias.zero_()
        v06_model.predictor.mcep_mean.copy_(torch.linspace(-2.0, 2.0, 36))
        v06_model.predictor.mcep_std.copy_(torch.linspace(0.5, 1.5, 36))

    v06_ckpt = {
        "pred_state_dict": v06_model.predictor.state_dict(),
        "vocoder_state_dict": v06_model.vocoder.state_dict(),
        "cloner_state_dict": v06_cloner.state_dict(),
    }

    v07_model = ChotuV07Model(ChotuV07Config(use_aligner=False))
    v07_cloner = EndToEndReDimCAMClonerV07()

    rep_tts = load_v06_into_v07(v07_model, v06_ckpt)
    rep_cl = load_v06_cloner_into_v07(v07_cloner, v06_ckpt)

    # MCEP 0..35 exact copy, 36..47 zeros in out_head & vocoder.stem.0
    v06_out_w = v06_model.predictor.out_head.weight
    v07_out_w = v07_model.predictor.out_head.weight
    assert torch.allclose(v07_out_w[:36], v06_out_w[2:38])
    assert torch.all(v07_out_w[36:48] == 0.0)
    assert torch.allclose(v07_out_w[48:], v06_out_w[38:])

    # DirectPitchHead.v_head initialized from v0.6 voicing slice (idx=1)
    assert v07_model.predictor.direct_pitch_head is not None
    assert torch.allclose(v07_model.predictor.direct_pitch_head.v_head.weight, v06_out_w[1:2])
    assert torch.allclose(
        v07_model.predictor.direct_pitch_head.v_head.bias,
        v06_model.predictor.out_head.bias[1:2],
    )

    # mcep_mean / mcep_std 0..35 copied, 36..47 padded (0.0 / 1.0)
    assert torch.allclose(v07_model.predictor.mcep_mean[:36], v06_model.predictor.mcep_mean)
    assert torch.all(v07_model.predictor.mcep_mean[36:] == 0.0)
    assert torch.allclose(v07_model.predictor.mcep_std[:36], v06_model.predictor.mcep_std)
    assert torch.all(v07_model.predictor.mcep_std[36:] == 1.0)

    # Vocoder stem.0.weight: [0..1] lf0+v, [2..37] mcep 0..35, [38..49] zeros, [50..] bap+latent
    v06_stem_w = v06_model.vocoder.stem[0].weight
    v07_stem_w = v07_model.vocoder.stem[0].weight
    assert torch.allclose(v07_stem_w[:, :2, :], v06_stem_w[:, :2, :])
    assert torch.allclose(v07_stem_w[:, 2:38, :], v06_stem_w[:, 2:38, :])
    assert torch.all(v07_stem_w[:, 38:50, :] == 0.0)
    assert torch.allclose(v07_stem_w[:, 50:, :], v06_stem_w[:, 38:, :])

    # style_xattn.out_proj woken from zeros
    assert rep_tts["woke_style_xattn"] is True
    assert float(v07_model.predictor.style_xattn.out_proj.weight.abs().max().item()) > 0.0

    # Cloner warmstart loaded backbone & left style_extractor as new
    assert len(rep_cl["loaded"]) > 20
    assert any("style_extractor" in k for k in rep_cl["new"])


def test_v07_gradient_flow() -> None:
    torch.manual_seed(3)
    cloner = EndToEndReDimCAMClonerV07().train()
    model = ChotuV07Model(ChotuV07Config(use_aligner=False)).train()

    audio = torch.from_numpy(_make_sine_wave(16000, 1.5, f0_hz=180.0, seed=3)).unsqueeze(0)
    cloner_out = cloner(audio)
    cloner_out.style_tokens.retain_grad()

    enc_spk, dec_spk, dec_film, voc_film, lf0_bias, dur_bias = model.predictor.unpack_conditioning(
        cloner_out.film_pack, prosody_stats=cloner_out.prosody_stats
    )
    dec_film.retain_grad()

    ids = torch.randint(1, 40, (1, 8), dtype=torch.long)
    enc, _ = model.predictor.encode_phonemes(ids, enc_spk, p_mask=None, dur_bias=dur_bias)
    durs = torch.full((8,), 2, dtype=torch.long)
    exp_enc, pos_feats = model.predictor.build_expansion_single(enc, durs, frame_offset=0)
    lf0, v_log, mcep, bap, lat, _ = model.predictor.decode_frames(
        exp_enc,
        pos_feats,
        dec_spk,
        dec_film,
        style_tokens=cloner_out.style_tokens,
        lf0_bias=lf0_bias,
        f_mask=None,
        style_dropout_p=0.0,
        prosody_stats=cloner_out.prosody_stats,
    )
    loss = lf0.pow(2).mean() + v_log.pow(2).mean() + mcep.pow(2).mean() + bap.pow(2).mean() + lat.pow(2).mean()
    loss.backward()

    assert cloner_out.style_tokens.grad is not None
    assert float(cloner_out.style_tokens.grad.abs().sum().item()) > 0.0

    se_grad_sum = sum(
        float(p.grad.abs().sum().item())
        for p in cloner.cloner.style_extractor.parameters()
        if p.grad is not None
    )
    assert se_grad_sum > 0.0

    assert dec_film.grad is not None
    assert float(dec_film.grad.abs().sum().item()) > 0.0

    assert model.predictor.direct_pitch_head is not None
    dph_grad_sum = sum(
        float(p.grad.abs().sum().item())
        for p in model.predictor.direct_pitch_head.parameters()
        if p.grad is not None
    )
    assert dph_grad_sum > 0.0


def test_train_v07_losses_schedules_and_no_ema() -> None:
    torch.manual_seed(4)
    rng = np.random.default_rng(4)

    # 1) MoCoQueueInfoNCE: finite, differentiable, enqueues into ring buffer
    moco = MoCoQueueInfoNCE(dim=64, queue_size=8, temperature=0.07)
    q = torch.randn(4, 64, requires_grad=True)
    k = torch.randn(4, 64)
    l_nce1 = moco(q, k, [10, 11, 12, 13])
    assert torch.isfinite(l_nce1)
    l_nce1.backward()
    assert q.grad is not None and float(q.grad.abs().sum().item()) > 0.0
    assert moco.ptr == 4
    l_nce2 = moco(torch.randn(4, 64), torch.randn(4, 64), [20, 21, 22, 23])
    assert torch.isfinite(l_nce2)
    assert moco.ptr == 0  # wrapped around queue_size=8

    # 2) style_token_orthogonality_loss: 0 for orthonormal, > 0 for collapsed
    eye_tokens = torch.eye(8, 192).unsqueeze(0)
    collapsed_tokens = torch.ones(1, 8, 192)
    assert float(style_token_orthogonality_loss(eye_tokens).item()) < 1e-3
    assert float(style_token_orthogonality_loss(collapsed_tokens).item()) > 5.0

    # 3) mcep48_l1_loss: high-order dims 36..47 weighted 1.5x vs 0..35
    gt = torch.zeros(2, 10, 48)
    mask = torch.ones(2, 10)
    pred_lo = torch.zeros(2, 10, 48)
    pred_lo[:, :, :12] = 1.0
    pred_hi = torch.zeros(2, 10, 48)
    pred_hi[:, :, 36:48] = 1.0
    loss_lo = float(mcep48_l1_loss(pred_lo, gt, mask, hi_weight=1.5).item())
    loss_hi = float(mcep48_l1_loss(pred_hi, gt, mask, hi_weight=1.5).item())
    assert loss_hi == pytest.approx(1.5 * loss_lo, rel=1e-5)

    # 4) f0_distribution_match_loss
    lf0_p = torch.full((2, 16), 5.0, requires_grad=True)
    v_prob = torch.ones(2, 16)
    f_mask = torch.ones(2, 16)
    l_f0_dist = f0_distribution_match_loss(
        lf0_p, v_prob, f_mask, ref_lf0_mean=torch.tensor([4.8, 5.2]), ref_lf0_std=torch.tensor([0.1, 0.2])
    )
    assert torch.isfinite(l_f0_dist) and float(l_f0_dist.item()) > 0.0
    l_f0_dist.backward()
    assert lf0_p.grad is not None

    # 5) compute_wsd_lr: warmup -> flat plateau -> cosine decay
    lr_w = compute_wsd_lr(step=50, base_lr=3e-4, min_lr=1e-5, warmup_steps=100, total_steps=1000)
    lr_p = compute_wsd_lr(step=500, base_lr=3e-4, min_lr=1e-5, warmup_steps=100, total_steps=1000)
    lr_d = compute_wsd_lr(step=900, base_lr=3e-4, min_lr=1e-5, warmup_steps=100, total_steps=1000)
    lr_end = compute_wsd_lr(step=1000, base_lr=3e-4, min_lr=1e-5, warmup_steps=100, total_steps=1000)
    assert lr_w < lr_p == pytest.approx(3e-4)
    assert lr_end < lr_d < lr_p
    assert lr_end == pytest.approx(1e-5)

    # 6) compute_f0_bucket_probs: equal probability mass per active bucket
    lf0_means = np.log(np.array([95.0, 100.0, 150.0, 160.0, 170.0, 180.0, 240.0], dtype=np.float32))
    probs = compute_f0_bucket_probs(lf0_means, np.arange(len(lf0_means)))
    assert probs.sum() == pytest.approx(1.0)
    assert probs[:2].sum() == pytest.approx(1.0 / 3.0)
    assert probs[2:6].sum() == pytest.approx(1.0 / 3.0)
    assert probs[6:].sum() == pytest.approx(1.0 / 3.0)

    # 7) augment_ref_audio_v07: preserves shape & finiteness, modifies when aug_prob=1.0
    wav = torch.from_numpy(_make_sine_wave(16000, 2.0, 150.0)).unsqueeze(0)
    wav_aug = augment_ref_audio_v07(wav, rng, aug_prob=1.0)
    assert wav_aug.shape == wav.shape
    assert torch.isfinite(wav_aug).all()
    assert float((wav_aug - wav).abs().max().item()) > 1e-3

    # 8) build_v07_param_groups: 2 groups (new_woken 1.0x vs backbone 0.25x)
    cloner = EndToEndReDimCAMClonerV07()
    model = ChotuV07Model(ChotuV07Config(use_aligner=False))
    groups = build_v07_param_groups(cloner, model, peak_lr=3e-4, backbone_mult=0.25)
    assert len(groups) == 2
    by_name = {g["group_name"]: g for g in groups}
    assert by_name["new_woken"]["lr"] == pytest.approx(3e-4)
    assert by_name["backbone"]["lr"] == pytest.approx(7.5e-5)
    assert len(by_name["new_woken"]["params"]) > 0
    assert len(by_name["backbone"]["params"]) > 0

    # 9) Verify NO EMA exists in train_v07.py
    src = inspect.getsource(train_v07_mod)
    assert "ema_model" not in src.lower()
    assert "update_ema" not in src.lower()
    assert "ema_decay" not in src.lower()
    assert "AveragedModel" not in src


def test_extract_mcep48_clip_and_dataset(tmp_path: Path) -> None:
    wav = _make_sine_wave(FS, 0.5, f0_hz=150.0, seed=5)
    t_len = 20
    mcep = extract_mcep48_clip(wav, t_len=t_len)
    assert mcep.shape == (t_len, 48)
    assert np.all(np.isfinite(mcep))

    # Build tiny synthetic v04_data dir with 2 clips (1 train, 1 eval)
    data_dir = tmp_path / "v04_data"
    out_dir = tmp_path / "v07_mcep48"
    data_dir.mkdir()

    ogg_path = data_dir / "audio.ogg.bin"
    a_offs = []
    a_lens = []
    with open(ogg_path, "wb") as f:
        for seed in (10, 11):
            clip_wav = _make_sine_wave(FS, 0.5, f0_hz=140.0 + seed * 5.0, seed=seed)
            a_offs.append(f.tell())
            buf_path = tmp_path / f"clip_{seed}.ogg"
            sf.write(buf_path, clip_wav, FS, format="OGG", subtype="VORBIS")
            raw = buf_path.read_bytes()
            f.write(raw)
            a_lens.append(len(raw))

    np.save(data_dir / "audio_offsets.npy", np.array(a_offs, dtype=np.int64))
    np.save(data_dir / "audio_lens.npy", np.array(a_lens, dtype=np.int32))
    np.save(data_dir / "frame_offsets.npy", np.array([0, 20, 40], dtype=np.int32))
    np.save(data_dir / "split.npy", np.array([0, 2], dtype=np.int8))

    stats = extract_mcep48_dataset(data_dir, out_dir, log_every=0)
    assert stats["n_mcep"] == 48
    assert stats["total_frames"] == 40
    assert stats["train_frames"] == 20

    mm, mean48, std48 = load_mcep48_mmap_and_stats(out_dir)
    assert mm.shape == (40, 48)
    assert mm.dtype == np.float16
    assert mean48.shape == (48,) and std48.shape == (48,)
    assert np.all(np.isfinite(mean48)) and np.all(std48 > 0.0)


def test_export_v07_end_to_end(tmp_path: Path) -> None:
    torch.manual_seed(6)
    cloner = EndToEndReDimCAMClonerV07().eval()
    model = ChotuV07Model(ChotuV07Config(use_aligner=False)).eval()

    ckpt_path = tmp_path / "v07_test.pt"
    torch.save(
        {
            "version": "v0.7",
            "cloner_config": cloner.get_config(),
            "pred_config": model.predictor.get_config(),
            "vocoder_config": model.vocoder.get_config(),
            "cloner_state_dict": cloner.state_dict(),
            "pred_state_dict": model.predictor.state_dict(),
            "vocoder_state_dict": model.vocoder.state_dict(),
        },
        ckpt_path,
    )

    out_dir = tmp_path / "export_v07"
    report = export_v07_checkpoint(ckpt_path=ckpt_path, out_dir=out_dir, threads=2, run_bench=False)

    assert report["total_conv_integer"] == 0
    assert (out_dir / "export_report.json").is_file()
    parsed = json.loads((out_dir / "export_report.json").read_text(encoding="utf-8"))
    assert parsed["total_conv_integer"] == 0

    tts_int8_mb = (out_dir / "chotu_v07_int8.onnx").stat().st_size / (1024.0 * 1024.0)
    cloner_int8_mb = (out_dir / "cloner_v07_int8.onnx").stat().st_size / (1024.0 * 1024.0)
    assert tts_int8_mb < 1.35, f"chotu_v07_int8.onnx too large: {tts_int8_mb:.3f} MB"
    assert cloner_int8_mb < 2.50, f"cloner_v07_int8.onnx too large: {cloner_int8_mb:.3f} MB"
