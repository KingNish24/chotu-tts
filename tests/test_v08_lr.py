"""Unit tests for Chotu TTS v0.8-LR (1-Step Latent GAN Refiner)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from chotu_tts.models.v08 import ChotuV08Model
from chotu_tts.models.v08_lr import (
    LR_BAP_MAX,
    LR_BAP_MIN,
    LR_LATENT_DIM,
    LR_LF0_MAX,
    LR_LF0_MIN,
    ChotuLatentRefiner,
    ChotuV08LRConfig,
    ChotuV08LRModel,
)
from chotu_tts.v06.voicepack import FILM_PACK_DIM, PROSODY_DIM, STYLE_TOKENS_SHAPE

V08_CKPT_PATH = Path(r"C:\Users\DELL\tiny-dsp-tts\output\v081_final\v08_joint_best.pt")


def _make_dummy_inputs(bsz: int = 1, n_ph: int = 12, seed: int = 0) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, 170, (bsz, n_ph), generator=g, dtype=torch.long)
    film_pack = torch.randn((bsz, FILM_PACK_DIM), generator=g) * 0.1
    style_tokens = torch.randn((bsz, *STYLE_TOKENS_SHAPE), generator=g) * 0.1
    prosody_stats = torch.randn((bsz, PROSODY_DIM), generator=g) * 0.2
    return ids, film_pack, style_tokens, prosody_stats


def test_v08_lr_param_budget() -> None:
    model = ChotuV08LRModel(ChotuV08LRConfig())
    refiner_params = sum(p.numel() for p in model.refiner.parameters())
    total_params = sum(p.numel() for p in model.parameters())

    assert refiner_params <= 520_000, f"Refiner params {refiner_params:,} > 520,000"
    assert total_params <= 1_620_000, f"Total v0.8-LR params {total_params:,} > 1,620,000"
    assert model.onnx_param_count() <= 1_620_000


def test_refiner_norm_stats_and_pack_unpack() -> None:
    refiner = ChotuLatentRefiner()
    mean = torch.linspace(-1.0, 1.0, LR_LATENT_DIM)
    std = torch.linspace(0.0, 2.0, LR_LATENT_DIM)
    refiner.set_norm_stats(mean, std)

    assert torch.allclose(refiner.latent_mean, mean)
    assert torch.all(refiner.latent_std >= 0.05)

    mcep = torch.randn(2, 17, 48)
    bap = torch.rand(2, 17, 5)
    lf0 = torch.empty(2, 17).uniform_(4.2, 5.6)

    x = refiner.pack_latent(mcep, bap, lf0)
    assert x.shape == (2, 17, LR_LATENT_DIM)

    x_rt = refiner.denormalize(refiner.normalize(x))
    assert torch.allclose(x_rt, x, atol=1e-5)

    m2, b2, f2 = refiner.unpack_latent(x)
    assert torch.equal(m2, mcep)
    assert torch.equal(b2, bap)
    assert torch.equal(f2, lf0)


def test_refiner_zero_init_identity_and_masking() -> None:
    torch.manual_seed(42)
    refiner = ChotuLatentRefiner().eval()
    refiner.set_norm_stats(torch.randn(LR_LATENT_DIM) * 0.5, torch.rand(LR_LATENT_DIM) + 0.2)

    bsz, frames = 2, 24
    mcep_p = torch.randn(bsz, frames, 48)
    bap_p = torch.randn(bsz, frames, 5)  # intentionally includes values outside [0, 1]
    lf0_p = torch.empty(bsz, frames).uniform_(3.5, 6.5)  # intentionally includes values outside [3.85, 6.2]
    v_prob_p = torch.rand(bsz, frames)
    h_dec = torch.randn(bsz, frames, 192)
    dec_spk = torch.randn(bsz, 192)
    f_mask = torch.ones(bsz, frames, dtype=torch.bool)
    f_mask[1, 16:] = False

    with torch.no_grad():
        mcep_out, bap_out, lf0_out = refiner(mcep_p, bap_p, lf0_p, v_prob_p, h_dec, dec_spk, f_mask=f_mask)

    assert torch.allclose(mcep_out, mcep_p, atol=1e-5)
    assert torch.allclose(bap_out, bap_p.clamp(LR_BAP_MIN, LR_BAP_MAX), atol=1e-5)
    assert torch.allclose(lf0_out, lf0_p.clamp(LR_LF0_MIN, LR_LF0_MAX), atol=1e-5)

    # Perturb out_proj and confirm padded frames still get exact zero delta
    with torch.no_grad():
        refiner.out_proj.weight.fill_(0.05)
        refiner.out_proj.bias.fill_(0.1)
        x_norm = refiner.normalize(refiner.pack_latent(mcep_p, bap_p, lf0_p))
        x_out_norm = refiner.forward_norm(x_norm, h_dec, dec_spk, v_prob_p, f_mask=f_mask)

    assert torch.allclose(x_out_norm[1, 16:], x_norm[1, 16:], atol=1e-6)
    assert not torch.allclose(x_out_norm[1, :16], x_norm[1, :16], atol=1e-4)


def test_synthesize_lr_matches_v08_at_zero_init() -> None:
    torch.manual_seed(7)
    model = ChotuV08LRModel(ChotuV08LRConfig()).eval()
    ids, film_pack, style_tokens, prosody_stats = _make_dummy_inputs(bsz=1, n_ph=10, seed=7)

    with torch.no_grad():
        base_out = ChotuV08Model.forward(
            model,
            ids,
            film_pack,
            style_tokens,
            prosody_stats,
            lang_id=0,
            center_z=True,
        )
        wav_lr, lr_dict = model.synthesize_lr(
            ids,
            film_pack,
            style_tokens=style_tokens,
            prosody_stats=prosody_stats,
            lang_id=0,
            dur_scale=1.0,
            center_z=True,
        )

    assert wav_lr.shape == base_out["waveform"].shape
    assert torch.allclose(lr_dict["mcep"], base_out["mcep"], atol=1e-5)
    assert torch.allclose(lr_dict["bap"], base_out["bap"], atol=1e-5)
    assert torch.allclose(lr_dict["log_f0"], base_out["log_f0"], atol=1e-5)
    assert torch.allclose(lr_dict["voicing"], base_out["voicing"], atol=1e-5)
    assert torch.allclose(wav_lr, base_out["waveform"], atol=1e-4)


def test_refiner_gradient_flow() -> None:
    torch.manual_seed(11)
    refiner = ChotuLatentRefiner().train()

    # Step-0 gradient flow through forward_norm (out_proj is zero-init)
    x_norm = torch.randn(2, 16, LR_LATENT_DIM, requires_grad=True)
    h_dec = torch.randn(2, 16, 192, requires_grad=True)
    dec_spk = torch.randn(2, 192, requires_grad=True)
    v_prob = torch.rand(2, 16)
    f_mask = torch.ones(2, 16, dtype=torch.bool)
    f_mask[0, 12:] = False

    out_norm = refiner.forward_norm(x_norm, h_dec, dec_spk, v_prob, f_mask=f_mask)
    loss_norm = out_norm.pow(2).mean()
    loss_norm.backward()

    assert x_norm.grad is not None and x_norm.grad.abs().sum() > 0
    assert refiner.out_proj.weight.grad is not None and refiner.out_proj.weight.grad.abs().sum() > 0

    # Full-network gradient flow through forward after non-zero out_proj & adaln_up init
    refiner.zero_grad()
    with torch.no_grad():
        refiner.out_proj.weight.normal_(0.0, 0.02)
        for blk in refiner.blocks:
            blk.adaln_up.weight.normal_(0.0, 0.02)

    mcep_p = torch.randn(2, 16, 48, requires_grad=True)
    bap_p = torch.empty(2, 16, 5).uniform_(0.1, 0.9).requires_grad_(True)
    lf0_p = torch.empty(2, 16).uniform_(4.2, 5.6).requires_grad_(True)
    h_dec2 = torch.randn(2, 16, 192, requires_grad=True)
    dec_spk2 = torch.randn(2, 192, requires_grad=True)

    mcep_o, bap_o, lf0_o = refiner(mcep_p, bap_p, lf0_p, v_prob, h_dec2, dec_spk2, f_mask=f_mask)
    loss = mcep_o.pow(2).mean() + bap_o.pow(2).mean() + lf0_o.pow(2).mean()
    loss.backward()

    for tensor in (mcep_p, bap_p, lf0_p, h_dec2, dec_spk2):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0

    for name, param in refiner.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
        assert param.grad.abs().sum() > 0, f"Zero grad for {name}"


@pytest.mark.skipif(not V08_CKPT_PATH.exists(), reason="v08_joint_best.pt checkpoint not present")
def test_load_v08_checkpoint_and_synthesize_lr() -> None:
    model = ChotuV08LRModel(ChotuV08LRConfig()).eval()
    info = model.load_v08_checkpoint(V08_CKPT_PATH, strict_base=True)

    assert info["pred_missing"] == []
    assert info["pred_unexpected"] == []
    assert info["voc_missing"] == []
    assert info["voc_unexpected"] == []
    assert torch.count_nonzero(model.refiner.out_proj.weight) == 0

    ids, film_pack, style_tokens, prosody_stats = _make_dummy_inputs(bsz=1, n_ph=14, seed=99)
    with torch.no_grad():
        base_out = ChotuV08Model.forward(
            model,
            ids,
            film_pack,
            style_tokens,
            prosody_stats,
            lang_id=0,
            center_z=True,
        )
        wav_lr, lr_dict = model.synthesize_lr(
            ids,
            film_pack,
            style_tokens=style_tokens,
            prosody_stats=prosody_stats,
            lang_id=0,
            dur_scale=1.0,
            center_z=True,
        )

    assert torch.isfinite(wav_lr).all()
    assert wav_lr.shape == base_out["waveform"].shape
    assert set(lr_dict.keys()) == {"mcep", "bap", "log_f0", "voicing"}
    assert torch.allclose(wav_lr, base_out["waveform"], atol=1e-4)
