"""Unit tests for chotu_tts.core modules (g2p, xsa, dsp, aligner, wespeaker, onnx_opt)."""

from __future__ import annotations

import numpy as np
import pytest

from chotu_tts.core import g2p

# ---------------------------------------------------------------------------
# G2P
# ---------------------------------------------------------------------------


def test_g2p_chotu_override_and_ids() -> None:
    assert "chotu" in g2p.WORD_OVERRIDES
    assert g2p.WORD_OVERRIDES["chotu"] == "ʧˈOtu"

    ipa = g2p.text_to_phonemes("Chotu")
    assert "ʧˈOtu" in ipa

    ids = g2p.phonemes_to_ids("ʧˈOtu")
    assert len(ids) == len("ʧˈOtu")
    assert all(0 <= i < g2p.VOCAB_SIZE for i in ids)

    text_ids = g2p.text_to_ids("Hello Chotu TTS.")
    assert len(text_ids) > 0
    assert all(isinstance(i, int) and 0 <= i < g2p.VOCAB_SIZE for i in text_ids)


# ---------------------------------------------------------------------------
# XSA / Attention / Conditioning blocks
# ---------------------------------------------------------------------------


def test_xsa_blocks_shapes() -> None:
    torch = pytest.importorskip("torch")
    from chotu_tts.core.xsa import (
        ExclusiveSelfAttention,
        FiLM,
        LoRALinear,
        RMSNorm,
        RotaryEmbedding,
        SwiGLU,
    )

    B, T, D = 2, 12, 64
    x = torch.randn(B, T, D)

    norm = RMSNorm(D)
    assert norm(x).shape == (B, T, D)

    rope = RotaryEmbedding(16)
    pos = torch.arange(T)
    q = torch.randn(B, 4, T, 16)
    q_rot = rope(q, pos)
    assert q_rot.shape == (B, 4, T, 16)

    attn = ExclusiveSelfAttention(dim=D, num_heads=4, num_kv_heads=2, window=8, lookahead=1)
    y = attn(x)
    assert y.shape == (B, T, D)
    assert torch.isfinite(y).all()

    ffn = SwiGLU(dim=D, ffn_mult=2)
    assert ffn(x).shape == (B, T, D)

    film = FiLM(cond_dim=32, feat_dim=D)
    cond = torch.randn(B, 32)
    assert film(x, cond).shape == (B, T, D)

    lora = LoRALinear(in_features=D, out_features=32, rank=4)
    assert lora(x).shape == (B, T, 32)


# ---------------------------------------------------------------------------
# DSP & Neural Vocoder
# ---------------------------------------------------------------------------


def test_dsp_vocoder_forward_and_ola_shapes() -> None:
    torch = pytest.importorskip("torch")
    from chotu_tts.core import dsp

    win = dsp.make_cola_sqrt_window_512()
    assert win.shape == (dsp.N_FFT_512,)
    assert np.isfinite(win).all()

    B, T = 2, 10
    log_f0 = torch.full((B, T), 5.0)
    voicing = torch.full((B, T), 0.8)
    mcep = torch.zeros(B, T, dsp.N_MCEP)
    bap = torch.full((B, T, dsp.N_BAP), -2.0)
    latent = torch.zeros(B, T, dsp.LATENT_DIM)

    pure_dsp = dsp.DSPVocoder()
    wav_dsp = pure_dsp(log_f0[:1], voicing[:1], mcep[:1], bap[:1])
    assert wav_dsp.shape == (1, T * dsp.HOP)
    assert torch.isfinite(wav_dsp).all()

    neural_voc = dsp.DSPNeuralVocoder(dim=32, mid_dim=64, head_mid=16, latent_dim=dsp.LATENT_DIM)
    wav_neural = neural_voc(log_f0, voicing, mcep, bap, latent=latent)
    assert wav_neural.shape == (B, T * dsp.HOP)
    assert torch.isfinite(wav_neural).all()


# ---------------------------------------------------------------------------
# MAS Aligner
# ---------------------------------------------------------------------------


def test_aligner_mas_monotonicity_and_padding_mask() -> None:
    torch = pytest.importorskip("torch")
    from chotu_tts.core.aligner import MASAligner

    B, P, F = 2, 6, 20
    aligner = MASAligner(enc_dim=32, feat_dim=16, align_dim=24)
    enc = torch.randn(B, P, 32)
    ac = torch.randn(B, F, 16)
    p_lens = torch.tensor([6, 4], dtype=torch.long)
    f_lens = torch.tensor([20, 14], dtype=torch.long)

    log_p = aligner.log_prob_matrix(enc, ac, p_lens=p_lens, f_lens=f_lens)
    assert log_p.shape == (B, P, F)

    # Verify padding mask: sample 1 has p_len=4, so padded phoneme indices >=4 must not have valid probs
    valid_probs = log_p[1, :4, :14].exp().sum(dim=0)
    assert torch.allclose(valid_probs, torch.ones_like(valid_probs), atol=1e-4)

    # Viterbi MAS produces non-negative durations summing to f_len (monotonic alignment)
    durs = aligner.viterbi_mas(log_p, p_lens=p_lens, f_lens=f_lens)
    assert len(durs) == B
    for i in range(B):
        d = durs[i]
        assert len(d) == int(p_lens[i])
        assert (d >= 0).all()
        assert int(d.sum()) == int(f_lens[i])

    loss = aligner.forward_sum_loss(log_p, p_lens=p_lens, f_lens=f_lens)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


# ---------------------------------------------------------------------------
# WeSpeaker Encoder
# ---------------------------------------------------------------------------


def test_wespeaker_forward_shape_and_l2_norm() -> None:
    torch = pytest.importorskip("torch")
    from chotu_tts.core.wespeaker import WeSpeakerResNet34PT

    model = WeSpeakerResNet34PT(onnx_path=None, orig_sr=24000, freeze=True)
    model.eval()
    wav = torch.randn(2, 24000)  # 1 second @ 24 kHz
    with torch.no_grad():
        emb = model(wav)

    assert emb.shape == (2, 256)
    assert torch.isfinite(emb).all()
    norms = emb.norm(p=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


# ---------------------------------------------------------------------------
# ONNX Optimization & Hygiene
# ---------------------------------------------------------------------------


def test_onnx_opt_dedup_opset_and_conv_integer() -> None:
    pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    from chotu_tts.core import onnx_opt

    # Build a tiny synthetic ONNX graph with duplicate initializers and unused opset import
    w = np.arange(12, dtype=np.float32).reshape(3, 4)
    init_a = numpy_helper.from_array(w, name="weight_dup_a")
    init_b = numpy_helper.from_array(w.copy(), name="weight_dup_b")

    x_in = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])
    y_out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])

    n1 = helper.make_node("MatMul", inputs=["x", "weight_dup_a"], outputs=["h1"], name="mm1")
    n2 = helper.make_node("MatMul", inputs=["x", "weight_dup_b"], outputs=["h2"], name="mm2")
    n3 = helper.make_node("Add", inputs=["h1", "h2"], outputs=["y"], name="add1")

    graph = helper.make_graph([n1, n2, n3], "tiny_test", [x_in], [y_out], initializer=[init_a, init_b])
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("ai.onnx.ml", 3),
        ],
    )

    assert onnx_opt.count_conv_integer(model) == 0

    deduped = onnx_opt.dedup_initializers(model)
    assert deduped == 1
    assert len(model.graph.initializer) == 1

    opsets = onnx_opt.enforce_opset_hygiene(model, opset=17)
    assert opsets == [("ai.onnx", 17)]

    onnx_opt.strip_metadata_and_value_info(model)
    onnx_opt.minify_onnx_names(model)
    assert {i.name for i in model.graph.input} == {"x"}
    assert {o.name for o in model.graph.output} == {"y"}

    # Verify ConvInteger detection on a model containing a ConvInteger node
    ci_node = helper.make_node("ConvInteger", inputs=["x", "w_q"], outputs=["z"], name="bad_ci")
    ci_graph = helper.make_graph([ci_node], "ci_test", [x_in], [y_out])
    ci_model = helper.make_model(ci_graph, opset_imports=[helper.make_opsetid("", 17)])
    assert onnx_opt.count_conv_integer(ci_model) == 1
