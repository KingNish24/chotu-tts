"""Independent verification suite for Chotu TTS v0.8 Multilingual."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from chotu_tts.core.g2p import VOCAB as BASE_VOCAB
from chotu_tts.v08.vocab_ipa import (
    EXTRA_IPA_45,
    LANG_TO_ID,
    NUM_LANGS_V08,
    PAD_ID_V08,
    TIER2_LANGS,
    UNIVERSAL_LANG_ID,
    VOCAB_SIZE_V08,
    build_universal_ipa_vocab,
    get_lang_id,
)


def test_universal_ipa_vocab_and_tier2_langs() -> None:
    vocab = build_universal_ipa_vocab()

    assert VOCAB_SIZE_V08 == 256
    assert PAD_ID_V08 == 255
    assert NUM_LANGS_V08 == 32
    assert len(TIER2_LANGS) == 18
    assert LANG_TO_ID["universal"] == 0
    assert UNIVERSAL_LANG_ID == 0
    assert get_lang_id("universal") == 0
    assert get_lang_id("en") == 1
    assert get_lang_id("en-US") == 1
    assert get_lang_id("xx-unknown") == 0

    # 0..178 preserved bit-for-bit from base Kokoro/Misaki vocab
    for sym, idx in BASE_VOCAB.items():
        assert 0 <= idx <= 178
        assert vocab[sym] == idx

    # Exact 45 extra IPA symbols mapped to 179..223
    assert len(EXTRA_IPA_45) == 45
    extra_ids = [vocab[sym] for sym in EXTRA_IPA_45]
    assert extra_ids == list(range(179, 224))
    assert max(vocab.values()) < PAD_ID_V08
    assert PAD_ID_V08 not in vocab.values()


def test_v08_model_forward_streaming_and_param_count() -> None:
    torch = pytest.importorskip("torch")
    from chotu_tts.models.v08 import (
        V08_STREAMING_INPUT_NAMES,
        V08_STREAMING_OUTPUT_NAMES,
        ChotuV08Config,
        ChotuV08Model,
    )

    model = ChotuV08Model(ChotuV08Config(use_aligner=False)).eval()
    assert model.onnx_param_count() == 1_095_415

    bsz, n_ph = 1, 8
    phoneme_ids = torch.randint(1, 224, (bsz, n_ph), dtype=torch.long)
    film_pack = torch.zeros(bsz, 2786)
    style_tokens = torch.zeros(bsz, 8, 192)
    prosody_stats = torch.zeros(bsz, 16)
    gt_durs = torch.full((n_ph,), 2, dtype=torch.long)

    with torch.no_grad():
        out = model(
            phoneme_ids,
            film_pack=film_pack,
            style_tokens=style_tokens,
            prosody_stats=prosody_stats,
            gt_durs=gt_durs,
            lang_id=torch.tensor([1], dtype=torch.long),
        )
    for key in ("waveform", "durs", "log_f0", "voicing", "mcep", "bap", "latent"):
        assert key in out
        assert torch.isfinite(out[key]).all(), f"Non-finite values in {key}"

    # Streaming wrapper: exact 15 inputs incl. lang_id & 10 outputs
    wrapper = model.to_streaming().eval()
    assert len(V08_STREAMING_INPUT_NAMES) == 15
    assert "lang_id" in V08_STREAMING_INPUT_NAMES
    assert len(wrapper.INPUT_NAMES) == 15
    assert len(V08_STREAMING_OUTPUT_NAMES) == 10

    states = wrapper.init_states(batch_size=1)
    lang_id = torch.tensor([1], dtype=torch.int64)
    with torch.no_grad():
        outs1 = wrapper(
            phoneme_ids,
            film_pack,
            style_tokens,
            prosody_stats,
            torch.tensor([4], dtype=torch.int64),
            *states,
            lang_id,
        )
        assert len(outs1) == 10
        assert torch.isfinite(outs1[0]).all()
        assert outs1[0].numel() > 0

        outs2 = wrapper(
            phoneme_ids[:, 4:],
            film_pack,
            style_tokens,
            prosody_stats,
            torch.tensor([4], dtype=torch.int64),
            *outs1[1:],
            torch.tensor([0], dtype=torch.int64),
        )
        assert len(outs2) == 10
        assert torch.isfinite(outs2[0]).all()
        assert outs2[0].numel() > 0


def test_load_v07_into_v08_and_zero_hz_f0_drift() -> None:
    torch = pytest.importorskip("torch")
    from chotu_tts.models.v07 import ChotuV07Config, ChotuV07Model
    from chotu_tts.models.v08 import ChotuV08Config, ChotuV08Model, load_v07_into_v08

    torch.manual_seed(7)
    v07 = ChotuV07Model(ChotuV07Config(use_aligner=False)).eval()
    with torch.no_grad():
        # Poison v0.7 direct_pitch_head.f0_net to verify load_v07_into_v08 skips it
        for p in v07.predictor.direct_pitch_head.f0_net.parameters():
            p.fill_(0.75)

    v08 = ChotuV08Model(ChotuV08Config(use_aligner=False)).eval()
    report = load_v07_into_v08(v08, v07.state_dict())

    assert "predictor.emb.weight" in report["transplanted"]
    # Bit-exact emb[:179] copy and pad_id=255 zeroed
    assert torch.equal(v08.predictor.emb.weight[:179], v07.predictor.emb.weight[:179])
    assert torch.equal(v08.predictor.emb.weight[PAD_ID_V08], torch.zeros(96))

    # DirectPitchHeadV08.f0_net final layer remains exact zero-init
    f0_final = v08.predictor.direct_pitch_head.f0_net[2]
    assert torch.equal(f0_final.weight, torch.zeros_like(f0_final.weight))
    assert torch.equal(f0_final.bias, torch.zeros_like(f0_final.bias))

    # lang_emb[0] strictly zeroed
    assert torch.equal(v08.predictor.lang_emb.weight[0], torch.zeros(96))

    # Adversarial lf0_bias = -0.30 must produce 0.00 Hz drift from speaker anchor
    lf0_mean = torch.tensor(5.15, dtype=torch.float32)
    lf0_std = torch.tensor(0.25, dtype=torch.float32)
    prosody_stats = torch.zeros(2, 16)
    prosody_stats[0, 0] = 0.6  # high speaker
    prosody_stats[1, 0] = -0.8  # low speaker
    prosody_stats[:, 1] = 0.5
    h = torch.randn(2, 32, 192)

    with torch.no_grad():
        lf0_clean, _ = v08.predictor.direct_pitch_head(
            h, prosody_stats, lf0_mean, lf0_std, lf0_bias=torch.zeros(2, 1)
        )
        lf0_adv, _ = v08.predictor.direct_pitch_head(
            h, prosody_stats, lf0_mean, lf0_std, lf0_bias=torch.full((2, 1), -0.30)
        )

    expected_lf0 = prosody_stats[:, 0:1] * lf0_std + lf0_mean
    expected_hz = torch.exp(expected_lf0)
    adv_hz = torch.exp(lf0_adv)
    clean_hz = torch.exp(lf0_clean)

    assert float((adv_hz - expected_hz).abs().max().item()) == pytest.approx(0.0, abs=1e-4)
    assert float((adv_hz - clean_hz).abs().max().item()) == 0.0


def test_train_v08_guards_and_no_ema(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from chotu_tts.models.v08 import ChotuV08Config, ChotuV08Model
    from chotu_tts.v08 import train_v08 as tv08

    # 1) Temperature-balanced language sampling p ∝ N^0.5
    counts = {"en": 10000, "es": 400, "hi": 100}
    langs, probs = tv08.compute_lang_sampling_probs(counts, alpha=0.5)
    assert langs == ["en", "es", "hi"]
    assert float(probs.sum()) == pytest.approx(1.0, abs=1e-9)
    # sqrt(10000)=100, sqrt(400)=20, sqrt(100)=10 -> ratios 10 : 2 : 1
    assert probs[0] / probs[1] == pytest.approx(5.0, rel=1e-6)
    assert probs[1] / probs[2] == pytest.approx(2.0, rel=1e-6)

    # 2) STRICT Detached-Encoder Guard: 0.0 grads on emb, encoder, dur_head, lang_emb;
    #    non-zero grads on style_tokens & dec_spk
    model = ChotuV08Model(ChotuV08Config(use_aligner=False))
    model.train()
    pred = model.predictor

    bsz, n_ph, n_fr = 2, 6, 12
    phoneme_ids = torch.randint(1, 200, (bsz, n_ph), dtype=torch.long)
    lang_id = torch.tensor([1, 2], dtype=torch.long)
    film_pack = torch.randn(bsz, 2786, requires_grad=True)
    style_tokens = torch.randn(bsz, 8, pred.dec_dim, requires_grad=True)
    prosody_stats = torch.zeros(bsz, 16)
    pos_feats = torch.randn(bsz, n_fr, 6)

    enc_spk, dec_spk, dec_film, _voc_film, lf0_bias, dur_bias = pred.unpack_conditioning(
        film_pack, prosody_stats=prosody_stats
    )
    enc_spk.retain_grad()
    dec_spk.retain_grad()

    enc, _log_dur = tv08.encode_phonemes_detached_guard(
        pred, phoneme_ids, enc_spk, lang_id=lang_id, dur_bias=dur_bias
    )
    assert not enc.requires_grad

    # Expand detached enc to n_fr frames and decode with live dec_spk & style_tokens
    exp_enc = enc[:, torch.arange(n_fr) % n_ph, :]
    lf0_p, v_log_p, mcep_p, bap_p, lat_p, _h = pred.decode_frames(
        exp_enc,
        pos_feats,
        dec_spk,
        dec_film,
        style_tokens=style_tokens,
        lf0_bias=lf0_bias,
        prosody_stats=prosody_stats,
    )
    loss = mcep_p.pow(2).mean() + bap_p.pow(2).mean() + v_log_p.pow(2).mean() + lat_p.pow(2).mean() + lf0_p.pow(2).mean()
    loss.backward()

    for mod_name in ("emb", "encoder", "dur_head", "lang_emb"):
        mod = getattr(pred, mod_name)
        for p_name, p in mod.named_parameters():
            grad_norm = 0.0 if p.grad is None else float(p.grad.abs().sum().item())
            assert grad_norm == 0.0, f"Expected 0.0 grad on {mod_name}.{p_name}, got {grad_norm}"

    assert enc_spk.grad is None or float(enc_spk.grad.abs().sum().item()) == 0.0
    assert dec_spk.grad is not None and float(dec_spk.grad.abs().sum().item()) > 0.0
    assert style_tokens.grad is not None and float(style_tokens.grad.abs().sum().item()) > 0.0

    # 3) z_f0_zero_mean_loss
    voi_w = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]])
    z_balanced = torch.tensor([[0.5, -0.5, 0.25, -0.25, 0.99, 0.99]])
    z_drifted = torch.tensor([[-0.4, -0.4, -0.4, -0.4, 0.0, 0.0]])
    assert float(tv08.z_f0_zero_mean_loss(z_balanced, voi_w).item()) == pytest.approx(0.0, abs=1e-7)
    assert float(tv08.z_f0_zero_mean_loss(z_drifted, voi_w).item()) == pytest.approx(0.16, abs=1e-6)

    # 4) Fail-fast on missing --warmstart / --resume
    with pytest.raises(FileNotFoundError):
        tv08.train_v08(tv08.V08TrainConfig(warmstart=tmp_path / "missing_v07.pt"))
    with pytest.raises(FileNotFoundError):
        tv08.train_v08(tv08.V08TrainConfig(resume=tmp_path / "missing_v08.pt"))

    # 5) Strictly NO EMA symbols or logic in train_v08.py
    src_path = Path(tv08.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assert "ema" not in node.name.lower(), f"Forbidden EMA definition: {node.name}"
        elif isinstance(node, ast.Name):
            assert "ema" not in node.id.lower(), f"Forbidden EMA identifier: {node.id}"
        elif isinstance(node, ast.Attribute):
            assert "ema" not in node.attr.lower(), f"Forbidden EMA attribute: {node.attr}"


def test_build_tier2_dry_run_and_export_v08(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    from chotu_tts.models.v08 import ChotuV08Config, ChotuV08Model
    from chotu_tts.v07.cloner import EndToEndReDimCAMClonerV07
    from chotu_tts.v08.build_tier2_data import run_dry_run_check
    from chotu_tts.v08.export_v08 import export_v08_checkpoint, stream_run_ort_v08

    # 1) Tier 2 data builder dry-run on tmp_path
    tier2_out = tmp_path / "tier2_dryrun"
    meta = run_dry_run_check(out_dir=tier2_out)
    assert meta["lang"] == "es"
    assert meta["n_clips"] == 2
    assert (tier2_out / "es" / "DONE").is_file()
    m48 = np.load(tier2_out / "es" / "mcep48.npy", mmap_mode="r")
    assert m48.dtype == np.float16
    assert m48.shape[1] == 48
    del m48

    # 2) Export v0.8 checkpoint to ONNX FP32 + INT8 on tmp_path
    cloner = EndToEndReDimCAMClonerV07().eval()
    model = ChotuV08Model(ChotuV08Config(use_aligner=False)).eval()
    ckpt_path = tmp_path / "v08_dummy.pt"
    torch.save(
        {
            "version": "v0.8",
            "cloner_config": cloner.get_config(),
            "pred_config": model.predictor.get_config(),
            "vocoder_config": model.vocoder.get_config(),
            "cloner_state_dict": cloner.state_dict(),
            "pred_state_dict": model.predictor.state_dict(),
            "vocoder_state_dict": model.vocoder.state_dict(),
        },
        ckpt_path,
    )

    export_dir = tmp_path / "onnx_v08"
    report = export_v08_checkpoint(ckpt_path, export_dir, threads=1, run_bench=False)

    assert report["total_conv_integer"] == 0
    int8_path = export_dir / "chotu_v08_int8.onnx"
    assert int8_path.is_file()
    assert int8_path.stat().st_size < int(1.35 * 1024 * 1024), (
        f"chotu_v08_int8.onnx too large: {int8_path.stat().st_size / (1024 * 1024):.3f} MB"
    )

    m_onnx = onnx.load(str(int8_path))
    in_names = [inp.name for inp in m_onnx.graph.input]
    assert "lang_id" in in_names
    assert len(in_names) == 15

    # Smoke-test streaming ORT inference with lang_id
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(int8_path), sess_options=so, providers=["CPUExecutionProvider"])
    wav, _dt, _ttfa = stream_run_ort_v08(
        sess,
        phoneme_ids=np.array([12, 24, 35, 18, 42, 15, 29, 8], dtype=np.int64),
        film_pack=np.zeros((1, 2786), dtype=np.float32),
        style_tokens=np.zeros((1, 8, 192), dtype=np.float32),
        prosody_stats=np.zeros((1, 16), dtype=np.float32),
        lang_id=1,
        chunk_size=4,
        halo=4,
    )
    assert len(wav) > 0
    assert bool(np.all(np.isfinite(wav)))
