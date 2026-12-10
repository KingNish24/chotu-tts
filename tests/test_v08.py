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
    from chotu_tts.models.v08 import (
        FRONTEND_LF0_MEAN,
        FRONTEND_LF0_STD,
        ChotuV08Config,
        ChotuV08Model,
        load_v07_into_v08,
    )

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

    expected_lf0 = prosody_stats[:, 0:1] * FRONTEND_LF0_STD + FRONTEND_LF0_MEAN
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


def test_direct_pitch_head_frontend_scale_and_param_groups() -> None:
    torch = pytest.importorskip("torch")
    from chotu_tts.core.aligner import MASAligner
    from chotu_tts.models.v08 import (
        FRONTEND_LF0_MEAN,
        FRONTEND_LF0_STD,
        ChotuV08Config,
        ChotuV08Model,
    )
    from chotu_tts.v07.cloner import EndToEndReDimCAMClonerV07
    from chotu_tts.v08 import train_v08 as tv08

    # 1) Step-0 DirectPitchHeadV08 F0 accuracy within +-5 Hz across 100..250 Hz
    #    even when predictor.lf0_mean=5.2737, predictor.lf0_std=0.5348 (v0.4 dataset stats)
    model = ChotuV08Model(ChotuV08Config(use_aligner=False)).eval()
    with torch.no_grad():
        model.predictor.lf0_mean.fill_(5.2737)
        model.predictor.lf0_std.fill_(0.5348)

    target_hz = torch.tensor([100.0, 125.0, 150.0, 185.0, 220.0, 250.0], dtype=torch.float32)
    target_lf0 = torch.log(target_hz)
    # PhysicsFrontEnd86CMVNv07 normalization: (log_f0 - 4.95303) / 0.32925
    prosody_stats = torch.zeros(len(target_hz), 16, dtype=torch.float32)
    prosody_stats[:, 0] = (target_lf0 - FRONTEND_LF0_MEAN) / FRONTEND_LF0_STD
    prosody_stats[:, 1] = 0.5
    h = torch.randn(len(target_hz), 24, 192)

    with torch.no_grad():
        pred_lf0, _ = model.predictor.direct_pitch_head(
            h,
            prosody_stats=prosody_stats,
            lf0_mean=model.predictor.lf0_mean,
            lf0_std=model.predictor.lf0_std,
        )
    pred_hz = torch.exp(pred_lf0).mean(dim=-1)
    max_err_hz = float((pred_hz - target_hz).abs().max().item())
    assert max_err_hz <= 5.0, f"Step-0 DirectPitchHeadV08 F0 error {max_err_hz:.3f} Hz > 5 Hz"

    # 2) Verify loop_emb and converged modules are NOT in 1.0x new_woken group
    cloner = EndToEndReDimCAMClonerV07()
    for p in cloner.parameters():
        p.requires_grad_(False)
    for p in model.parameters():
        p.requires_grad_(True)
    mas = MASAligner(enc_dim=model.predictor.enc_dim, feat_dim=38)
    mas.requires_grad_(True)

    groups = tv08.build_v08_param_groups(cloner, model, peak_lr=1.5e-4, backbone_mult=0.25, mas=mas, mas_mult=1.0)
    by_name = {g["group_name"]: g for g in groups}
    assert set(by_name) == {"new_woken", "backbone", "mas"}
    assert by_name["new_woken"]["lr_mult"] == pytest.approx(1.0)
    assert by_name["backbone"]["lr_mult"] == pytest.approx(0.25)
    assert by_name["mas"]["lr_mult"] == pytest.approx(1.0)

    new_ids = {id(p) for p in by_name["new_woken"]["params"]}
    backbone_ids = {id(p) for p in by_name["backbone"]["params"]}
    mas_ids = {id(p) for p in by_name["mas"]["params"]}

    # predictor.emb.weight, lang_emb.weight, direct_pitch_head -> 1.0x
    assert id(model.predictor.emb.weight) in new_ids
    assert id(model.predictor.lang_emb.weight) in new_ids
    for p in model.predictor.direct_pitch_head.parameters():
        assert id(p) in new_ids
    for p in mas.parameters():
        assert id(p) in mas_ids

    # loop_emb, vocoder, out_head, style_xattn, dur_head -> 0.25x backbone
    loop_emb_params = [p for n, p in model.predictor.named_parameters() if "loop_emb" in n]
    assert len(loop_emb_params) > 0
    for p in loop_emb_params:
        assert id(p) not in new_ids
        assert id(p) in backbone_ids
    for p in model.vocoder.parameters():
        assert id(p) in backbone_ids
    for p in model.predictor.out_head.parameters():
        assert id(p) in backbone_ids
    for p in model.predictor.style_xattn.parameters():
        assert id(p) in backbone_ids
    for p in model.predictor.dur_head.parameters():
        assert id(p) in backbone_ids

    # Stage 3 MAS uses 0.25x LR
    groups_s3 = tv08.build_v08_param_groups(cloner, model, peak_lr=1.5e-4, backbone_mult=0.25, mas=mas, mas_mult=0.25)
    by_name_s3 = {g["group_name"]: g for g in groups_s3}
    assert by_name_s3["mas"]["lr_mult"] == pytest.approx(0.25)
    assert tv08.V08TrainConfig().lang_temp_alpha == pytest.approx(0.65)


def test_compute_dynamic_lang_probs() -> None:
    from chotu_tts.v08 import train_v08 as tv08

    langs = ["en", "es", "hi"]
    base = np.array([0.50, 0.30, 0.20], dtype=np.float64)
    dur1 = {"en": 0.48, "es": 0.50, "hi": 0.93}
    probs = tv08.compute_dynamic_lang_probs(langs, base, dur1, en_floor=0.10)

    assert float(probs.sum()) == pytest.approx(1.0, abs=1e-9)
    # hi (dur1=0.93) should be boosted by (1 + 4*(0.93-0.50)) = 2.72x relative to es (1.0x)
    assert (probs[2] / base[2]) / (probs[1] / base[1]) == pytest.approx(2.72, rel=1e-6)
    assert probs[0] >= 0.10

    # Verify en_floor=0.10 holds when en base weight is tiny and other langs have high dur1
    base_low_en = np.array([0.02, 0.49, 0.49], dtype=np.float64)
    dur1_high_other = {"en": 0.20, "es": 0.95, "hi": 0.95}
    probs_floor = tv08.compute_dynamic_lang_probs(langs, base_low_en, dur1_high_other, en_floor=0.10)
    assert probs_floor[0] == pytest.approx(0.10, abs=1e-9)
    assert float(probs_floor.sum()) == pytest.approx(1.0, abs=1e-9)
    assert probs_floor[1] == pytest.approx(0.45, abs=1e-9)
    assert probs_floor[2] == pytest.approx(0.45, abs=1e-9)


def test_mas_stage_eval_and_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    torch = pytest.importorskip("torch")
    from chotu_tts.core.aligner import MASAligner
    from chotu_tts.core.dsp import N_MCEP
    from chotu_tts.models.v08 import ChotuV08Config, ChotuV08Model
    from chotu_tts.v07.cloner import EndToEndReDimCAMClonerV07
    from chotu_tts.v08 import train_v08 as tv08
    from chotu_tts.v08.build_tier2_data import run_dry_run_check

    tier2_dir = tmp_path / "tier2"
    run_dry_run_check(out_dir=tier2_dir)

    v04_dir = tmp_path / "v04"
    v04_dir.mkdir(parents=True, exist_ok=True)
    (v04_dir / "meta.json").write_text(
        json.dumps(
            {
                "global_stats": {
                    "log_f0_mean": 5.0,
                    "log_f0_std": 0.5,
                    "mcep_mean": [0.0] * N_MCEP,
                    "mcep_std": [1.0] * N_MCEP,
                }
            }
        ),
        encoding="utf-8",
    )

    ds_en = tv08.Tier2LangDataset(tier2_dir / "es")
    ds_es = tv08.Tier2LangDataset(tier2_dir / "es")
    shards = {
        "en": tv08.LangShardBundle(
            lang="en",
            lang_id=0,
            ds=ds_en,  # type: ignore[arg-type]
            mcep48_mm=ds_en.mcep48,
            spk_offset=0,
            train_spk_to_clips={0: [0, 1]},
            spk_lf0_means={0: 5.0},
            alkove_embs=None,
            has_wespeaker=False,
        ),
        "es": tv08.LangShardBundle(
            lang="es",
            lang_id=ds_es.lang_id,
            ds=ds_es,  # type: ignore[arg-type]
            mcep48_mm=ds_es.mcep48,
            spk_offset=100_000,
            train_spk_to_clips={0: [0, 1]},
            spk_lf0_means={0: 5.0},
            alkove_embs=None,
            has_wespeaker=False,
        ),
    }

    # 1) evaluate_mas_per_lang restores .train() mode and returns finite metrics
    cloner = EndToEndReDimCAMClonerV07()
    model = ChotuV08Model(ChotuV08Config(use_aligner=False))
    mas = MASAligner(enc_dim=96, feat_dim=N_MCEP + 2, align_dim=64, prior_scaling=1.0)
    model.train()
    mas.train()
    ev_map = tv08.evaluate_mas_per_lang(
        cloner,
        model,
        mas,
        shards,
        ["en", "es"],
        5.0,
        0.5,
        np.zeros((N_MCEP,), dtype=np.float32),
        np.ones((N_MCEP,), dtype=np.float32),
        max_clips=2,
    )
    assert model.training and mas.training
    assert set(ev_map) == {"en", "es"}
    for fsum, dur1 in ev_map.values():
        assert np.isfinite(fsum)
        assert 0.0 <= dur1 <= 1.0

    # 2) 2-step --stage mas smoke run via train_v08
    monkeypatch.setattr(
        tv08,
        "discover_multilingual_shards",
        lambda *_args, **_kwargs: (shards, np.zeros((48,), dtype=np.float32), np.ones((48,), dtype=np.float32)),
    )
    out_dir = tmp_path / "ckpt_mas"
    res = tv08.train_v08(
        tv08.V08TrainConfig(
            stage="mas",
            v04_dir=v04_dir,
            tier2_dir=tier2_dir,
            out_dir=out_dir,
            mas_steps=2,
            mas_prior_weight=2.0,
            mas_init_log_temp=0.5,
            batch_size=2,
            seed=42,
        )
    )
    assert res["mas"]["steps"] == 2
    assert (out_dir / "v08_mas_latest.pt").is_file()
    assert (out_dir / "v08_mas_best.pt").is_file()
    ck = torch.load(out_dir / "v08_mas_latest.pt", map_location="cpu", weights_only=False)
    assert ck["stage"] == "mas"
    assert ck["step"] == 2


def test_mas_duration_spread_loss() -> None:
    import math

    torch = pytest.importorskip("torch")
    from chotu_tts.v08 import train_v08 as tv08

    bsz, n_phon, n_frames = 1, 16, 48
    p_mask = torch.ones((bsz, n_phon), dtype=torch.float32)
    f_mask = torch.ones((bsz, n_frames), dtype=torch.float32)

    # Collapsed: 1 phoneme gets 30.0 frames, 15 phonemes get 0.05 frames each
    collapsed_vals = torch.full((bsz, n_phon, n_frames), math.log(0.05 / n_frames), dtype=torch.float32)
    collapsed_vals[:, 0, :] = math.log(30.0 / n_frames)
    log_p_collapsed = collapsed_vals.clone().detach().requires_grad_(True)
    loss_collapsed = tv08.mas_duration_spread_loss(log_p_collapsed, p_mask, f_mask)
    assert float(loss_collapsed.item()) > 1.0
    loss_collapsed.backward()
    assert log_p_collapsed.grad is not None
    assert float(log_p_collapsed.grad.abs().sum().item()) > 0.0

    # Balanced: every phoneme gets ~3.0 frames
    log_p_balanced = torch.full((bsz, n_phon, n_frames), math.log(3.0 / n_frames), dtype=torch.float32)
    loss_balanced = tv08.mas_duration_spread_loss(log_p_balanced, p_mask, f_mask)
    assert float(loss_balanced.item()) == pytest.approx(0.0, abs=1e-6)


def test_polish_stage_freeze_and_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    torch = pytest.importorskip("torch")
    from chotu_tts.core.dsp import N_MCEP
    from chotu_tts.v08 import train_v08 as tv08
    from chotu_tts.v08.build_tier2_data import run_dry_run_check

    tier2_dir = tmp_path / "tier2"
    run_dry_run_check(out_dir=tier2_dir)

    v04_dir = tmp_path / "v04"
    v04_dir.mkdir(parents=True, exist_ok=True)
    (v04_dir / "meta.json").write_text(
        json.dumps(
            {
                "global_stats": {
                    "log_f0_mean": 5.0,
                    "log_f0_std": 0.5,
                    "mcep_mean": [0.0] * N_MCEP,
                    "mcep_std": [1.0] * N_MCEP,
                }
            }
        ),
        encoding="utf-8",
    )

    ds_en = tv08.Tier2LangDataset(tier2_dir / "es")
    shards = {
        "en": tv08.LangShardBundle(
            lang="en",
            lang_id=0,
            ds=ds_en,  # type: ignore[arg-type]
            mcep48_mm=ds_en.mcep48,
            spk_offset=0,
            train_spk_to_clips={0: [0, 1]},
            spk_lf0_means={0: 5.0},
            alkove_embs=None,
            has_wespeaker=False,
        ),
    }

    monkeypatch.setattr(
        tv08,
        "discover_multilingual_shards",
        lambda *_args, **_kwargs: (shards, np.zeros((48,), dtype=np.float32), np.ones((48,), dtype=np.float32)),
    )
    monkeypatch.setattr(tv08, "load_utmos_bf16", lambda: None)
    monkeypatch.setattr(
        tv08,
        "evaluate_v08_v04_unseen",
        lambda *_args, **_kwargs: {
            "utmos": 4.1,
            "ws_cos": 0.85,
            "alk_cos": 0.80,
            "mcd": 5.5,
            "mas_fsum": 0.5,
            "pct_dur1": 10.0,
        },
    )

    captured: dict[str, object] = {}
    orig_build_pg = tv08.build_v08_param_groups

    def _spy_build_pg(cloner, model, *args, **kwargs):
        captured["cloner"] = cloner
        captured["model"] = model
        captured["mas"] = kwargs.get("mas")
        groups = orig_build_pg(cloner, model, *args, **kwargs)
        captured["groups"] = groups
        return groups

    monkeypatch.setattr(tv08, "build_v08_param_groups", _spy_build_pg)

    out_dir = tmp_path / "ckpt_polish"
    res = tv08.train_v08(
        tv08.V08TrainConfig(
            stage="polish",
            v04_dir=v04_dir,
            tier2_dir=tier2_dir,
            globe_dir=tmp_path / "no_globe",
            out_dir=out_dir,
            polish_steps=2,
            stage3_peak_lr=1e-3,
            min_lr=1e-6,
            full_decay=True,
            batch_size=2,
            crop_frames=32,
            seed=42,
        )
    )

    cloner = captured["cloner"]
    model = captured["model"]
    mas = captured["mas"]
    assert cloner is not None and model is not None and mas is not None

    # Strictly frozen modules
    assert all(not p.requires_grad for p in cloner.parameters())
    assert all(not p.requires_grad for p in mas.parameters())
    for mod in (
        model.predictor.emb,
        model.predictor.lang_emb,
        model.predictor.encoder,
        model.predictor.dur_head,
    ):
        assert all(not p.requires_grad for p in mod.parameters())

    # Trainable modules
    for mod in (
        model.predictor.dec_in,
        model.predictor.decoder,
        model.predictor.style_norm,
        model.predictor.style_xattn,
        model.predictor.out_head,
        model.predictor.direct_pitch_head,
        model.vocoder,
    ):
        assert any(p.requires_grad for p in mod.parameters())
        assert all(p.requires_grad for p in mod.parameters())

    assert res["polish"]["steps"] == 2
    assert (out_dir / "v08_polish_latest.pt").is_file()
    assert (out_dir / "v08_polish_best.pt").is_file()
    assert (out_dir / "v08_joint_latest.pt").is_file()
    assert (out_dir / "v08_joint_best.pt").is_file()
    ck = torch.load(out_dir / "v08_polish_latest.pt", map_location="cpu", weights_only=False)
    assert ck["stage"] == "polish"
    assert ck["step"] == 2


def test_v081_delta_f0_std_loss_and_lang_dropout_default() -> None:
    torch = pytest.importorskip("torch")
    from chotu_tts.v08 import train_v08 as tv08

    assert tv08.V08TrainConfig().lang_dropout_p == pytest.approx(0.35)

    # Identical voiced contours -> 0.0 loss (even when unvoiced frames differ wildly)
    lf0_gt = torch.tensor([[4.8, 4.9, 5.1, 5.0, 4.85, 0.0, 0.0]], dtype=torch.float32)
    lf0_same = torch.tensor([[4.8, 4.9, 5.1, 5.0, 4.85, 9.9, -9.9]], dtype=torch.float32)
    vm = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    assert float(tv08.delta_f0_and_std_loss(lf0_same, lf0_gt, vm).item()) == pytest.approx(0.0, abs=1e-6)

    # Flat prediction matching only the mean must incur substantial slope + std penalty
    mean_v = lf0_gt[0, :5].mean()
    lf0_flat = torch.full_like(lf0_gt, float(mean_v), requires_grad=True)
    loss_flat = tv08.delta_f0_and_std_loss(lf0_flat, lf0_gt, vm)
    assert float(loss_flat.item()) > 0.10
    loss_flat.backward()
    assert lf0_flat.grad is not None and torch.isfinite(lf0_flat.grad).all()
    assert float(lf0_flat.grad[0, 5:].abs().sum().item()) == 0.0


def test_v081_octave_safe_wk_f0_and_strict_ckpt_compat() -> None:
    torch = pytest.importorskip("torch")
    from chotu_tts.v07.cloner import EndToEndReDimCAMClonerV07, PhysicsFrontEnd86CMVNv07

    # 1) persistent=False win_ac must NOT appear in state_dict, so old checkpoints load with strict=True
    cloner = EndToEndReDimCAMClonerV07().eval()
    sd = cloner.state_dict()
    assert "frontend.win_ac" not in sd
    assert hasattr(cloner.frontend, "win_ac")
    cloner_reloaded = EndToEndReDimCAMClonerV07().eval()
    cloner_reloaded.load_state_dict(sd, strict=True)

    # 2) Octave-safe F0 accuracy on synthetic 110 Hz male (strong 2nd harmonic) & 220 Hz female
    fe = PhysicsFrontEnd86CMVNv07().eval()
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    male_110 = (
        0.25 * np.sin(2.0 * np.pi * 110.0 * t)
        + 1.00 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.60 * np.sin(2.0 * np.pi * 330.0 * t)
        + 0.40 * np.sin(2.0 * np.pi * 440.0 * t)
    ).astype(np.float32)
    female_220 = (
        0.80 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.70 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.40 * np.sin(2.0 * np.pi * 660.0 * t)
    ).astype(np.float32)

    with torch.no_grad():
        _, rp_m = fe(torch.from_numpy(male_110)[None, :])
        _, rp_f = fe(torch.from_numpy(female_220)[None, :])

    f0_m_hz = float(torch.exp(rp_m[0, 0] * 0.32925 + 4.95303).item())
    f0_f_hz = float(torch.exp(rp_f[0, 0] * 0.32925 + 4.95303).item())
    assert abs(f0_m_hz - 110.0) <= 5.0, f"110 Hz baritone F0 off: {f0_m_hz:.2f} Hz"
    assert abs(f0_f_hz - 220.0) <= 5.0, f"220 Hz female F0 off: {f0_f_hz:.2f} Hz"

