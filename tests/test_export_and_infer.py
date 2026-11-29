"""Tests for StreamingSynthesizer, ChotuTTS.save_wav, CLI, and train/export imports."""

from __future__ import annotations

import importlib
import wave
from pathlib import Path

import numpy as np
import pytest

from chotu_tts import cli
from chotu_tts.infer.engine import ChotuTTS
from chotu_tts.infer.streaming import StreamingSynthesizer


def test_streaming_synthesizer_state_init(fake_streaming_session) -> None:
    synth = StreamingSynthesizer(session=fake_streaming_session, version="v0.5")
    assert synth.voice_dim == 256
    assert not synth.is_v1_protocol
    assert synth.has_speed_input

    states = synth.init_states()
    assert set(states.keys()) == {"phase", "noise_ptr", "ola_tail", "voc_conv_buf"}
    assert states["phase"].shape == (1,) and states["phase"].dtype == np.float32
    assert states["noise_ptr"].shape == (1,) and states["noise_ptr"].dtype == np.int64
    assert states["ola_tail"].shape == (1, 212) and states["ola_tail"].dtype == np.float32
    assert states["voc_conv_buf"].shape == (1, 120, 4) and states["voc_conv_buf"].dtype == np.float32

    voice = np.zeros((256,), dtype=np.float32)
    chunks = list(synth.stream_ids([5, 6, 7, 8], voice_vec=voice, chunk_size=4))
    assert len(chunks) >= 1
    assert all(c.dtype == np.float32 for c in chunks)


def test_save_wav_roundtrip(tmp_path: Path) -> None:
    sr = 24000
    t = np.linspace(0.0, 0.1, int(sr * 0.1), endpoint=False, dtype=np.float32)
    audio = 0.5 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)

    out_path = tmp_path / "test_tone.wav"
    saved = ChotuTTS.save_wav(out_path, audio, sr=sr)
    assert saved.exists()

    with wave.open(str(saved), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == sr
        assert wf.getnframes() == len(audio)


def test_cli_models_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["models"])
    assert rc == 0
    captured = capsys.readouterr()
    for ver in ("v0.1", "v0.2", "v0.3", "v0.4", "v0.5"):
        assert ver in captured.out

    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    help_out = capsys.readouterr().out
    for subcmd in ("models", "speak", "clone", "export", "bench"):
        assert subcmd in help_out


def test_train_and_export_modules_import_cleanly() -> None:
    for mod_name in (
        "chotu_tts.train",
        "chotu_tts.train.data",
        "chotu_tts.train.losses",
        "chotu_tts.train.v01",
        "chotu_tts.train.v02",
        "chotu_tts.train.v03",
        "chotu_tts.train.v04",
        "chotu_tts.train.v05",
        "chotu_tts.export",
        "chotu_tts.export.common",
        "chotu_tts.export.v01",
        "chotu_tts.export.v02",
        "chotu_tts.export.v03",
        "chotu_tts.export.v04",
        "chotu_tts.export.v05",
    ):
        mod = importlib.import_module(mod_name)
        assert mod is not None
