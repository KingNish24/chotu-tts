import numpy as np
import pytest
import torch

from chotu_tts.models.v04.predictor import (
    ChotuV04Predictor,
    WaveformHead,
    chunk_interp_to_waveform,
    seam_click_energy,
)
from training.v04.resample12k import resample_polyphase, scaled_durations


def test_interp_head_shapes_and_no_params():
    head = WaveformHead(160, 150, mode="interp")
    assert sum(p.numel() for p in head.parameters()) == 0
    out = head(torch.randn(2, 7, 160))
    assert out.shape == (2, 7, 150)


def test_linear_head_has_params():
    head = WaveformHead(160, 150, mode="linear")
    assert head(torch.randn(1, 3, 160)).shape == (1, 3, 150)
    assert sum(p.numel() for p in head.parameters()) == 160 * 150 + 150


def test_predictor_forward_12k():
    torch.manual_seed(0)
    m = ChotuV04Predictor({"num_speakers": 1})
    ids = torch.randint(3, 192, (1, 10))
    spk = torch.tensor([0])
    durs, wav, frames = m.infer_single(ids, spk)
    assert m.sample_rate == 12000 and m.hop == 150
    assert frames.shape[2] == 150
    assert wav.shape[1] == frames.shape[1] * 150


def test_predictor_rejects_bad_sr():
    with pytest.raises(ValueError):
        ChotuV04Predictor({"sample_rate": 24000})


def test_ola_path():
    m = ChotuV04Predictor({"num_speakers": 1, "wave_head": "linear", "ola_factor": 2})
    frames = torch.randn(1, 5, 300)
    wav = m.synthesize_waveform(frames)
    assert wav.shape == (1, 4 * 150 + 300)


def test_resample_polyphase_lengths():
    x = np.zeros(24000, dtype=np.float32)
    assert resample_polyphase(x, 24000, 12000).size == 12000
    assert resample_polyphase(x, 16000, 12000).size == 18000


def test_scaled_durations_sum():
    d = scaled_durations(np.ones(10), 37)
    assert int(d.sum()) == 37
    assert int(d.min()) >= 1


def test_seam_metric_smoke():
    wav = torch.randn(1, 1500)
    m = seam_click_energy(wav)
    assert set(m) == {
        "overall_mean_abs_diff", "frame_seam_mean_abs_diff",
        "chunk_seam_mean_abs_diff", "frame_seam_ratio", "chunk_seam_ratio",
    }
