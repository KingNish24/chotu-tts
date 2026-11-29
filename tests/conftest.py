"""Pytest configuration and shared helpers for Chotu-TTS tests."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass
class FakeORTNodeArg:
    """Minimal stand-in for onnxruntime.NodeArg in unit tests."""

    name: str
    shape: list[int | str]
    type: str = "tensor(float)"


class FakeStreamingSession:
    """Mock ONNX Runtime session matching the Chotu v0.2–v0.5 folded streaming schema."""

    def __init__(self, voice_dim: int = 256) -> None:
        self._inputs = [
            FakeORTNodeArg("phoneme_chunk", [1, "L"], "tensor(int64)"),
            FakeORTNodeArg("voice_vec", [1, voice_dim], "tensor(float)"),
            FakeORTNodeArg("speed", [1], "tensor(float)"),
            FakeORTNodeArg("phase", [1], "tensor(float)"),
            FakeORTNodeArg("noise_ptr", [1], "tensor(int64)"),
            FakeORTNodeArg("ola_tail", [1, 212], "tensor(float)"),
            FakeORTNodeArg("voc_conv_buf", [1, 120, 4], "tensor(float)"),
        ]
        self._outputs = [
            FakeORTNodeArg("audio", [1, "N"], "tensor(float)"),
            FakeORTNodeArg("new_phase", [1], "tensor(float)"),
            FakeORTNodeArg("new_noise_ptr", [1], "tensor(int64)"),
            FakeORTNodeArg("new_ola_tail", [1, 212], "tensor(float)"),
            FakeORTNodeArg("new_voc_conv_buf", [1, 120, 4], "tensor(float)"),
        ]

    def get_inputs(self) -> list[FakeORTNodeArg]:
        return list(self._inputs)

    def get_outputs(self) -> list[FakeORTNodeArg]:
        return list(self._outputs)

    def run(self, output_names: list[str] | None, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        n_samples = 600
        out_map = {
            "audio": np.zeros((1, n_samples), dtype=np.float32),
            "new_phase": feed["phase"].astype(np.float32),
            "new_noise_ptr": (feed["noise_ptr"] + 2).astype(np.int64),
            "new_ola_tail": feed["ola_tail"].astype(np.float32),
            "new_voc_conv_buf": feed["voc_conv_buf"].astype(np.float32),
        }
        names = output_names or [o.name for o in self._outputs]
        return [out_map[n] for n in names]


@pytest.fixture
def fake_streaming_session() -> FakeStreamingSession:
    return FakeStreamingSession(voice_dim=256)
