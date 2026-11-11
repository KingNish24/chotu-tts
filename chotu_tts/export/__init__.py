"""Streaming ONNX exporters for Chotu TTS v0.1–v0.5."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from chotu_tts.export.common import (
    INPUT_NAMES,
    OUTPUT_NAMES,
    STATE_NAMES,
    benchmark_onnx_cpu,
    export_and_optimize,
    inspect_io_schema,
    save_wav_i16,
    select_diverse_voices,
    stream_run_ort,
    upload_to_hf,
)
from chotu_tts.export.v01 import export_v01
from chotu_tts.export.v02 import export_v02
from chotu_tts.export.v03 import export_v03
from chotu_tts.export.v04 import export_v04
from chotu_tts.export.v05 import export_v05

_EXPORTERS = {
    "v0.1": export_v01,
    "v0.2": export_v02,
    "v0.3": export_v03,
    "v0.4": export_v04,
    "v0.5": export_v05,
}


def export_version(version: str, ckpt_path: str | Path, out_dir: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Dispatch ONNX export to the requested Chotu TTS version (`v0.1`..`v0.5`)."""
    key = version.strip().lower()
    if not key.startswith("v"):
        key = f"v{key}"
    if key not in _EXPORTERS:
        raise ValueError(f"Unsupported Chotu TTS version {version!r}. Expected one of {sorted(_EXPORTERS)}.")
    return _EXPORTERS[key](ckpt_path=ckpt_path, out_dir=out_dir, **kwargs)


__all__ = [
    "INPUT_NAMES",
    "OUTPUT_NAMES",
    "STATE_NAMES",
    "benchmark_onnx_cpu",
    "export_and_optimize",
    "export_v01",
    "export_v02",
    "export_v03",
    "export_v04",
    "export_v05",
    "export_version",
    "inspect_io_schema",
    "save_wav_i16",
    "select_diverse_voices",
    "stream_run_ort",
    "upload_to_hf",
]
