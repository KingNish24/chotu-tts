"""Model registry and builder for Chotu TTS v0.1 through v0.8.

Zero heavy dependencies at import time (`torch` is imported lazily inside `build_model`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    """Metadata specification for a Chotu TTS model release."""

    version: str
    hf_repo: str
    sample_rate: int
    voice_dim: int
    dec_kv_shape: tuple[int, ...]
    ola_tail: int
    onnx_files: dict[str, str]
    params: int
    size_mb_int8: float = 0.0
    zero_shot: bool = False
    description: str = ""
    default_voices: tuple[str, ...] = field(default_factory=tuple)

    @property
    def voice_bytes(self) -> int:
        return self.voice_dim * 4


_EIGHT_VOICES: tuple[str, ...] = (
    "af_heart",
    "af_bella",
    "af_nicole",
    "am_adam",
    "am_fenrir",
    "am_michael",
    "bf_emma",
    "bm_lewis",
)

MODEL_SPECS: dict[str, ModelSpec] = {
    "v0.1": ModelSpec(
        version="v0.1",
        hf_repo="KingNish/Chotu-TTS-v0.1",
        sample_rate=24000,
        voice_dim=0,
        dec_kv_shape=(4, 2, 1, 2, 64, 32),
        ola_tail=300,
        onnx_files={
            "int8": "chotu_tts_v0_1_int8.onnx",
            "int8_zip": "chotu_tts_v0_1_int8.zip",
        },
        params=1_850_000,
        size_mb_int8=1.95,
        zero_shot=False,
        description="Paradee-derived single-voice looped XSA-GQA streaming TTS",
        default_voices=(),
    ),
    "v0.2": ModelSpec(
        version="v0.2",
        hf_repo="KingNish/Chotu-TTS-v0.2",
        sample_rate=24000,
        voice_dim=224,
        dec_kv_shape=(4, 2, 1, 4, 32, 32),
        ola_tail=300,
        onnx_files={
            "fp32": "chotu_tts_v0_2_fp32.onnx",
            "int8_mm": "chotu_tts_v0_2_int8_mm.onnx",
            "int8_all": "chotu_tts_v0_2_int8_all.onnx",
        },
        params=768_000,
        size_mb_int8=0.91,
        zero_shot=False,
        description="Hybrid DSP v2.5-fast (n_fft=1024, O(1) BLIT, 8 voices, 896 B .bin)",
        default_voices=_EIGHT_VOICES,
    ),
    "v0.3": ModelSpec(
        version="v0.3",
        hf_repo="KingNish/Chotu-TTS-v0.3",
        sample_rate=24000,
        voice_dim=224,
        dec_kv_shape=(4, 2, 1, 4, 40, 40),
        ola_tail=212,
        onnx_files={
            "fp32": "chotu_tts_v0_3_fp32.onnx",
            "int8_mm": "chotu_tts_v0_3_int8_mm.onnx",
            "int8_all": "chotu_tts_v0_3_int8_all.onnx",
        },
        params=792_000,
        size_mb_int8=0.98,
        zero_shot=False,
        description="Per-block FiLM, d_dec=160, 80 Hz n_fft=512 radix-16x32, 0 ConvInteger, 8 voices",
        default_voices=_EIGHT_VOICES,
    ),
    "v0.4": ModelSpec(
        version="v0.4",
        hf_repo="KingNish/Chotu-TTS-v0.4",
        sample_rate=24000,
        voice_dim=256,
        dec_kv_shape=(4, 2, 1, 4, 40, 40),
        ola_tail=212,
        onnx_files={
            "fp32": "chotu_tts_v0_4_fp32.onnx",
            "int8_mm": "chotu_tts_v0_4_int8_mm.onnx",
            "int8_all": "chotu_tts_v0_4_int8_all.onnx",
        },
        params=806_000,
        size_mb_int8=0.98,
        zero_shot=True,
        description="520-speaker WeSpeaker 256d zero-shot cloning, Shared FiLM, LoRA r=16, MASAligner",
        default_voices=(),
    ),
    "v0.5": ModelSpec(
        version="v0.5",
        hf_repo="KingNish/Chotu-TTS-v0.5",
        sample_rate=24000,
        voice_dim=256,
        dec_kv_shape=(4, 2, 1, 4, 40, 48),
        ola_tail=212,
        onnx_files={
            "fp32": "chotu_tts_v0_5_fp32.onnx",
            "int8_mm": "chotu_tts_v0_5_int8_mm.onnx",
            "int8_all": "chotu_tts_v0_5_int8_all.onnx",
        },
        params=1_120_043,
        size_mb_int8=1.30,
        zero_shot=True,
        description="1.12M d_dec=192, film_hidden=64, voc_mid_dim=240, 3-stage replan zero-shot cloning",
        default_voices=(),
    ),
    "v0.6": ModelSpec(
        version="v0.6",
        hf_repo="KingNish/Chotu-TTS-v0.6",
        sample_rate=24000,
        voice_dim=2786,
        dec_kv_shape=(4, 2, 1, 4, 40, 48),
        ola_tail=212,
        onnx_files={
            "fp32": "chotu_tts_v0_6_fp32.onnx",
            "int8": "chotu_tts_v0_6_int8.onnx",
        },
        params=1_071_147,
        size_mb_int8=1.19,
        zero_shot=True,
        description="VoicePack-conditioned streaming TTS (1.07M, 36-MCEP, StyleCrossAttention)",
        default_voices=(),
    ),
    "v0.7": ModelSpec(
        version="v0.7",
        hf_repo="KingNish/Chotu-TTS-v0.7",
        sample_rate=24000,
        voice_dim=2786,
        dec_kv_shape=(4, 2, 1, 4, 40, 48),
        ola_tail=212,
        onnx_files={
            "fp32": "chotu_tts_v0_7_fp32.onnx",
            "int8": "chotu_tts_v0_7_int8.onnx",
        },
        params=1_085_111,
        size_mb_int8=1.22,
        zero_shot=True,
        description="1.09M True AdaLN, DirectPitchHead, active StyleCrossAttention, 48-MCEP + AdaIN Vocoder",
        default_voices=(),
    ),
    "v0.8": ModelSpec(
        version="v0.8",
        hf_repo="KingNish/Chotu-TTS-v0.8",
        sample_rate=24000,
        voice_dim=2786,
        dec_kv_shape=(4, 2, 1, 4, 40, 48),
        ola_tail=212,
        onnx_files={
            "fp32": "chotu_tts_v0_8_fp32.onnx",
            "int8": "chotu_tts_v0_8_int8.onnx",
        },
        params=1_095_415,
        size_mb_int8=1.25,
        zero_shot=True,
        description="1.10M Multilingual Universal IPA (vocab=256, 32 langs), fixed DirectPitchHeadV08, True AdaLN, 48-MCEP + AdaIN Vocoder",
        default_voices=(),
    ),
}


def _normalize_version(version: str) -> str:
    v = version.strip().lower()
    if not v.startswith("v"):
        v = "v" + v
    return v


def get_model_spec(version: str) -> ModelSpec:
    """Return the `ModelSpec` for a Chotu TTS version (`v0.1`..`v0.8`)."""
    key = _normalize_version(version)
    if key not in MODEL_SPECS:
        valid = ", ".join(sorted(MODEL_SPECS))
        raise ValueError(f"Unknown Chotu TTS version {version!r}. Expected one of: {valid}")
    return MODEL_SPECS[key]


def build_model(version: str, **kwargs: Any):
    """Instantiate the PyTorch model class for a given Chotu TTS version (`v0.1`..`v0.8`)."""
    key = _normalize_version(version)
    if key == "v0.1":
        from chotu_tts.models.v01 import ChotuV01Config, ChotuV01Model

        return ChotuV01Model(ChotuV01Config(**kwargs))
    if key == "v0.2":
        from chotu_tts.models.v02 import ChotuV02Config, ChotuV02Model

        return ChotuV02Model(ChotuV02Config(**kwargs))
    if key == "v0.3":
        from chotu_tts.models.v03 import ChotuV03Config, ChotuV03Model

        return ChotuV03Model(ChotuV03Config(**kwargs))
    if key == "v0.4":
        from chotu_tts.models.v04 import ChotuV04Config, ChotuV04Model

        return ChotuV04Model(ChotuV04Config(**kwargs))
    if key == "v0.5":
        from chotu_tts.models.v05 import ChotuV05Config, ChotuV05Model

        return ChotuV05Model(ChotuV05Config(**kwargs))
    if key == "v0.6":
        from chotu_tts.models.v06 import ChotuV06Config, ChotuV06Model

        return ChotuV06Model(ChotuV06Config(**kwargs))
    if key == "v0.7":
        from chotu_tts.models.v07 import ChotuV07Config, ChotuV07Model

        return ChotuV07Model(ChotuV07Config(**kwargs))
    if key == "v0.8":
        from chotu_tts.models.v08 import ChotuV08Config, ChotuV08Model

        return ChotuV08Model(ChotuV08Config(**kwargs))

    valid = ", ".join(sorted(MODEL_SPECS))
    raise ValueError(f"Unknown Chotu TTS version {version!r}. Expected one of: {valid}")


__all__ = [
    "ModelSpec",
    "MODEL_SPECS",
    "get_model_spec",
    "build_model",
]
