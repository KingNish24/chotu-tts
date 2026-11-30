"""Chotu TTS v0.6 Custom Voice Cloner & VoicePack (.chvp) package."""

from __future__ import annotations

from chotu_tts.v06.cloner import (
    AlkoveHybridCloner,
    ClonerOutput,
    CustomConvNeXtCloner,
    EndToEndVoiceCloner,
    FrozenV05FiLMBridge,
    FullVoiceCloner,
    MelF0FeatureExtractor,
    PhysicsFrontEnd86,
)
from chotu_tts.v06.export_cloner import export_cloner_onnx
from chotu_tts.v06.redim_cloner import (
    EndToEndReDimCAMCloner,
    PhysicsFrontEnd86CMVN,
    ReDimCAMCloner,
)
from chotu_tts.v06.voicepack import (
    FILM_PACK_DIM,
    PROSODY_DIM,
    SPK_ID_DIM,
    STYLE_TOKENS_SHAPE,
    VOICEPACK_MAGIC,
    VoicePack,
)

__all__ = [
    "VoicePack",
    "VOICEPACK_MAGIC",
    "FILM_PACK_DIM",
    "STYLE_TOKENS_SHAPE",
    "PROSODY_DIM",
    "SPK_ID_DIM",
    "MelF0FeatureExtractor",
    "PhysicsFrontEnd86",
    "ClonerOutput",
    "AlkoveHybridCloner",
    "CustomConvNeXtCloner",
    "FullVoiceCloner",
    "EndToEndVoiceCloner",
    "PhysicsFrontEnd86CMVN",
    "ReDimCAMCloner",
    "EndToEndReDimCAMCloner",
    "FrozenV05FiLMBridge",
    "export_cloner_onnx",
]
