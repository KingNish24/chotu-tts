"""Chotu TTS v0.6 compact binary VoicePack (.chvp) format and FiLM pack helpers.

Binary layout (little-endian):
  - Header (16 bytes): struct `<4sBBHII`
      * magic:         b"CHVP" (4 bytes)
      * version:       uint8   (1)
      * dtype_code:    uint8   (0 = float16, 1 = float32)
      * flags:         uint16  (reserved, 0)
      * payload_bytes: uint32  (exact byte length of payload)
      * crc32:         uint32  (unsigned CRC-32 of payload)
  - Payload (4,530 floats total):
      * film_pack:     (2786,)
      * style_tokens:  (8, 192) -> 1536
      * prosody_stats: (16,)
      * spk_id:        (192,)
    Total size: 9,076 B in FP16 (~9.1 KB), 18,136 B in FP32 (~18.1 KB).
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

VOICEPACK_MAGIC: bytes = b"CHVP"
VOICEPACK_VERSION: int = 1

# v0.5 SharedSpeakerFiLM exact dimensions:
# enc_spk (96) + dec_spk (192) + dec_film (4*2*192=1536) + voc_film (4*2*120=960) + f0_bias (1) + dur_bias (1)
ENC_SPK_DIM: int = 96
DEC_SPK_DIM: int = 192
DEC_LOOPS: int = 4
VOC_BLOCKS: int = 4
VOC_DIM: int = 120
DEC_FILM_FLAT: int = DEC_LOOPS * 2 * DEC_SPK_DIM  # 1536
VOC_FILM_FLAT: int = VOC_BLOCKS * 2 * VOC_DIM  # 960

FILM_PACK_DIM: int = ENC_SPK_DIM + DEC_SPK_DIM + DEC_FILM_FLAT + VOC_FILM_FLAT + 2  # 2786
STYLE_TOKENS_SHAPE: tuple[int, int] = (8, 192)
PROSODY_DIM: int = 16
SPK_ID_DIM: int = 192

_STYLE_TOKENS_FLAT: int = STYLE_TOKENS_SHAPE[0] * STYLE_TOKENS_SHAPE[1]  # 1536
_TOTAL_FLOATS: int = FILM_PACK_DIM + _STYLE_TOKENS_FLAT + PROSODY_DIM + SPK_ID_DIM  # 4530

_HEADER_STRUCT = struct.Struct("<4sBBHII")
_HEADER_SIZE: int = _HEADER_STRUCT.size  # 16 bytes
_DTYPE_FP16: int = 0
_DTYPE_FP32: int = 1


@dataclass
class VoicePack:
    """Compact speaker identity + FiLM conditioning pack for Chotu TTS v0.6."""

    film_pack: np.ndarray
    style_tokens: np.ndarray
    prosody_stats: np.ndarray
    spk_id: np.ndarray

    def __post_init__(self) -> None:
        self.film_pack = np.ascontiguousarray(self.film_pack, dtype=np.float32)
        self.style_tokens = np.ascontiguousarray(self.style_tokens, dtype=np.float32)
        self.prosody_stats = np.ascontiguousarray(self.prosody_stats, dtype=np.float32)
        self.spk_id = np.ascontiguousarray(self.spk_id, dtype=np.float32)

        if self.film_pack.shape != (FILM_PACK_DIM,):
            raise ValueError(f"film_pack must have shape ({FILM_PACK_DIM},), got {self.film_pack.shape}")
        if self.style_tokens.shape != STYLE_TOKENS_SHAPE:
            raise ValueError(f"style_tokens must have shape {STYLE_TOKENS_SHAPE}, got {self.style_tokens.shape}")
        if self.prosody_stats.shape != (PROSODY_DIM,):
            raise ValueError(f"prosody_stats must have shape ({PROSODY_DIM},), got {self.prosody_stats.shape}")
        if self.spk_id.shape != (SPK_ID_DIM,):
            raise ValueError(f"spk_id must have shape ({SPK_ID_DIM},), got {self.spk_id.shape}")

    def to_bytes(self, dtype: str = "float16", flags: int = 0) -> bytes:
        """Serialize VoicePack to a CRC32-verified binary blob (~9.1 KB FP16, ~18.1 KB FP32)."""
        if dtype == "float16":
            dtype_code = _DTYPE_FP16
            np_dtype = np.dtype("<f2")
        elif dtype == "float32":
            dtype_code = _DTYPE_FP32
            np_dtype = np.dtype("<f4")
        else:
            raise ValueError(f"Unsupported dtype {dtype!r}; expected 'float16' or 'float32'")

        flat = np.concatenate(
            [
                self.film_pack.reshape(-1),
                self.style_tokens.reshape(-1),
                self.prosody_stats.reshape(-1),
                self.spk_id.reshape(-1),
            ],
            axis=0,
        )
        payload = flat.astype(np_dtype, copy=False).tobytes()
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        header = _HEADER_STRUCT.pack(
            VOICEPACK_MAGIC,
            VOICEPACK_VERSION,
            dtype_code,
            int(flags) & 0xFFFF,
            len(payload),
            crc,
        )
        return header + payload

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview) -> VoicePack:
        """Deserialize and validate a VoicePack binary blob."""
        buf = memoryview(data)
        if len(buf) < _HEADER_SIZE:
            raise ValueError(f"VoicePack buffer too short: {len(buf)} bytes (min {_HEADER_SIZE})")

        magic, version, dtype_code, _flags, payload_bytes, expected_crc = _HEADER_STRUCT.unpack_from(buf, 0)
        if magic != VOICEPACK_MAGIC:
            raise ValueError(f"Invalid VoicePack magic: {magic!r} (expected {VOICEPACK_MAGIC!r})")
        if version != VOICEPACK_VERSION:
            raise ValueError(f"Unsupported VoicePack version: {version} (expected {VOICEPACK_VERSION})")

        if dtype_code == _DTYPE_FP16:
            np_dtype = np.dtype("<f2")
        elif dtype_code == _DTYPE_FP32:
            np_dtype = np.dtype("<f4")
        else:
            raise ValueError(f"Unknown VoicePack dtype_code: {dtype_code}")

        expected_payload_bytes = _TOTAL_FLOATS * np_dtype.itemsize
        if payload_bytes != expected_payload_bytes:
            raise ValueError(
                f"VoicePack payload_bytes mismatch: header={payload_bytes}, expected={expected_payload_bytes}"
            )

        payload = buf[_HEADER_SIZE:]
        if len(payload) != payload_bytes:
            raise ValueError(f"VoicePack truncated: got {len(payload)} payload bytes, expected {payload_bytes}")

        actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(f"VoicePack CRC32 mismatch: got 0x{actual_crc:08x}, expected 0x{expected_crc:08x}")

        flat = np.frombuffer(payload, dtype=np_dtype).astype(np.float32, copy=True)
        o0 = FILM_PACK_DIM
        o1 = o0 + _STYLE_TOKENS_FLAT
        o2 = o1 + PROSODY_DIM
        return cls(
            film_pack=flat[:o0],
            style_tokens=flat[o0:o1].reshape(STYLE_TOKENS_SHAPE),
            prosody_stats=flat[o1:o2],
            spk_id=flat[o2:],
        )

    def save(self, path: str | Path, dtype: str = "float16") -> Path:
        """Write VoicePack binary file to disk."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(self.to_bytes(dtype=dtype))
        return dst

    @classmethod
    def load(cls, path: str | Path) -> VoicePack:
        """Load and validate a VoicePack binary file from disk."""
        return cls.from_bytes(Path(path).read_bytes())


def split_film_pack(
    film_pack: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split `[B, 2786]` (or `[2786]`) film_pack into exact `SharedSpeakerFiLM` output tensors.

    Returns:
        enc_spk:  `[B, 96]`
        dec_spk:  `[B, 192]`
        dec_film: `[B, 4, 2, 192]`
        voc_film: `[B, 4, 2, 120]`
        f0_bias:  `[B, 1]`
        dur_bias: `[B, 1]`
    """
    if film_pack.ndim == 1:
        film_pack = film_pack.unsqueeze(0)
    if film_pack.ndim != 2 or film_pack.shape[-1] != FILM_PACK_DIM:
        raise ValueError(f"film_pack must have shape [B, {FILM_PACK_DIM}], got {tuple(film_pack.shape)}")

    bsz = film_pack.shape[0]
    i0 = ENC_SPK_DIM
    i1 = i0 + DEC_SPK_DIM
    i2 = i1 + DEC_FILM_FLAT
    i3 = i2 + VOC_FILM_FLAT

    enc_spk = film_pack[:, :i0]
    dec_spk = film_pack[:, i0:i1]
    dec_film = film_pack[:, i1:i2].reshape(bsz, DEC_LOOPS, 2, DEC_SPK_DIM)
    voc_film = film_pack[:, i2:i3].reshape(bsz, VOC_BLOCKS, 2, VOC_DIM)
    f0_bias = film_pack[:, i3 : i3 + 1]
    dur_bias = film_pack[:, i3 + 1 : i3 + 2]
    return enc_spk, dec_spk, dec_film, voc_film, f0_bias, dur_bias


def concat_film_pack(
    enc_spk: torch.Tensor,
    dec_spk: torch.Tensor,
    dec_film: torch.Tensor,
    voc_film: torch.Tensor,
    f0_bias: torch.Tensor,
    dur_bias: torch.Tensor,
) -> torch.Tensor:
    """Concatenate `SharedSpeakerFiLM` outputs into a single `[B, 2786]` tensor."""
    bsz = enc_spk.shape[0]
    return torch.cat(
        [
            enc_spk.reshape(bsz, ENC_SPK_DIM),
            dec_spk.reshape(bsz, DEC_SPK_DIM),
            dec_film.reshape(bsz, DEC_FILM_FLAT),
            voc_film.reshape(bsz, VOC_FILM_FLAT),
            f0_bias.reshape(bsz, 1),
            dur_bias.reshape(bsz, 1),
        ],
        dim=-1,
    )


__all__ = [
    "VOICEPACK_MAGIC",
    "VOICEPACK_VERSION",
    "FILM_PACK_DIM",
    "STYLE_TOKENS_SHAPE",
    "PROSODY_DIM",
    "SPK_ID_DIM",
    "VoicePack",
    "split_film_pack",
    "concat_film_pack",
]
