"""Flat per-voice parameter layout for Chotu-TTS v0.4.

A v0.4 voice file is a single fp32 vector. Every value the model needs to
condition on a voice is stored directly (no FiLM MLPs, no speaker projection):
the encoder speaker bias, the encoder FiLM scales/shifts, the decoder input
projection, the decoder FiLM scales/shifts, the vocoder FiLM scales/shifts and
the per-loop attention sink keys/values.

With the default dimensions the layout is::

    enc_spk    96
    enc_film  768   (enc_loops * 2 * enc_dim)
    dec_proj  160
    dec_film 1280   (dec_loops * 2 * dec_dim)
    voc_film  960   (vocoder_blocks * 2 * voc_dim)
    sink_k   1024   (enc_loops * enc_dim + dec_loops * dec_dim)
    sink_v   1024
    -------------
    total    5312 floats = 21,248 bytes = 20.75 KiB in fp32

Compression: ``to_fp16`` / ``from_fp16`` halve the file, and
``quantize_int8`` / ``dequantize_int8`` use a symmetric int8 code with one
scale per layout slice (~4x smaller).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

ORDER = ("enc_spk", "enc_film", "dec_proj", "dec_film", "voc_film", "sink_k", "sink_v")


@dataclass(frozen=True)
class VoiceLayout:
    enc_spk: int
    enc_film: int
    dec_proj: int
    dec_film: int
    voc_film: int
    sink_k: int
    sink_v: int

    @classmethod
    def from_config(cls, predictor_cfg: dict | None = None, vocoder_cfg: dict | None = None) -> "VoiceLayout":
        p = predictor_cfg or {}
        v = vocoder_cfg or {}
        enc_dim = int(p.get("enc_dim", 96))
        dec_dim = int(p.get("dec_dim", 160))
        enc_loops = int(p.get("enc_loops", 4))
        dec_loops = int(p.get("dec_loops", 4))
        enc_sinks = int(p.get("enc_sinks", 1))
        dec_sinks = int(p.get("dec_sinks", 1))
        voc_dim = int(v.get("dim", 120))
        voc_blocks = int(v.get("blocks", 4))

        # heads * head_dim == dim, so the sink K/V size is loops * sinks * dim.
        sink = enc_loops * enc_sinks * enc_dim + dec_loops * dec_sinks * dec_dim
        return cls(
            enc_spk=enc_dim,
            enc_film=enc_loops * 2 * enc_dim,
            dec_proj=dec_dim,
            dec_film=dec_loops * 2 * dec_dim,
            voc_film=voc_blocks * 2 * voc_dim,
            sink_k=sink,
            sink_v=sink,
        )

    @property
    def total(self) -> int:
        return sum(getattr(self, name) for name in ORDER)

    @property
    def nbytes_fp32(self) -> int:
        return self.total * 4

    @property
    def nbytes_fp16(self) -> int:
        return self.total * 2

    @property
    def nbytes_int8(self) -> int:
        # int8 codes + one fp32 scale per slice
        return self.total + len(ORDER) * 4

    def slices(self) -> dict[str, slice]:
        out: dict[str, slice] = {}
        start = 0
        for name in ORDER:
            size = getattr(self, name)
            out[name] = slice(start, start + size)
            start += size
        return out

    def unpack(self, voice_vec: torch.Tensor) -> dict[str, torch.Tensor]:
        """Split ``[..., total]`` into named views (no copy)."""
        if voice_vec.shape[-1] != self.total:
            raise ValueError(
                f"voice vector has {voice_vec.shape[-1]} floats, expected {self.total}"
            )
        return {name: voice_vec[..., sl] for name, sl in self.slices().items()}

    def pack(self, **parts: torch.Tensor) -> torch.Tensor:
        """Concatenate named parts into ``[..., total]``."""
        missing = set(ORDER) - set(parts)
        if missing:
            raise ValueError(f"missing voice parts: {sorted(missing)}")
        return torch.cat([parts[name] for name in ORDER], dim=-1)

    # -- compression -------------------------------------------------------
    @staticmethod
    def to_fp16(voice_vec: torch.Tensor) -> torch.Tensor:
        return voice_vec.to(torch.float16)

    @staticmethod
    def from_fp16(voice_vec: torch.Tensor) -> torch.Tensor:
        return voice_vec.to(torch.float32)

    def quantize_int8(self, voice_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Symmetric per-slice int8 quantization. Returns (codes, scales)."""
        vec = voice_vec.to(torch.float32)
        codes = torch.empty_like(vec, dtype=torch.int8)
        scales = torch.empty(len(ORDER), dtype=torch.float32, device=vec.device)
        for i, (name, sl) in enumerate(self.slices().items()):
            part = vec[..., sl]
            scale = part.abs().amax().clamp(min=1e-8) / 127.0
            scales[i] = scale
            codes[..., sl] = torch.round(part / scale).clamp(-127, 127).to(torch.int8)
        return codes, scales

    def dequantize_int8(self, codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        out = torch.empty(codes.shape, dtype=torch.float32, device=codes.device)
        for i, (_, sl) in enumerate(self.slices().items()):
            out[..., sl] = codes[..., sl].to(torch.float32) * scales[i]
        return out
