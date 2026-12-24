"""Looped XSA-SWA CTC aligner built from the v0.4 predictor block.

The encoder is a single weight-tied ``LoopedXSASWABlockV04`` (the same block the
v0.4 predictor uses for its encoder), with learnable pinned sinks instead of a
per-voice sink table.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from chotu_tts.models.v04_ipa.predictor import LoopedXSASWABlockV04


class LoopedXSACTC(nn.Module):
    """Conv frontend + Looped XSA-SWA transformer + CTC head."""

    def __init__(
        self,
        vocab_size: int,
        dim: int = 144,
        heads: int = 4,
        blocks: int = 1,
        loops: int = 4,
        window: int = 60,
        lookahead: int = 2,
        num_sinks: int = 1,
        n_mels: int = 80,
        subsample: int = 2,
    ) -> None:
        super().__init__()
        if subsample not in (2, 4):
            raise ValueError(f"subsample must be 2 or 4, got {subsample}")
        self.subsample = subsample
        self.dim = dim
        self.heads = heads
        self.loops = loops
        self.num_sinks = num_sinks
        self.head_dim = dim // heads

        stride2 = 2 if subsample == 4 else 1
        self.frontend = nn.Sequential(
            nn.Conv1d(n_mels, dim, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(dim, dim, kernel_size=5, stride=stride2, padding=2),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [
                LoopedXSASWABlockV04(
                    dim,
                    heads,
                    loops,
                    window=window,
                    lookahead=lookahead,
                    num_sinks=num_sinks,
                )
                for _ in range(blocks)
            ]
        )
        # Global pinned sinks, shared by all blocks (the predictor supplies them
        # per voice; a CTC aligner has no voice).
        self.sink_k = nn.Parameter(torch.zeros(loops, heads, num_sinks, self.head_dim))
        self.sink_v = nn.Parameter(torch.zeros(loops, heads, num_sinks, self.head_dim))
        self.out = nn.Linear(dim, vocab_size)

    def out_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        return torch.div(lengths + (self.subsample - 1), self.subsample, rounding_mode="floor")

    def forward(self, mel: torch.Tensor, lengths: torch.Tensor):
        """mel [B, T, M] -> (logits [B, T//subsample, V], out lengths)."""
        h = self.frontend(mel.transpose(1, 2)).transpose(1, 2)
        out_len = self.out_lengths(lengths)
        mask = (
            torch.arange(h.shape[1], device=h.device)[None, :] < out_len[:, None]
        ).to(h.dtype)
        sk = self.sink_k.unsqueeze(0).expand(h.shape[0], -1, -1, -1, -1)
        sv = self.sink_v.unsqueeze(0).expand(h.shape[0], -1, -1, -1, -1)
        for blk in self.blocks:
            h = blk(h, sk, sv, mask=mask)
        return self.out(h), out_len
