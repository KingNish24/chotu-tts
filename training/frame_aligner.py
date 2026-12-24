"""Looped XSA frame-level phoneme aligner + boundary-aware Viterbi."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from chotu_tts.models.v04_ipa.predictor import LoopedXSASWABlockV04


class LoopedXSAFrameAligner(nn.Module):
    """MFCC stem + language embedding + one Looped XSA block + two heads."""

    def __init__(
        self,
        num_classes: int,
        num_langs: int,
        n_mfcc: int = 40,
        dim: int = 256,
        heads: int = 4,
        loops: int = 4,
        window: int = 32,
        lookahead: int = 32,
        num_sinks: int = 1,
        ffn_mult: int = 4,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dim = dim
        self.stem = nn.Sequential(
            nn.Conv1d(n_mfcc, dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(dim, dim, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.lang_emb = nn.Embedding(num_langs, dim)
        self.block = LoopedXSASWABlockV04(
            dim,
            heads,
            loops,
            window=window,
            lookahead=lookahead,
            num_sinks=num_sinks,
            ffn_mult=ffn_mult,
        )
        head_dim = dim // heads
        self.sink_k = nn.Parameter(torch.zeros(loops, heads, num_sinks, head_dim))
        self.sink_v = nn.Parameter(torch.zeros(loops, heads, num_sinks, head_dim))
        self.phone_head = nn.Linear(dim, num_classes)
        self.bnd_head = nn.Linear(dim, 1)

    def forward(
        self, mfcc: torch.Tensor, lengths: torch.Tensor, lang_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """mfcc [B,T,F] -> (phone logits [B,T,V], boundary logits [B,T], mask [B,T])."""
        h = self.stem(mfcc.transpose(1, 2)).transpose(1, 2)
        h = h + self.lang_emb(lang_ids)[:, None, :]
        t_len = h.shape[1]
        mask = (
            torch.arange(t_len, device=h.device)[None, :] < lengths[:, None]
        ).to(h.dtype)
        sk = self.sink_k.unsqueeze(0).expand(h.shape[0], -1, -1, -1, -1)
        sv = self.sink_v.unsqueeze(0).expand(h.shape[0], -1, -1, -1, -1)
        h = self.block(h, sk, sv, mask=mask)
        return self.phone_head(h), self.bnd_head(h).squeeze(-1), mask


def viterbi_align(
    log_probs: np.ndarray,
    bnd_probs: np.ndarray,
    token_ids: np.ndarray,
    optional: np.ndarray,
    w: float = 0.5,
) -> np.ndarray:
    """Boundary-aware Viterbi; returns per-token frame durations."""
    t_len, j_len = len(log_probs), len(token_ids)
    neg = -1e30
    stay = w * np.log(np.clip(1.0 - bnd_probs, 1e-8, 1.0))
    move = w * np.log(np.clip(bnd_probs, 1e-8, 1.0))
    optional = np.asarray(optional, dtype=bool)

    dp = np.full((t_len, j_len), neg, dtype=np.float64)
    bp = np.zeros((t_len, j_len), dtype=np.int8)
    dp[0, 0] = log_probs[0, token_ids[0]]
    if j_len > 1 and optional[0]:
        dp[0, 1] = log_probs[0, token_ids[1]]

    for t in range(1, t_len):
        prev = dp[t - 1]
        stay_c = prev + stay[t]
        move1 = np.concatenate(([neg], prev[:-1] + move[t]))
        move2 = np.concatenate(([neg, neg], prev[:-2] + move[t]))
        if j_len > 2:
            move2[2:][~optional[1:-1]] = neg
        stack = np.stack([stay_c, move1, move2])
        best = stack.argmax(0)
        dp[t] = stack.max(0) + log_probs[t, token_ids]
        bp[t] = best

    j = j_len - 1
    if j_len > 1 and optional[-1] and dp[-1, j_len - 2] > dp[-1, j_len - 1]:
        j = j_len - 2
    if not np.isfinite(dp[-1, j]) or dp[-1, j] <= neg / 2:
        raise ValueError("Audio is too short for the tokens")

    dur = np.zeros(j_len, dtype=np.int64)
    for t in range(t_len - 1, -1, -1):
        dur[j] += 1
        j -= int(bp[t, j])
    return dur
