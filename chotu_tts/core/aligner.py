"""Training-only Monotonic Alignment Search (MASAligner) with Beta-Binomial diagonal prior."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MASAligner(nn.Module):
    """Monotonic Alignment Search + Forward-Sum (CTC-style) Aligner in FP32.

    Uses a fixed normalized acoustic target (preventing representation collapse),
    a Beta-Binomial diagonal prior, and padded-phoneme masking prior to `log_softmax`.
    Dropped completely at ONNX export.
    """

    def __init__(
        self,
        enc_dim: int = 96,
        feat_dim: int = 38,
        align_dim: int = 64,
        prior_scaling: float = 1.0,
    ) -> None:
        super().__init__()
        self.enc_dim = int(enc_dim)
        self.feat_dim = int(feat_dim)
        self.align_dim = int(align_dim)
        self.prior_scaling = float(prior_scaling)
        self.txt_proj = nn.Sequential(
            nn.LayerNorm(self.enc_dim),
            nn.Linear(self.enc_dim, self.align_dim),
            nn.SiLU(),
            nn.Linear(self.align_dim, self.feat_dim),
        )
        self.log_temp = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    @staticmethod
    def beta_binomial_log_prior(
        p_len: int,
        t_len: int,
        scaling: float = 1.0,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Exact Beta-Binomial diagonal log-prior [p_len, t_len] in FP32."""
        if p_len <= 1 or t_len <= 0:
            return torch.zeros((max(p_len, 1), max(t_len, 1)), device=device, dtype=torch.float32)
        n = float(p_len - 1)
        k = torch.arange(p_len, device=device, dtype=torch.float32).unsqueeze(1)
        t = torch.arange(t_len, device=device, dtype=torch.float32).unsqueeze(0)
        a = scaling * (t + 1.0)
        b = scaling * (float(t_len) - t)
        log_comb = (
            torch.lgamma(torch.tensor(n + 1.0, device=device, dtype=torch.float32))
            - torch.lgamma(k + 1.0)
            - torch.lgamma(n - k + 1.0)
        )
        log_beta_num = torch.lgamma(k + a) + torch.lgamma(n - k + b) - torch.lgamma(n + a + b)
        log_beta_den = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
        return log_comb + log_beta_num - log_beta_den

    @staticmethod
    def dur_stats(durs_list: list[np.ndarray]) -> dict[str, float]:
        if not durs_list:
            return {"min_dur": 0, "max_dur": 0, "mean_dur": 0.0, "pct_dur1": 0.0}
        all_d = np.concatenate([np.asarray(d, dtype=np.int32) for d in durs_list])
        return {
            "min_dur": int(all_d.min()),
            "max_dur": int(all_d.max()),
            "mean_dur": float(all_d.mean()),
            "pct_dur1": float((all_d == 1).mean() * 100.0),
        }

    def log_prob_matrix(
        self,
        enc: torch.Tensor,
        ac_feats: torch.Tensor,
        p_lens: torch.Tensor | None = None,
        f_lens: torch.Tensor | None = None,
        prior_weight: float = 1.0,
    ) -> torch.Tensor:
        """Compute [B, L, T] log-likelihood matrix in FP32 against fixed normalized ac_feats.

        Args:
            enc: [B, L, enc_dim] encoder states.
            ac_feats: [B, T, feat_dim] globally normalized acoustic targets (e.g., mcep36+lf0+vuv).
            p_lens: optional [B] valid phoneme lengths (padded phonemes masked BEFORE log_softmax).
            f_lens: optional [B] valid frame lengths.
            prior_weight: Beta-Binomial diagonal prior weight.
        """
        mu = self.txt_proj(enc.float())
        ac_norm = ac_feats.float()
        mu2 = (mu * mu).sum(dim=-1, keepdim=True)
        ac2 = (ac_norm * ac_norm).sum(dim=-1).unsqueeze(1)
        dist2 = (mu2 + ac2 - 2.0 * torch.matmul(mu, ac_norm.transpose(1, 2))).clamp(min=0.0) / float(
            self.feat_dim
        )
        scale = torch.exp(torch.clamp(self.log_temp, -1.5, 2.0)) * math.sqrt(float(self.feat_dim))
        logits = -0.5 * dist2 * scale

        bsz, p_max, t_max = logits.shape
        if p_lens is not None or f_lens is not None:
            prior_add = torch.zeros_like(logits)
            mask_val = torch.zeros_like(logits)
            for b in range(bsz):
                p_len = int(p_lens[b].item()) if p_lens is not None else p_max
                t_len = int(f_lens[b].item()) if f_lens is not None else t_max
                if prior_weight > 0.0 and p_len > 1 and t_len > 0:
                    lp_prior = self.beta_binomial_log_prior(
                        p_len, t_len, scaling=self.prior_scaling, device=logits.device
                    )
                    prior_add[b, :p_len, :t_len] = prior_weight * lp_prior
                if p_len < p_max:
                    mask_val[b, p_len:, :] = -1e4
            logits = logits + prior_add + mask_val
        elif prior_weight > 0.0 and p_max > 1 and t_max > 0:
            lp_prior = self.beta_binomial_log_prior(
                p_max, t_max, scaling=self.prior_scaling, device=logits.device
            )
            logits = logits + prior_weight * lp_prior.unsqueeze(0)

        return F.log_softmax(logits, dim=1)

    def forward_sum_loss(
        self, log_p: torch.Tensor, p_lens: torch.Tensor, f_lens: torch.Tensor
    ) -> torch.Tensor:
        """Differentiable monotonic forward-sum loss in FP32 (strictly stay-or-advance)."""
        bsz = log_p.shape[0]
        losses = []
        neg_inf = -1e9
        for b in range(bsz):
            p_len = int(p_lens[b].item())
            t_len = int(f_lens[b].item())
            if p_len <= 1 or t_len <= p_len:
                continue
            lp = log_p[b, :p_len, :t_len]
            alpha = torch.full((p_len,), neg_inf, device=lp.device, dtype=torch.float32)
            alpha[0] = lp[0, 0]
            for t in range(1, t_len):
                prev_shift = torch.cat([alpha.new_tensor([neg_inf]), alpha[:-1]], dim=0)
                alpha = torch.logaddexp(alpha, prev_shift) + lp[:, t]
            losses.append(-alpha[p_len - 1] / float(t_len))
        if not losses:
            return log_p.sum() * 0.0
        return torch.stack(losses).mean()

    @torch.no_grad()
    def viterbi_mas(
        self, log_p: torch.Tensor, p_lens: torch.Tensor, f_lens: torch.Tensor
    ) -> list[np.ndarray]:
        """Exact Viterbi Monotonic Alignment Search DP in FP32. Returns durations >= 1 summing to T."""
        bsz = log_p.shape[0]
        out_durs: list[np.ndarray] = []
        lp_np = log_p.detach().cpu().float().numpy()
        for b in range(bsz):
            p_len = int(p_lens[b].item())
            t_len = int(f_lens[b].item())
            if p_len <= 0 or t_len <= 0:
                out_durs.append(np.ones((max(p_len, 1),), dtype=np.int32))
                continue
            if t_len <= p_len:
                out_durs.append(np.ones((p_len,), dtype=np.int32))
                continue
            lp = lp_np[b, :p_len, :t_len]
            q_dp = np.full((p_len, t_len), -1e9, dtype=np.float32)
            q_dp[0, 0] = lp[0, 0]
            for t in range(1, t_len):
                j_min = max(0, p_len - (t_len - t))
                j_max = min(p_len - 1, t)
                if j_min == 0:
                    q_dp[0, t] = q_dp[0, t - 1] + lp[0, t]
                    j_start = 1
                else:
                    j_start = j_min
                if j_start <= j_max:
                    stay = q_dp[j_start : j_max + 1, t - 1]
                    adv = q_dp[j_start - 1 : j_max, t - 1]
                    q_dp[j_start : j_max + 1, t] = np.maximum(stay, adv) + lp[j_start : j_max + 1, t]

            durs = np.zeros((p_len,), dtype=np.int32)
            j = p_len - 1
            for t in range(t_len - 1, -1, -1):
                durs[j] += 1
                if j > 0 and t > 0:
                    if j == t or q_dp[j - 1, t - 1] >= q_dp[j, t - 1]:
                        j -= 1
            if int(durs.sum()) != t_len or int(durs.min()) < 1:
                raise RuntimeError(f"MAS DP invariant violated: sum={durs.sum()}, T={t_len}, min={durs.min()}")
            out_durs.append(durs)
        return out_durs


__all__ = ["MASAligner"]
