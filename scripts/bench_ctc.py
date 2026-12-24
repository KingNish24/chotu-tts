"""Benchmark forward/backward speed of the CTC aligner architectures.

Run one architecture per process so peak RSS is attributable:

    python scripts/bench_ctc.py --arch conformer --frames 750 --threads 4
    python scripts/bench_ctc.py --arch looped --frames 750 --threads 4
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

try:
    import resource
except ImportError:  # Windows
    resource = None

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from training.aligner import ConformerCTCModel  # noqa: E402
from training.aligner_looped import LoopedXSACTC  # noqa: E402


def build_model(args):
    if args.arch == "conformer":
        return ConformerCTCModel(
            vocab_size=args.vocab_size,
            dim=args.dim,
            heads=args.heads,
            layers=args.layers,
            kernel_size=15,
            n_mels=80,
            subsample=2,
        )
    return LoopedXSACTC(
        vocab_size=args.vocab_size,
        dim=args.dim,
        heads=args.heads,
        blocks=args.blocks,
        loops=args.loops,
        window=args.window,
        lookahead=args.lookahead,
        num_sinks=args.sinks,
        n_mels=80,
        subsample=2,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark CTC forward/backward speed.")
    ap.add_argument("--arch", choices=["conformer", "looped"], required=True)
    ap.add_argument("--frames", type=int, default=750, help="Mel frames (10 s at 24 kHz)")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--dim", type=int, default=144)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4, help="Conformer layers")
    ap.add_argument("--blocks", type=int, default=1, help="Looped blocks")
    ap.add_argument("--loops", type=int, default=4, help="Weight-tied loops per block")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--lookahead", type=int, default=2)
    ap.add_argument("--sinks", type=int, default=1)
    ap.add_argument("--vocab-size", type=int, default=164)
    ap.add_argument("--target-len", type=int, default=None)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    model = build_model(args).train()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    mel = torch.randn(args.batch, args.frames, 80)
    lengths = torch.full((args.batch,), args.frames, dtype=torch.long)
    target_len = args.target_len or max(1, round(args.frames * 0.19))
    targets = torch.randint(1, args.vocab_size, (args.batch, target_len))
    tgt_len = torch.full((args.batch,), target_len, dtype=torch.long)

    fwd: list[float] = []
    bwd: list[float] = []
    for i in range(args.warmup + args.iters):
        model.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        logits, out_len = model(mel, lengths)
        log_probs = logits.log_softmax(-1).transpose(0, 1)
        loss = F.ctc_loss(
            log_probs, targets, out_len, tgt_len, blank=0, zero_infinity=True
        )
        t1 = time.perf_counter()
        loss.backward()
        t2 = time.perf_counter()
        if i >= args.warmup:
            fwd.append(t1 - t0)
            bwd.append(t2 - t1)

    result = {
        "arch": args.arch,
        "frames": args.frames,
        "seq_len": int((args.frames + 1) // 2),
        "batch": args.batch,
        "target_len": target_len,
        "params": n_params,
        "dim": args.dim,
        "heads": args.heads,
        "layers": args.layers if args.arch == "conformer" else None,
        "blocks": args.blocks if args.arch == "looped" else None,
        "loops": args.loops if args.arch == "looped" else None,
        "forward_ms": round(statistics.median(fwd) * 1e3, 3),
        "backward_ms": round(statistics.median(bwd) * 1e3, 3),
        "fwd_bwd_ms": round((statistics.median(fwd) + statistics.median(bwd)) * 1e3, 3),
        "forward_min_ms": round(min(fwd) * 1e3, 3),
        "backward_min_ms": round(min(bwd) * 1e3, 3),
        "maxrss_mb": (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
            if resource is not None
            else None
        ),
        "threads": args.threads,
    }
    print("RESULT " + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
