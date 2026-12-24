"""Train the Looped XSA frame-level phoneme aligner on eSpeak data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from training.frame_aligner import LoopedXSAFrameAligner, viterbi_align

IGNORE = -100


def split_rows(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    train, val, test = [], [], []
    for row in rows:
        bucket = hashlib.md5(row["text"].encode("utf-8")).digest()[0] % 10
        (val if bucket == 0 else test if bucket == 1 else train).append(row)
    return train, val, test


def load_item(row: dict) -> dict:
    with np.load(row["feat_path"]) as z:
        data = {k: np.asarray(z[k]) for k in z.files}
    data["row"] = row
    return data


def collate(items: list[dict]) -> dict:
    max_t = max(x["mfcc"].shape[0] for x in items)
    bsz = len(items)
    mfcc = torch.zeros(bsz, max_t, items[0]["mfcc"].shape[1])
    labels = torch.full((bsz, max_t), IGNORE, dtype=torch.long)
    bnd = torch.zeros(bsz, max_t)
    bnd_mask = torch.zeros(bsz, max_t, dtype=torch.bool)
    lengths = torch.zeros(bsz, dtype=torch.long)
    langs = torch.zeros(bsz, dtype=torch.long)
    for i, x in enumerate(items):
        t = x["mfcc"].shape[0]
        mfcc[i, :t] = torch.from_numpy(x["mfcc"].astype(np.float32))
        labels[i, :t] = torch.from_numpy(x["labels"].astype(np.int64))
        bnd[i, :t] = torch.from_numpy(x["bnd"].astype(np.float32))
        bnd_mask[i, :t] = True
        lengths[i] = t
        langs[i] = int(x["lang_id"])
    return {
        "mfcc": mfcc,
        "labels": labels,
        "bnd": bnd,
        "bnd_mask": bnd_mask,
        "lengths": lengths,
        "langs": langs,
        "items": items,
    }


def ctc_targets(items: list[dict], device: torch.device):
    """Phoneme-only target sequences (silence class 0 is the CTC blank)."""
    seqs, lens = [], []
    for item in items:
        ids = item["token_ids"].astype(np.int64)
        ids = ids[ids != 0]
        seqs.append(torch.from_numpy(ids).to(device))
        lens.append(len(ids))
    return torch.cat(seqs), torch.tensor(lens, device=device)


def make_batches(rows: list[dict], batch: int, shuffle: bool = True) -> list[list[dict]]:
    order = sorted(range(len(rows)), key=lambda i: rows[i].get("frames", 0))
    chunks = [order[i : i + batch] for i in range(0, len(order), batch)]
    if shuffle:
        random.shuffle(chunks)
    return [[rows[i] for i in chunk] for chunk in chunks]


@torch.inference_mode()
def evaluate(
    model: LoopedXSAFrameAligner,
    rows: list[dict],
    batch: int,
    device: torch.device,
    viterbi_rows: int,
    pos_weight: float,
) -> dict:
    model.eval()
    ce_sum, bce_sum, ctc_sum, frames, correct, bnd_frames, ctc_count = 0.0, 0.0, 0.0, 0, 0, 0, 0
    tp = fp = fn = 0
    boundary_errors: list[float] = []
    per_lang: dict[str, list[float]] = {}
    seen = 0
    for chunk in make_batches(rows, batch, shuffle=False):
        items = [load_item(r) for r in chunk]
        batch_in = collate(items)
        logits, bnd_logits, mask = model(
            batch_in["mfcc"], batch_in["lengths"], batch_in["langs"]
        )
        labels = batch_in["labels"]
        valid = labels != IGNORE
        ce = F.cross_entropy(logits[valid], labels[valid])
        bce = F.binary_cross_entropy_with_logits(
            bnd_logits[batch_in["bnd_mask"]],
            batch_in["bnd"][batch_in["bnd_mask"]],
            pos_weight=torch.tensor(pos_weight),
        )
        ctc_targets_b, ctc_lens = ctc_targets(items, device)
        ctc = F.ctc_loss(
            logits.log_softmax(-1).transpose(0, 1),
            ctc_targets_b,
            batch_in["lengths"],
            ctc_lens,
            blank=0,
            zero_infinity=True,
        )
        ctc_sum += float(ctc) * len(items)
        ctc_count += len(items)
        ce_sum += float(ce) * int(valid.sum())
        bce_sum += float(bce) * int(batch_in["bnd_mask"].sum())
        bnd_frames += int(batch_in["bnd_mask"].sum())
        frames += int(valid.sum())
        correct += int((logits.argmax(-1)[valid] == labels[valid]).sum())

        pred_b = torch.sigmoid(bnd_logits)[batch_in["bnd_mask"]] >= 0.5
        true_b = batch_in["bnd"][batch_in["bnd_mask"]] >= 0.5
        tp += int((pred_b & true_b).sum())
        fp += int((pred_b & ~true_b).sum())
        fn += int((~pred_b & true_b).sum())

        if seen < viterbi_rows:
            probs = logits.log_softmax(-1).numpy()
            bp = torch.sigmoid(bnd_logits).numpy()
            for i, item in enumerate(items):
                if seen >= viterbi_rows:
                    break
                t = int(batch_in["lengths"][i])
                row = item["row"]
                try:
                    dur = viterbi_align(
                        probs[i, :t],
                        bp[i, :t],
                        item["token_ids"].astype(np.int64),
                        item["optional"].astype(bool),
                    )
                except ValueError:
                    continue
                pred_bounds = np.cumsum(dur)[:-1]
                true_bounds = item["token_starts"][1:]
                n = min(len(pred_bounds), len(true_bounds))
                if n:
                    err = np.abs(pred_bounds[:n] - true_bounds[:n]) * 12.5
                    boundary_errors.extend(err.tolist())
                    per_lang.setdefault(row["lang"], []).extend(err.tolist())
                seen += 1
    model.train()
    return {
        "ce": ce_sum / max(frames, 1),
        "bce": bce_sum / max(bnd_frames, 1),
        "ctc": ctc_sum / max(ctc_count, 1),
        "frame_acc": correct / max(frames, 1),
        "bnd_f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "bnd_median_ms": float(np.median(boundary_errors)) if boundary_errors else float("nan"),
        "bnd_mean_ms": float(np.mean(boundary_errors)) if boundary_errors else float("nan"),
        "per_lang_median_ms": {
            k: round(float(np.median(v)), 2) for k, v in sorted(per_lang.items())
        },
        "n_boundaries": len(boundary_errors),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train the frame-level phoneme aligner.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--w-ce", type=float, default=1.0)
    ap.add_argument("--w-bce", type=float, default=0.5)
    ap.add_argument(
        "--w-ctc",
        type=float,
        default=0.0,
        help="Auxiliary CTC/ASR loss weight on the phoneme head (blank = silence class 0)",
    )
    ap.add_argument("--pos-weight", type=float, default=3.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--num-langs", type=int, default=3)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--lookahead", type=int, default=32)
    ap.add_argument("--ffn-mult", type=int, default=4)
    ap.add_argument("--viterbi-rows", type=int, default=20)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--limit-batches", type=int, default=0, help="Stop after N batches (smoke test)")
    ap.add_argument("--resume", default=None, help="Resume weights/epoch from a checkpoint")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")

    rows = [
        json.loads(line)
        for line in Path(args.manifest).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_rows, val_rows, test_rows = split_rows(rows)
    if not val_rows or not test_rows:
        raise SystemExit("Split produced an empty val/test set")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((Path(args.manifest).parent / "vocab.json").read_text(encoding="utf-8"))
    num_classes = len(vocab["tokens"])

    model = LoopedXSAFrameAligner(
        num_classes=num_classes,
        num_langs=args.num_langs,
        dim=args.dim,
        heads=args.heads,
        loops=args.loops,
        window=args.window,
        lookahead=args.lookahead,
        ffn_mult=args.ffn_mult,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"classes={num_classes} params={n_params:,} "
        f"train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}",
        flush=True,
    )

    start_epoch = 0
    best = float("inf")
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        start_epoch = int(ck.get("epoch", 0))
        val = ck.get("val") or {}
        best = float(val.get("ce", float("inf"))) + args.w_bce * float(val.get("bce", float("inf")))
        best_path = Path(args.resume).with_name("ckpt_best.pt")
        if best_path.exists():
            best_ck = torch.load(best_path, map_location="cpu", weights_only=False)
            best_val = best_ck.get("val") or {}
            best = min(
                best,
                float(best_val.get("ce", float("inf")))
                + args.w_bce * float(best_val.get("bce", float("inf"))),
            )
        print(f"resumed from {args.resume} at epoch {start_epoch} (best={best:.4f})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_rows) / args.batch))
    total_steps = max(1, steps_per_epoch * args.epochs)
    log_path = out_dir / "train_log.jsonl"
    bad_epochs = 0
    step = start_epoch * steps_per_epoch
    t0 = time.perf_counter()

    for epoch in range(start_epoch + 1, args.epochs + 1):
        for chunk in make_batches(train_rows, args.batch, shuffle=True):
            step += 1
            warm = min(step / max(args.warmup, 1), 1.0)
            frac = step / total_steps
            lr = args.lr * warm * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
            for group in opt.param_groups:
                group["lr"] = lr

            items = [load_item(r) for r in chunk]
            batch = collate(items)
            logits, bnd_logits, _ = model(batch["mfcc"], batch["lengths"], batch["langs"])
            valid = batch["labels"] != IGNORE
            ce = F.cross_entropy(logits[valid], batch["labels"][valid])
            bce = F.binary_cross_entropy_with_logits(
                bnd_logits[batch["bnd_mask"]],
                batch["bnd"][batch["bnd_mask"]],
                pos_weight=torch.tensor(args.pos_weight),
            )
            ctc_t, ctc_l = ctc_targets(items, device)
            ctc = F.ctc_loss(
                logits.log_softmax(-1).transpose(0, 1),
                ctc_t,
                batch["lengths"],
                ctc_l,
                blank=0,
                zero_infinity=True,
            )
            loss = args.w_ce * ce + args.w_bce * bce + args.w_ctc * ctc
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

            if step % args.log_every == 0:
                rec = {
                    "step": step,
                    "epoch": epoch,
                    "loss": round(float(loss), 5),
                    "ce": round(float(ce), 5),
                    "bce": round(float(bce), 5),
                    "ctc": round(float(ctc), 5),
                    "lr": round(lr, 6),
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                }
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(rec, flush=True)

            if args.limit_batches and step >= args.limit_batches:
                break

        metrics = evaluate(
            model, val_rows, args.batch, device, args.viterbi_rows, args.pos_weight
        )
        print(f"[epoch {epoch}] val {metrics}", flush=True)
        val_loss = metrics["ce"] + args.w_bce * metrics["bce"]
        if val_loss < best:
            best = val_loss
            bad_epochs = 0
            torch.save(
                {
                    "model_config": {
                        "num_classes": num_classes,
                        "num_langs": args.num_langs,
                        "dim": args.dim,
                        "heads": args.heads,
                        "loops": args.loops,
                        "window": args.window,
                        "lookahead": args.lookahead,
                        "ffn_mult": args.ffn_mult,
                    },
                    "vocab": vocab,
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val": metrics,
                },
                out_dir / "ckpt_best.pt",
            )
        else:
            bad_epochs += 1
        torch.save(
            {"model_config": model_config_dict(args, num_classes), "vocab": vocab, "state_dict": model.state_dict(), "epoch": epoch, "val": metrics},
            out_dir / "ckpt_latest.pt",
        )
        if bad_epochs >= args.patience:
            print(f"early stop after {bad_epochs} bad epochs", flush=True)
            break

    test_metrics = evaluate(
        model, test_rows, args.batch, device, args.viterbi_rows, args.pos_weight
    )
    print(f"[test] {test_metrics}", flush=True)
    (out_dir / "eval_test.json").write_text(
        json.dumps(test_metrics, indent=2) + "\n", encoding="utf-8"
    )
    return 0


def model_config_dict(args, num_classes: int) -> dict:
    return {
        "num_classes": num_classes,
        "num_langs": args.num_langs,
        "dim": args.dim,
        "heads": args.heads,
        "loops": args.loops,
        "window": args.window,
        "lookahead": args.lookahead,
        "ffn_mult": args.ffn_mult,
    }


if __name__ == "__main__":
    raise SystemExit(main())
