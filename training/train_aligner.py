"""Train the character-level CTC Conformer aligner on eSpeak corpus labels.

Usage::

    OMP_NUM_THREADS=8 python training/train_aligner.py \
        --labels .local/espeak_corpus/en-us/labels.jsonl \
                 .local/espeak_corpus/hi/labels.jsonl \
        --out-dir runs/v04_aligner --steps 2000 --device cpu
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.aligner import (
    ConformerCTCModel,
    LogMel,
    ctc_posteriors,
    load_corpus_labels,
    load_wav,
    min_ctc_length,
)
from training.config import lr_scale


def build_charset(vocab_path: str | Path) -> list[str]:
    vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    skip = {"BOS", "EOS", "PAD"}
    return sorted(c for c in vocab if c not in skip and not c.startswith("reserved_"))


class Corpus(torch.utils.data.Dataset):
    def __init__(
        self,
        rows: list[dict],
        char_to_id: dict[str, int],
        sample_rate: int,
        max_duration: float = 0.0,
    ):
        import soundfile as sf

        self.rows = []
        for r in rows:
            target = [char_to_id[c] for c in r.get("base_ipa", "") if c in char_to_id]
            if not target or not Path(r["wav"]).exists():
                continue
            if max_duration > 0:
                info = sf.info(r["wav"])
                if info.samplerate and info.frames / info.samplerate > max_duration:
                    continue
            self.rows.append((r["wav"], target))
        self.sample_rate = sample_rate

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        wav_path, target = self.rows[i]
        wav = load_wav(wav_path, self.sample_rate)
        return torch.from_numpy(wav), torch.tensor(target, dtype=torch.long)


def frame_target(
    target_ids: torch.Tensor, durs80: torch.Tensor, lead80: float, t_len: int
) -> torch.Tensor:
    """Build a per-CTC-frame phoneme target (0 = blank) from 80 Hz durations.

    ``lead80`` is the eSpeak start offset of the first phoneme in 80 Hz frames,
    so leading silence stays blank instead of shifting every phoneme.
    """
    cum = torch.cumsum(durs80.float(), dim=0) + float(lead80)
    bounds = torch.round(cum * (75.0 / 80.0)).long()
    pos0 = int(round(float(lead80) * 75.0 / 80.0))
    out = torch.zeros(t_len, dtype=torch.long)
    pos, prev = max(pos0, 0), -1
    for tid, end in zip(target_ids.tolist(), bounds.tolist()):
        dur = max(int(end) - pos, 0)
        if dur > 0 and tid == prev and pos < t_len:
            pos += 1  # CTC needs a blank between repeated tokens
        dur = min(dur, max(t_len - pos, 0))
        if dur > 0:
            out[pos : pos + dur] = int(tid)
            pos += dur
        prev = tid
    return out


def collate(batch):
    wavs = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    durations = [
        item[2] if len(item) > 2 else torch.zeros(item[1].numel(), dtype=torch.float32)
        for item in batch
    ]
    dur_mask = [
        torch.ones(item[1].numel(), dtype=torch.bool)
        if len(item) > 2
        else torch.zeros(item[1].numel(), dtype=torch.bool)
        for item in batch
    ]
    leads = torch.tensor(
        [float(item[3]) if len(item) > 3 else 0.0 for item in batch], dtype=torch.float32
    )
    lengths = torch.tensor([w.numel() for w in wavs], dtype=torch.long)
    wavs = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True)
    tgt_len = torch.tensor([t.numel() for t in targets], dtype=torch.long)
    return (
        wavs,
        lengths,
        torch.cat(targets),
        tgt_len,
        torch.cat(durations),
        torch.cat(dur_mask),
        leads,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--vocab", default="data/vocab_v04.json")
    ap.add_argument("--out-dir", default="runs/v04_aligner")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dim", type=int, default=144)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--kernel-size", type=int, default=15)
    ap.add_argument("--n-mels", type=int, default=80)
    ap.add_argument("--subsample", type=int, default=2, choices=[2, 4])
    ap.add_argument("--sample-rate", type=int, default=16000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="checkpoint to fine-tune from")
    ap.add_argument("--resume", default=None, help="checkpoint to resume from (weights + step)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--max-duration", type=float, default=0.0, help="Skip utterances longer than this (seconds)")
    ap.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant")
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument(
        "--blank-penalty",
        type=float,
        default=0.0,
        help="Weight for the mean CTC blank probability (pushes sharper alignments)",
    )
    ap.add_argument(
        "--synth-ratio",
        type=float,
        default=0.0,
        help="Fraction of training batches synthesized live with eSpeak NG",
    )
    ap.add_argument(
        "--synth-ratio-end",
        type=float,
        default=None,
        help="If set, linearly decay --synth-ratio to this value",
    )
    ap.add_argument(
        "--synth-decay-steps",
        type=int,
        default=0,
        help="Steps over which to decay --synth-ratio to --synth-ratio-end",
    )
    ap.add_argument("--text-pool", default=None, help="JSONL with lang/text fields for eSpeak")
    ap.add_argument("--synth-rate", type=int, default=175, help="eSpeak speaking rate (wpm)")
    ap.add_argument("--synth-pitch", type=int, default=50, help="eSpeak pitch (0-100)")
    ap.add_argument("--synth-max-seconds", type=float, default=20.0)
    ap.add_argument(
        "--dur-loss-weight",
        type=float,
        default=0.0,
        help="Auxiliary duration loss weight (needs eSpeak duration targets)",
    )
    ap.add_argument("--dur-loss-every", type=int, default=4)
    ap.add_argument(
        "--nll-loss-weight",
        type=float,
        default=0.0,
        help="Frame-level alignment NLL weight (needs eSpeak duration targets)",
    )
    ap.add_argument("--nll-loss-every", type=int, default=1)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    chars = build_charset(args.vocab)
    char_to_id = {c: i + 1 for i, c in enumerate(chars)}  # 0 is CTC blank
    rows = load_corpus_labels(args.labels)
    train_rows = [r for r in rows if r.get("split", "train") == "train"]
    dev_rows = [r for r in rows if r.get("split") == "dev"]
    train_ds = Corpus(train_rows, char_to_id, args.sample_rate, max_duration=args.max_duration)
    dev_ds = Corpus(dev_rows, char_to_id, args.sample_rate, max_duration=args.max_duration)
    if len(dev_ds) == 0:
        print("WARNING: no split=='dev' rows found; skipping dev evaluation.", flush=True)

    synth_stream = None
    if args.synth_ratio > 0:
        if not args.text_pool:
            raise SystemExit("--synth-ratio requires --text-pool")
        from training.espeak_stream import ESpeakStream, load_text_pool

        synth_stream = ESpeakStream(
            load_text_pool(args.text_pool),
            char_to_id,
            sample_rate=args.sample_rate,
            seed=args.seed,
            max_seconds=args.synth_max_seconds,
            rate=args.synth_rate,
            pitch=args.synth_pitch,
        )
        print(
            f"eSpeak stream: {len(synth_stream.pool)} languages, "
            f"synth_ratio={args.synth_ratio}",
            flush=True,
        )

    init_ckpt = None
    start_step = 0
    subsample = args.subsample
    n_mels = args.n_mels
    kernel_size = args.kernel_size
    ckpt_source = args.resume or args.init
    if ckpt_source:
        init_ckpt = torch.load(ckpt_source, map_location="cpu", weights_only=False)
        if args.resume:
            start_step = int(init_ckpt.get("step", 0))
        if init_ckpt.get("charset") != chars:
            raise SystemExit("checkpoint charset does not match the current vocabulary")
        ckpt_cfg = init_ckpt.get("model_config") or {}
        ckpt_sub = int(ckpt_cfg.get("subsample", 4))
        ckpt_mels = int(ckpt_cfg.get("n_mels", n_mels))
        ckpt_ks = int(ckpt_cfg.get("kernel_size", kernel_size))
        if (ckpt_sub, ckpt_mels, ckpt_ks) != (subsample, n_mels, kernel_size):
            print(
                f"WARNING: adopting init checkpoint architecture "
                f"(subsample={ckpt_sub}, n_mels={ckpt_mels}, kernel_size={ckpt_ks}) "
                f"instead of CLI (subsample={subsample}, n_mels={n_mels}, kernel_size={kernel_size})",
                flush=True,
            )
            subsample, n_mels, kernel_size = ckpt_sub, ckpt_mels, ckpt_ks

    mel = LogMel(sample_rate=args.sample_rate, n_mels=n_mels).to(device)
    model = ConformerCTCModel(
        vocab_size=len(chars) + 1,
        dim=args.dim,
        heads=args.heads,
        layers=args.layers,
        kernel_size=kernel_size,
        n_mels=n_mels,
        subsample=subsample,
    ).to(device)
    dur_head = None
    if args.dur_loss_weight > 0:
        dur_head = torch.nn.Sequential(
            torch.nn.Linear(model.out.in_features, 128),
            torch.nn.SiLU(),
            torch.nn.Linear(128, 1),
        ).to(device)
    params = list(model.parameters())
    if dur_head is not None:
        params += list(dur_head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    if init_ckpt is not None:
        model.load_state_dict(init_ckpt["state_dict"])
        verb = "resumed" if args.resume else "initialized"
        print(f"{verb} from {ckpt_source} (step {init_ckpt.get('step')})", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "charset.json").write_text(json.dumps(chars, ensure_ascii=False), encoding="utf-8")

    def run_batch(batch, train: bool, step: int = 0):
        wavs, lengths, targets, tgt_len, dur_targets, dur_mask, lead_targets = batch
        wavs, lengths = wavs.to(device), lengths.to(device)
        targets, tgt_len = targets.to(device), tgt_len.to(device)
        dur_targets, dur_mask = dur_targets.to(device), dur_mask.to(device)
        lead_targets = lead_targets.to(device)
        feats = mel(wavs)
        mel_lengths = (lengths // mel.hop) + 1
        if args.dur_loss_weight > 0:
            logits, out_len, hidden = model(feats, mel_lengths, return_hidden=True)
        else:
            logits, out_len = model(feats, mel_lengths)
            hidden = None
        offsets = torch.cat([torch.zeros(1, dtype=torch.long, device=tgt_len.device), tgt_len.cumsum(0)])
        min_lens = torch.tensor(
            [min_ctc_length(targets[offsets[i] : offsets[i + 1]].tolist()) for i in range(tgt_len.numel())],
            dtype=out_len.dtype,
            device=out_len.device,
        )
        keep = out_len >= min_lens
        if not bool(keep.any()):
            return None
        log_probs = logits.log_softmax(-1).transpose(0, 1)
        if not bool(keep.all()):
            idxs = keep.nonzero().flatten().tolist()
            targets = torch.cat([targets[offsets[i] : offsets[i + 1]] for i in idxs])
            dur_targets = torch.cat([dur_targets[offsets[i] : offsets[i + 1]] for i in idxs])
            dur_mask = torch.cat([dur_mask[offsets[i] : offsets[i + 1]] for i in idxs])
            lead_targets = lead_targets[keep]
            log_probs = log_probs[:, keep]
            logits = logits[keep]
            if hidden is not None:
                hidden = hidden[keep]
            tgt_len = tgt_len[keep]
            out_len = out_len[keep]
            offsets = torch.cat(
                [torch.zeros(1, dtype=torch.long, device=tgt_len.device), tgt_len.cumsum(0)]
            )
        ctc = F.ctc_loss(
            log_probs, targets, out_len, tgt_len, blank=0, zero_infinity=True
        )
        with torch.no_grad():
            blank_prob = log_probs[..., 0].exp()
            frame_mask = (
                torch.arange(log_probs.shape[0], device=out_len.device)[:, None]
                < out_len[None, :]
            )
            mean_blank = (blank_prob * frame_mask).sum() / frame_mask.sum().clamp(min=1)
        loss = ctc
        if args.blank_penalty > 0:
            loss = loss + args.blank_penalty * mean_blank

        dur_loss_val = 0.0
        if (
            hidden is not None
            and dur_head is not None
            and bool(dur_mask.any())
            and step % max(args.dur_loss_every, 1) == 0
        ):
            losses = []
            for b in range(tgt_len.numel()):
                s0, s1 = int(offsets[b]), int(offsets[b + 1])
                if not bool(dur_mask[s0:s1].any()):
                    continue
                t_valid = int(out_len[b])
                post = ctc_posteriors(log_probs[:t_valid, b].detach().float(), targets[s0:s1]).exp()
                weights = post[:, 1::2]  # [T, S]
                exp_dur = weights.sum(0)  # [S]
                valid = exp_dur > 0
                if not bool(valid.any()):
                    continue
                pooled = (weights.T @ hidden[b, :t_valid]) / exp_dur.clamp(min=1e-6)[:, None]
                pred = dur_head(pooled[valid]).squeeze(-1)
                losses.append(F.mse_loss(pred, torch.log1p(dur_targets[s0:s1][valid])))
            if losses:
                dur_loss = torch.stack(losses).mean()
                loss = loss + args.dur_loss_weight * dur_loss
                dur_loss_val = float(dur_loss.detach())

        nll_loss_val = 0.0
        if (
            args.nll_loss_weight > 0
            and bool(dur_mask.any())
            and step % max(args.nll_loss_every, 1) == 0
        ):
            losses = []
            for b in range(tgt_len.numel()):
                s0, s1 = int(offsets[b]), int(offsets[b + 1])
                if not bool(dur_mask[s0:s1].any()):
                    continue
                t_valid = int(out_len[b])
                ft = frame_target(
                    targets[s0:s1], dur_targets[s0:s1], float(lead_targets[b]), t_valid
                ).to(logits.device)
                losses.append(F.cross_entropy(logits[b, :t_valid], ft))
            if losses:
                nll = torch.stack(losses).mean()
                loss = loss + args.nll_loss_weight * nll
                nll_loss_val = float(nll.detach())

        if train:
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        return float(ctc.detach()), float(mean_blank), dur_loss_val, nll_loss_val

    def get_batch(ds):
        idx = [random.randrange(len(ds)) for _ in range(min(args.batch, len(ds)))]
        return collate([ds[i] for i in idx])

    def synth_ratio_at(step: int) -> float:
        if args.synth_ratio_end is None or args.synth_decay_steps <= 0:
            return args.synth_ratio
        frac = min(max(step / float(args.synth_decay_steps), 0.0), 1.0)
        return args.synth_ratio + (args.synth_ratio_end - args.synth_ratio) * frac

    def get_train_batch(synth_ratio: float):
        if synth_stream is not None and random.random() < synth_ratio:
            items = []
            for _ in range(args.batch):
                s = synth_stream.sample()
                if s is not None:
                    wav, target, _, target_durs, lead80 = s
                    items.append(
                        (
                            torch.from_numpy(wav),
                            torch.tensor(target, dtype=torch.long),
                            torch.tensor(target_durs, dtype=torch.float32),
                            lead80,
                        )
                    )
            if items:
                return collate(items)
        return get_batch(train_ds)

    model.train()
    running = 0.0
    running_blank = 0.0
    running_dur = 0.0
    running_nll = 0.0
    ran = 0
    best_dev_loss = float("inf")
    if args.resume and init_ckpt is not None:
        best_dev_loss = float(init_ckpt.get("dev_loss", float("inf")))
        best_path = Path(args.resume).with_name("aligner_best.pt")
        if best_path.exists():
            try:
                best_ck = torch.load(best_path, map_location="cpu", weights_only=False)
                best_dev_loss = min(best_dev_loss, float(best_ck.get("dev_loss", float("inf"))))
            except Exception:
                pass
    model_config = {
        "vocab_size": len(chars) + 1,
        "dim": args.dim,
        "heads": args.heads,
        "layers": args.layers,
        "kernel_size": kernel_size,
        "n_mels": n_mels,
        "subsample": subsample,
    }
    for step in range(start_step + 1, args.steps + 1):
        lr = args.lr * lr_scale(
            step - 1, args.steps, args.warmup_steps, args.min_lr_ratio, args.lr_schedule
        )
        for group in opt.param_groups:
            group["lr"] = lr
        synth_ratio = synth_ratio_at(step)
        res = run_batch(get_train_batch(synth_ratio), train=True, step=step)
        if res is not None:
            loss, blank, dur, nll = res
            running += loss
            running_blank += blank
            running_dur += dur
            running_nll += nll
            ran += 1
        if step % args.log_every == 0:
            train_loss = running / max(ran, 1)
            train_blank = running_blank / max(ran, 1)
            train_dur = running_dur / max(ran, 1)
            train_nll = running_nll / max(ran, 1)
            running = 0.0
            running_blank = 0.0
            running_dur = 0.0
            running_nll = 0.0
            ran = 0
            dev = None
            dev_blank = None
            if len(dev_ds) > 0:
                model.eval()
                with torch.inference_mode():
                    dev_res = [
                        v
                        for v in (run_batch(get_batch(dev_ds), train=False) for _ in range(5))
                        if v is not None
                    ]
                if dev_res:
                    dev = sum(v[0] for v in dev_res) / len(dev_res)
                    dev_blank = sum(v[1] for v in dev_res) / len(dev_res)
                model.train()
            if dev is not None:
                print(
                    f"step {step:5d}  lr {lr:.2e}  synth {synth_ratio:.2f}  train {train_loss:.4f}  "
                    f"blank {train_blank:.3f}  dur {train_dur:.3f}  nll {train_nll:.3f}  "
                    f"dev {dev:.4f}  dev_blank {dev_blank:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"step {step:5d}  lr {lr:.2e}  synth {synth_ratio:.2f}  train {train_loss:.4f}  "
                    f"blank {train_blank:.3f}  dur {train_dur:.3f}  nll {train_nll:.3f}  dev n/a",
                    flush=True,
                )
            ckpt = {
                "model_config": model_config,
                "charset": chars,
                "state_dict": model.state_dict(),
                "step": step,
                "blank_penalty": args.blank_penalty,
                "lr_schedule": args.lr_schedule,
                "dur_loss_weight": args.dur_loss_weight,
            }
            if dev is not None:
                ckpt["dev_loss"] = dev
                ckpt["dev_blank"] = dev_blank
            torch.save(ckpt, out_dir / "aligner_latest.pt")
            if dev is not None and dev < best_dev_loss:
                best_dev_loss = dev
                torch.save(ckpt, out_dir / "aligner_best.pt")

    if synth_stream is not None:
        synth_stream.close()
    print(f"train sentences {len(train_ds)}  dev sentences {len(dev_ds)}  charset {len(chars)}")


if __name__ == "__main__":
    main()
