"""Learn phoneme durations from the dataset itself (no external aligner).

A small text/audio attention model is trained with the forward-sum objective
(as in RAD-TTS / FastPitch 1.1), then a monotonic Viterbi path gives whole-frame
durations. Every phoneme gets at least one 80 Hz frame and durations sum to the
clip length, which is what extract_features.py expects.

Usage:
  python data/align_phonemes.py --text out/vi/text.jsonl --wavs out/vi/wavs \
      --out out/vi/manifest.jsonl --vocab out/vi/vocab.json --device mps
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch import nn

HOP = 300
N_MEL = 80


def mel_basis(n_fft: int = 1024, sr: int = 24000) -> np.ndarray:
    def hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    pts = hz(np.linspace(0, 2595 * math.log10(1 + 12000 / 700), N_MEL + 2))
    f = np.linspace(0, sr / 2, n_fft // 2 + 1)
    up = (f - pts[:-2, None]) / (pts[1:-1] - pts[:-2])[:, None]
    dn = (pts[2:, None] - f) / (pts[2:] - pts[1:-1])[:, None]
    return np.clip(np.minimum(up, dn), 0, None).astype(np.float32)


MEL = mel_basis()
WIN = np.hanning(1024).astype(np.float32)


def load_mel(path: Path) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    assert sr == 24000, path
    n = max(1, math.ceil(len(wav) / HOP))
    x = np.pad(wav, (512 - HOP // 2, 1024 + HOP))
    frames = np.lib.stride_tricks.sliding_window_view(x, 1024)[::HOP][:n]
    mel = np.log((np.abs(np.fft.rfft(frames * WIN)) ** 2) @ MEL.T + 1e-5)
    return ((mel - mel.mean(0)) / (mel.std(0) + 1e-3)).astype(np.float32)


class Aligner(nn.Module):
    def __init__(self, vocab: int = 179, speakers: int = 8, d: int = 128) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.spk = nn.Embedding(speakers, d)
        self.t1, self.t2 = nn.Conv1d(d, d * 2, 3, padding=1), nn.Conv1d(d * 2, d, 1)
        self.a1 = nn.Conv1d(N_MEL, d * 2, 5, padding=2)
        self.a2 = nn.Conv1d(d * 2, d * 2, 5, padding=2)
        self.a3 = nn.Conv1d(d * 2, d, 1)

    def forward(self, ids, mel, spk):
        k = self.emb(ids).transpose(1, 2)
        k = self.t2(F.relu(self.t1(k)))
        q = mel.transpose(1, 2)
        q = self.a3(F.relu(self.a2(F.relu(self.a1(q))))) + self.spk(spk).unsqueeze(-1)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        return -((q**2).sum(-1, keepdim=True) + (k**2).sum(-1)[:, None] - 2 * q @ k.transpose(1, 2)) / math.sqrt(q.shape[-1])


def prior(t: int, p: int, scale: float = 0.05) -> np.ndarray:
    """Soft diagonal prior that steers early training."""
    a = (np.arange(t)[:, None] + 0.5) / t - (np.arange(p)[None] + 0.5) / p
    return (-(a**2) / (2 * scale)).astype(np.float32) * 10


def viterbi(logp: np.ndarray) -> np.ndarray:
    """Monotonic path over [T, P] log-probs that visits every phoneme."""
    t_len, p_len = logp.shape
    score = np.full(p_len, -np.inf)
    score[0] = logp[0, 0]
    moved = np.zeros((t_len, p_len), dtype=bool)
    for t in range(1, t_len):
        step = np.concatenate(([-np.inf], score[:-1]))
        moved[t] = step > score
        score = np.where(moved[t], step, score) + logp[t]
    durs = np.zeros(p_len, dtype=np.int64)
    p = p_len - 1
    for t in range(t_len - 1, -1, -1):
        durs[p] += 1
        p -= int(moved[t, p])
    return durs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--wavs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--speakers", default="vn_trucly,vn_minhquan,vs_thuydung,vs_adam")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-seconds", type=float, default=12.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--region", choices=["north", "south"], help="Re-phonemize the text for this accent")
    ap.add_argument("--drop-worst", type=float, default=0.03, help="Drop this share with the poorest fit")
    args = ap.parse_args()

    vocab = json.loads(Path(args.vocab).read_text(encoding="utf-8"))
    speakers = args.speakers.split(",")
    rows = [json.loads(x) for x in Path(args.text).read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if (Path(args.wavs) / f"{r['id']}.wav").exists()]
    rows = rows[: args.limit or None]
    if args.region:
        from chotu_tts.cli.vi_g2p import phonemize_vi

        for r in rows:
            r["phonemes"] = phonemize_vi(r["text"], args.region, normalized=True)
    with ThreadPoolExecutor(6) as ex:
        mels = list(ex.map(lambda r: load_mel(Path(args.wavs) / f"{r['id']}.wav"), rows))
    items = []
    for r, m in zip(rows, mels):
        ids = [0] + [vocab[c] for c in r["phonemes"]] + [0]
        if len(ids) < len(m) <= args.max_seconds * 80:
            items.append((r, np.array(ids), m))
    print(f"[data] {len(items)}/{len(rows)} clips usable", flush=True)

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = Aligner(speakers=len(speakers)).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    order = sorted(range(len(items)), key=lambda i: len(items[i][2]))
    batches = [order[i : i + args.batch_size] for i in range(0, len(order), args.batch_size)]

    def run(batch, use_prior):
        t_max, p_max = max(len(items[i][2]) for i in batch), max(len(items[i][1]) for i in batch)
        ids = np.zeros((len(batch), p_max), np.int64)
        mel = np.zeros((len(batch), t_max, N_MEL), np.float32)
        bias = np.full((len(batch), t_max, p_max), -1e4, np.float32)
        for b, i in enumerate(batch):
            _, x, m = items[i]
            ids[b, : len(x)], mel[b, : len(m)] = x, m
            bias[b, :, : len(x)] = 0
            if use_prior:
                bias[b, : len(m), : len(x)] = prior(len(m), len(x)) * use_prior
        spk = torch.tensor([speakers.index(items[i][0]["voice"]) for i in batch], device=args.device)
        s = model(torch.from_numpy(ids).to(args.device), torch.from_numpy(mel).to(args.device), spk)
        return F.log_softmax(s + torch.from_numpy(bias).to(args.device), dim=-1)

    t0 = time.time()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * step / args.steps)) + 1e-5
        batch = batches[int(rng.integers(len(batches)))]
        lp = run(batch, max(0.0, 1 - 2 * step / args.steps)).float().cpu()  # CTC runs on CPU
        plen = torch.tensor([len(items[i][1]) for i in batch])
        tlen = torch.tensor([len(items[i][2]) for i in batch])
        target = torch.arange(1, int(plen.max()) + 1).expand(len(batch), -1)
        loss = F.ctc_loss(F.pad(lp, (1, 0), value=-1e4).transpose(0, 1), target, tlen, plen, zero_infinity=True)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 200 == 0:
            print(f"[{step + 1}] loss={loss.item():.4f} {time.time() - t0:.0f}s", flush=True)

    model.eval()
    results = {}
    with torch.inference_mode():
        for batch in batches:
            lp = run(batch, 0.0).float().cpu().numpy()
            for b, i in enumerate(batch):
                _, x, m = items[i]
                part = lp[b, : len(m), : len(x)]
                d = viterbi(part)
                path = np.repeat(np.arange(len(x)), d)
                results[i] = (d, float(part[np.arange(len(m)), path].mean()))
    print(f"[fit] mean={np.mean([s for _, s in results.values()]):.4f}", flush=True)
    cut = np.quantile([s for _, s in results.values()], args.drop_worst)
    n = 0
    with Path(args.out).open("w", encoding="utf-8") as f:
        for i, (d, s) in sorted(results.items()):
            if s < cut:
                continue
            r, x, m = items[i]
            f.write(json.dumps({
                "id": r["id"], "text": r["text"], "voice": r["voice"], "phonemes": r["phonemes"],
                "audio_path": f"{Path(args.wavs).name}/{r['id']}.wav", "ids": x.tolist(),
                "frames": d.tolist(), "duration_s": len(m) / 80, "align_score": round(s, 4),
            }, ensure_ascii=False) + "\n")
            n += 1
    print(f"[ok] {n} aligned clips -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
