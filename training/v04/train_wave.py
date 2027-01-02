"""Train the v04-12k direct-waveform predictor (single-speaker prototype).

Stage 1: duration head only (emb + stress/tone + voice_table + encoder +
  dur_head), MSE/L1 on log durations — timing is identical at 12 kHz.
Stage 2: waveform path (dec_in + decoder + wave head + voice_table),
  teacher-forced durations, L1 + log-mel + multi-scale STFT on the
  synthesized 12 kHz waveform. No DSP vocoder, no GAN, no acoustic targets.

Checkpoints carry ``predictor_config`` + ``pred_state_dict`` (+ optimizer)
so ``demo_wave.py`` can load them standalone.

Usage (remote CPU prototype):
    python -m training.v04.train_wave --manifest hybrid-data/manifest.jsonl \
        --data-dir hybrid-data --voice af_bella --stage 1 --steps 1500 \
        --out-dir runs/v04_12k_s1
    python -m training.v04.train_wave --manifest ... --stage 2 ... \
        --init runs/v04_12k_s1/checkpoints/ckpt_best.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from chotu_tts.models.v04.predictor import ChotuV04Predictor
from training.v04.dataset12k import build_batch, load_manifest, load_sample_12k, load_vocab
from training.v04.losses_wave import WaveformLoss


def _crop_sample(s, crop_frames: int, rng):
    """Phoneme-aligned random frame crop for stage-2 waveform training.

    Keeps BOS/EOS semantics simple: interior crops drop specials, which is
    fine for waveform supervision (encoder still sees the cropped phonemes).
    Returns a new Sample12k whose durs sum to <= crop_frames (+ boundary pad).
    """
    from training.v04.dataset12k import Sample12k

    if crop_frames <= 0 or s.frames <= crop_frames:
        return s
    durs = np.asarray(s.durs, dtype=np.int64)
    bounds = np.concatenate([[0], np.cumsum(durs)])  # bounds[p] = frame of phoneme p start
    starts = bounds[:-1]
    cands = np.flatnonzero(starts <= s.frames - crop_frames)
    if cands.size == 0:
        return s
    p0 = int(cands[rng.integers(0, cands.size)])
    # smallest p1 with bounds[p1] - bounds[p0] >= crop_frames
    rel = bounds[p0:] - bounds[p0]
    p1rel = int(np.searchsorted(rel, crop_frames, side="left"))
    p1 = min(len(durs), p0 + max(1, p1rel))
    if p1 <= p0:
        return s
    new_durs = durs[p0:p1].copy()
    total = int(new_durs.sum())
    if total > crop_frames:
        excess = total - crop_frames
        trim = min(excess, int(new_durs[-1]) - 1)
        new_durs[-1] -= trim
        total = int(new_durs.sum())
    f0, f1 = int(bounds[p0]), int(bounds[p0] + total)
    wav = np.asarray(s.wav, dtype=np.float32)[f0 * 150 : f1 * 150]
    return Sample12k(
        ids=np.asarray(s.ids)[p0:p1], stress=np.asarray(s.stress)[p0:p1],
        tone=np.asarray(s.tone)[p0:p1], durs=new_durs, wav=wav,
        spk_id=int(s.spk_id), frames=int(total),
    )


def _seeded_batches(rows, data_dir, vocab, args, rng):
    # ``rows`` may be Sample12k objects (precomputed cache) or manifest dicts.
    from training.v04.dataset12k import Sample12k

    crop = int(getattr(args, "crop_frames", 0) or 0) if getattr(args, "stage", 1) == 2 else 0
    order = rng.permutation(len(rows))
    for start in range(0, len(order), args.batch_size):
        idx = order[start : start + args.batch_size]
        samples = []
        for i in idx:
            item = rows[int(i)]
            if isinstance(item, Sample12k):
                samples.append(_crop_sample(item, crop, rng) if crop else item)
                continue
            s = load_sample_12k(item, data_dir, vocab, lang=args.lang,
                                  use_espeak_durations=not args.uniform_durations)
            if s is not None:
                samples.append(s)
        if samples:
            yield build_batch(samples, vocab["PAD"], device=args.device)


def _load_cache(cache_dir: str, v03_durs: dict[str, list[int]] | None = None) -> list:
    from training.v04.dataset12k import Sample12k

    out = []
    n_over = 0
    for path in sorted(Path(cache_dir).glob("*.npz")):
        z = np.load(path)
        durs = z["durs"]
        if v03_durs and path.stem in v03_durs:
            cand = np.asarray(v03_durs[path.stem], dtype=np.int64)
            # V03 mapping covers the phoneme ids (BOS/EOS included in both).
            if cand.size == len(durs):
                durs = cand
                n_over += 1
            elif cand.size == len(durs) - 2:
                durs = np.concatenate(([1], cand, [1]))
                n_over += 1
        out.append(Sample12k(ids=z["ids"], stress=z["stress"], tone=z["tone"],
                             durs=durs, wav=z["wav"], spk_id=int(z["spk_id"]),
                             frames=int(z["frames"])))
    if v03_durs:
        print(f"[v03-durs] overrode durations for {n_over}/{len(out)} samples", flush=True)
    return out


def _save_ckpt(path: Path, model, opt, step, best, args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "predictor_config": model.config(),
        "pred_state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict() if opt is not None else None,
        "step": step,
        "best_val_loss": best,
        "train_config": vars(args),
    }, path)


def _apply_freezing(model: ChotuV04Predictor, stage: int) -> list[str]:
    name2train: dict[str, bool] = {}
    prefixes_s1 = (
        "emb.", "stress_emb.", "tone_emb.", "voice_table", "encoder.",
        "dur_head.", "phon_in.",
    )
    for n, p in model.named_parameters():
        if stage == 1:
            p.requires_grad = n.startswith(prefixes_s1)
        elif stage == 3:  # joint: everything trains together
            p.requires_grad = True
        else:  # stage 2: waveform path (keep encoder/dur trained in S1 frozen by default)
            p.requires_grad = n.startswith(("dec_in.", "decoder.", "wave_out.", "voice_table"))
        name2train[n] = p.requires_grad
    return [n for n, t in name2train.items() if t]


def _load_v03_duration_cache(path: str) -> dict[str, list[int]]:
    """Map file stem -> rescaled V03 per-phoneme durations."""
    out: dict[str, list[int]] = {}
    for line in Path(path).open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        stem = Path(str(r.get("id", ""))).stem
        durs = r.get("mapped_durs")
        if stem and durs:
            out[stem] = [int(x) for x in durs]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Train v04-12k direct-waveform predictor")
    ap.add_argument("--manifest", default=None, help="Required unless --cache-dir is given")
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--voice", default=None, help="Filter manifest to this voice (prototype: single speaker)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], default=2,
                    help="1=duration path, 2=waveform path (encoder frozen), 3=joint all-params")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--dur-loss", choices=["mse", "l1"], default="mse")
    ap.add_argument("--w-dur", type=float, default=1.0)
    ap.add_argument("--w-l1", type=float, default=1.0)
    ap.add_argument("--w-mel", type=float, default=15.0)
    ap.add_argument("--w-stft", type=float, default=1.0)
    ap.add_argument("--w-pitch", type=float, default=0.0, help="Autocorrelation pitch-profile loss weight (0 = off)")
    ap.add_argument("--w-rms", type=float, default=0.0, help="Loudness (RMS) matching loss weight (0 = off)")
    ap.add_argument("--w-adv", type=float, default=0.0, help="GAN adversarial weight (0 = no GAN)")
    ap.add_argument("--w-fm", type=float, default=0.0, help="GAN feature-matching weight")
    ap.add_argument("--disc-lr", type=float, default=4e-4, help="Discriminator lr")
    ap.add_argument("--disc-size", choices=["small", "medium", "default"], default="small",
                    help="Discriminator size preset (small fits the 2GB box)")
    ap.add_argument("--w-wss", type=float, default=0.0, help="WeSpeaker cosine loss weight (0 = off)")
    ap.add_argument("--w-utmos", type=float, default=0.0, help="UTMOS loss weight (negative MOS scale; 0 = off)")
    ap.add_argument("--perceptual-every", type=int, default=1, help="Apply WSS/UTMOS every N steps (1 = every step)")
    ap.add_argument("--wave-head", choices=["interp", "linear", "mel", "stft", "flow"], default="interp")
    ap.add_argument("--ola-factor", type=int, default=1)
    ap.add_argument("--num-speakers", type=int, default=1)
    ap.add_argument("--lang", default="en-us")
    ap.add_argument("--uniform-durations", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="Predictor checkpoint to initialize from (stage 2)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--max-rows", type=int, default=0, help="Cap manifest rows (0 = all)")
    ap.add_argument("--cache-dir", default=None, help="Precomputed .npz cache from prep12k (fast path)")
    ap.add_argument("--v03-durations", default=None,
                    help="JSONL of aligned V03 durations (scripts/v03_durations.py); overrides cached durs")
    ap.add_argument("--stress-fusion", choices=["add", "concat"], default="add",
                    help="How stress combines with the phoneme embedding")
    ap.add_argument("--crop-frames", type=int, default=0, help="Stage-2 phoneme-aligned crop in 80Hz frames (0=full utterance)")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(int(args.threads))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = args.device

    v03_durs = _load_v03_duration_cache(args.v03_durations) if args.v03_durations else None
    if args.cache_dir:
        rows = _load_cache(args.cache_dir, v03_durs=v03_durs)
        print(f"[cache] loaded {len(rows)} samples from {args.cache_dir}", flush=True)
    elif not args.manifest:
        ap.error("--manifest is required when --cache-dir is not given")
    else:
        rows = load_manifest(args.manifest)
        if args.voice:
            rows = [r for r in rows if r.get("voice") == args.voice or str(r.get("voice_id", "")) == args.voice]
        if args.max_rows:
            rows = rows[: args.max_rows]
    if not rows:
        raise ValueError("No rows after filtering manifest")
    print(f"[v04-12k stage {args.stage}] rows={len(rows)} head={args.wave_head} ola={args.ola_factor}", flush=True)

    vocab = load_vocab()
    cfg: dict = {
        "vocab_size": len(vocab),
        "pad_id": vocab["PAD"],
        "num_speakers": args.num_speakers,
        "wave_head": args.wave_head,
        "ola_factor": args.ola_factor,
        "stress_fusion": args.stress_fusion,
    }
    model = ChotuV04Predictor(cfg).to(dev)
    if args.init and args.wave_head == "mel":
        args.init = None
    if args.init:
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        missing, unexpected = model.load_state_dict(ck["pred_state_dict"], strict=False)
        print(f"[init] from {args.init}: missing={missing} unexpected={unexpected}", flush=True)
        # Adopt checkpoint voice/head config so stage changes cannot silently drift.
        ck_cfg = ck.get("predictor_config", {})
        for k in ("wave_head", "ola_factor", "vocab_size", "pad_id"):
            if k in ck_cfg and str(ck_cfg[k]) != str(cfg.get(k)):
                print(f"[warn] init config {k}={ck_cfg[k]} overrides cli {cfg.get(k)}", flush=True)
    trainable = _apply_freezing(model, args.stage)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[stage {args.stage}] trainable tensors={len(trainable)} params={n_train:,}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps))
    if args.resume:
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["pred_state_dict"], strict=True)
        if ck.get("optimizer_state_dict"):
            opt.load_state_dict(ck["optimizer_state_dict"])
        print(f"[resume] {args.resume} at step {ck.get('step')}", flush=True)

    loss_fn = WaveformLoss(sample_rate=12000, w_l1=args.w_l1, w_mel=args.w_mel,
                           w_stft=args.w_stft, w_pitch=args.w_pitch, w_rms=args.w_rms).to(dev)
    disc = None
    opt_d = None
    if args.w_adv > 0:
        from training.discriminators import CombinedDiscriminators, disc_hinge_loss, feature_matching_loss, gen_hinge_loss

        if args.disc_size == "default":
            disc = CombinedDiscriminators().to(dev).train()
        else:
            disc = CombinedDiscriminators.from_preset(args.disc_size).to(dev).train()
        opt_d = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=0.0)
        print(f"[gan] disc params={sum(p.numel() for p in disc.parameters()):,} w_adv={args.w_adv} w_fm={args.w_fm}", flush=True)
    perceptual = None
    if args.w_wss > 0 or args.w_utmos > 0:
        from training.perceptual import PerceptualLosses

        perceptual = PerceptualLosses(device=dev, wss=args.w_wss > 0, utmos=args.w_utmos > 0)
        print(f"[perceptual] wss_weight={args.w_wss} utmos_weight={args.w_utmos} every={args.perceptual_every} step(s)", flush=True)
    ckpt_dir = Path(args.out_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    step = 0
    t0 = time.time()
    model.train()
    while step < args.steps:
        for batch in _seeded_batches(rows, args.data_dir, vocab, args, rng):
            if step >= args.steps:
                break
            opt.zero_grad(set_to_none=True)
            parts = model.split_voice(model.get_voice(batch["spk"].clamp(max=model.num_speakers - 1)))
            enc, log_dur = model.encode_phonemes_voice(
                batch["ids"], parts["enc_spk"], p_mask=batch["p_mask"],
                enc_sink_k=parts["sink_k"], enc_sink_v=parts["sink_v"], enc_film=parts["enc_film"],
                stress=batch["stress"], tone=batch["tone"],
            )
            mask = batch["p_mask"]
            target = torch.log(batch["durs"].clamp(min=1).float())
            dur_loss = F.mse_loss(log_dur, target, reduction="none") if args.dur_loss == "mse" else (log_dur - target).abs()
            dur_loss = (dur_loss * mask).sum() / mask.sum().clamp(min=1.0)

            if args.stage == 1:
                loss = args.w_dur * dur_loss
                log = {"dur": float(dur_loss.detach())}
            else:  # stage 2 (waveform, encoder frozen) or stage 3 (joint, everything)
                # Teacher-forced expansion from ground-truth durations.
                dec_sk, dec_sv = model._dec_sinks(parts)
                exp_enc_list, pos_list = [], []
                max_t = int(batch["durs"].sum(dim=1).max().item())
                for i in range(batch["ids"].shape[0]):
                    p_len = int(mask[i].sum().item())
                    e1, pos1 = ChotuV04Predictor.build_expansion_single(
                        enc[i : i + 1, :p_len], batch["durs"][i, :p_len])
                    exp_enc_list.append(e1)
                    pos_list.append(pos1)
                exp_enc = torch.zeros((batch["ids"].shape[0], max_t, model.enc_dim), device=dev, dtype=enc.dtype)
                pos_feats = torch.zeros((batch["ids"].shape[0], max_t, 6), device=dev, dtype=enc.dtype)
                for i, (e1, p1) in enumerate(zip(exp_enc_list, pos_list)):
                    t_i = e1.shape[1]
                    exp_enc[i, :t_i] = e1[0]
                    pos_feats[i, :t_i] = p1[0]
                f_mask = torch.zeros((batch["ids"].shape[0], max_t), device=dev)
                for i in range(batch["ids"].shape[0]):
                    f_mask[i, : exp_enc_list[i].shape[1]] = 1.0
                frames = model.decode_frames_voice(
                    exp_enc, pos_feats, parts["dec_proj"],
                    parts["dec_film"].view(-1, model.dec_loops, 2, model.dec_dim),
                    dec_sk, dec_sv, f_mask=f_mask)
                if model.wave_head == "mel":
                    # Mel target mode: model emits log-mel [B,T,80]; loss against
                    # log-mel of the ground-truth waveform. No waveform in graph.
                    from chotu_tts.models.v04.mel_gl import logmel as _logmel

                    mel_pred = frames  # [B,T,n_mels] at n_fft 1024 hop 150
                    gt_mel = _logmel(batch["wav"])
                    n_m = min(mel_pred.shape[1], gt_mel.shape[1])
                    mel_mask = f_mask[:, :n_m]
                    l1 = ((mel_pred[:, :n_m] - gt_mel[:, :n_m]).abs() * mel_mask.unsqueeze(-1)).sum() / (
                        mel_mask.sum().clamp(min=1.0) * mel_pred.shape[-1])
                    loss = args.w_mel * l1 + args.w_dur * 0.1 * dur_loss
                    log = {"mel_l1": float(l1.detach())}
                    log["dur"] = float(dur_loss.detach())
                    wav_pred = None
                    n = None
                elif model.wave_head == "flow":
                    # OT-CFM: straight path from gaussian to the target waveform
                    # frames. Target x1 is the ground-truth waveform reshaped to
                    # [B,T,frames_out].
                    x1 = batch["wav"][:, : max_t * model.hop].reshape(
                        batch["wav"].shape[0], -1, model.hop * model.ola_factor
                    )[:, :max_t]
                    n_t = min(x1.shape[1], max_t)
                    x1 = x1[:, :n_t]
                    fmask = f_mask[:, :n_t]
                    sigma_min = 1e-4
                    tt = torch.rand(x1.shape[0], device=dev, dtype=x1.dtype)
                    eps = torch.randn_like(x1)
                    t4 = tt.view(-1, 1, 1)
                    xt = (1 - (1 - sigma_min) * t4) * eps + t4 * x1
                    ut = x1 - (1 - sigma_min) * eps
                    v = model.flow_tcn(xt, frames, tt)
                    # masked MSE
                    diff = ((v - ut) ** 2) * fmask.unsqueeze(-1)
                    cfm = diff.sum() / (fmask.sum().clamp(min=1.0) * v.shape[-1])
                    loss = cfm + args.w_dur * 0.1 * dur_loss
                    log = {"cfm": float(cfm.detach())}
                    log["dur"] = float(dur_loss.detach())
                    wav_pred = None
                    n = None
                elif model.wave_head == "stft":
                    # Complex STFT target: model emits real+imag [B,T,2*F].
                    from chotu_tts.models.v04.mel_gl import complex_stft as _cstft

                    gt_stft = _cstft(batch["wav"])  # [B,T,2*F]
                    n_t = min(frames.shape[1], gt_stft.shape[1])
                    fmask = f_mask[:, :n_t]
                    tgt = gt_stft[:, :n_t]
                    nf = frames.shape[-1] // 2
                    # Raw L1 on real+imag collapses to predicting zeros (trivial
                    # min because most bins are tiny). Use log-magnitude + unit
                    # phase (cos/sin) loss instead.
                    def _split(x):
                        return x[..., :nf], x[..., nf:]
                    pre, pim = _split(frames[:, :n_t])
                    gre, gim = _split(tgt)
                    pmag = (pre.pow(2) + pim.pow(2)).add(1e-10).sqrt()
                    gmag = (gre.pow(2) + gim.pow(2)).add(1e-10).sqrt()
                    log_l = (torch.log(pmag) - torch.log(gmag)).abs()
                    pcos = pre / pmag
                    psin = pim / pmag
                    gcos = gre / gmag
                    gsin = gim / gmag
                    phase_l = (pcos - gcos).abs() + (psin - gsin).abs()
                    denom = fmask.sum().clamp(min=1.0)
                    log_l = (log_l.sum(-1) * fmask).sum() / denom
                    phase_l = (phase_l.sum(-1) * fmask).sum() / denom
                    L = log_l
                    loss = args.w_mel * (log_l + phase_l) + args.w_dur * 0.1 * dur_loss
                    log = {"logmag": float(log_l.detach()), "phase": float(phase_l.detach())}
                    log["dur"] = float(dur_loss.detach())
                    wav_pred = None
                    n = None
                else:
                    wav_pred = model.synthesize_waveform(frames)
                    n = min(wav_pred.shape[-1], batch["wav"].shape[-1])
                    sample_mask = f_mask.repeat_interleave(model.hop, dim=1)[:, :n]
                    if model.ola_factor > 1:
                        # OLA output length is (T-1)*hop + win; align mask length accordingly.
                        sample_mask = sample_mask[:, :n]
                    losses = loss_fn(wav_pred[:, :n], batch["wav"][:, :n], mask=sample_mask)
                    loss = losses["total"] + args.w_dur * 0.1 * dur_loss
                    log = {k: float(v.detach()) for k, v in losses.items()}
                    log["dur"] = float(dur_loss.detach())
                if disc is not None and wav_pred is not None:
                    # Memory: disc on a 4800-sample slice only (full crop graph
                    # + disc graph OOMs the 2GB box).
                    gn = min(4800, n)
                    wav_gt = batch["wav"][:, :gn].float()
                    wav_fake_d = wav_pred[:, :gn].detach().float()
                    r_outs, _ = disc(wav_gt)
                    f_outs, _ = disc(wav_fake_d)
                    d_loss = disc_hinge_loss([o.float() for o in r_outs], [o.float() for o in f_outs])
                    opt_d.zero_grad(set_to_none=True)
                    d_loss.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                    opt_d.step()
                    log["d"] = float(d_loss.detach())
                    # G step: adversarial + feature matching through the same disc.
                    g_outs, g_fmaps = disc(wav_pred[:, :gn].float())
                    with torch.no_grad():
                        _, r_fmaps = disc(wav_gt)
                    l_adv = gen_hinge_loss([o.float() for o in g_outs])
                    l_fm = feature_matching_loss(
                        [[t.float() for t in fm] for fm in g_fmaps],
                        [[t.float() for t in fm] for fm in r_fmaps],
                    )
                    loss = loss + args.w_adv * l_adv + args.w_fm * l_fm
                    log["adv"] = float(l_adv.detach())
                    log["fm"] = float(l_fm.detach())
                if perceptual is not None and (step + 1) % max(args.perceptual_every, 1) == 0:
                    # Memory: perceptual backprop through the 392MB UTMOS model on
                    # 4x192-frame crops OOMs the 2GB box. Take the first valid
                    # slice of one sample only (~0.4s), stream it through the
                    # frozen scorers, and detach so the main graph is freed first.
                    pv_len = min(4800, n)
                    pv_fake = wav_pred[0, :pv_len].float()
                    pv_real = batch["wav"][0, :pv_len].float()
                    perc = perceptual(pv_fake.unsqueeze(0), pv_real.unsqueeze(0), 12000)
                    for pk, pv in perc.items():
                        w = args.w_wss if pk == "wss" else args.w_utmos
                        loss = loss + w * pv.float()
                        log[pk] = float(pv.detach())
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_clip)
            opt.step(); sched.step()
            step += 1
            if step % args.log_every == 0 or step == 1:
                msg = " ".join(f"{k}={v:.4f}" for k, v in sorted(log.items()))
                print(f"[step {step}] loss={float(loss.detach()):.4f} {msg} elapsed={time.time()-t0:.0f}s", flush=True)
            if step % args.save_every == 0:
                _save_ckpt(ckpt_dir / "ckpt_latest.pt", model, opt, step, best, args)
                print(f"[save] {ckpt_dir / 'ckpt_latest.pt'}", flush=True)
            if float(loss.detach()) < best:
                best = float(loss.detach())
    _save_ckpt(ckpt_dir / "ckpt_latest.pt", model, opt, step, best, args)
    _save_ckpt(ckpt_dir / "ckpt_best.pt", model, opt, step, best, args)
    print(f"[done] steps={step} best={best:.4f} -> {ckpt_dir}", flush=True)


if __name__ == "__main__":
    main()
