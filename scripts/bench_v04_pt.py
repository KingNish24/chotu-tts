"""Generate samples and benchmark the PyTorch v0.4 predictor + vocoder.

Usage:
    python scripts/bench_v04_pt.py \
        --predictor-ckpt /root/chotu_tts_v04/runs/v04_predictor/checkpoints/ckpt_best.pt \
        --vocoder-ckpt /root/chotu_tts_v04/runs/v04_vocoder/checkpoints/voc_best.pt \
        --manifest /root/chotu_work_v04/feats_80hz/manifest_with_feats.jsonl \
        --out-dir /root/samples_v04_night --benchmark-rows 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from chotu_tts.inference.onnx_v04 import text_ipa_to_v04_inputs  # noqa: E402
from chotu_tts.models.v04_ipa.voice_layout import VoiceLayout  # noqa: E402
from chotu_tts.models.v04_ipa.vocoder import ChotuV04Vocoder  # noqa: E402
from chotu_tts.models.v04_ipa.predictor import ChotuV04Predictor  # noqa: E402
from training.eval import mel_similarity  # noqa: E402

ESPEAK_ALIASES = {"fr": "fr-fr"}

SAMPLES = [
    ("en-us", "Hello, this is Chotu speaking from the overnight model."),
    ("hi", "नमस्ते, मैं चोटू हूँ।"),
    ("es", "Hola, soy Chotu y estoy aprendiendo a hablar."),
    ("de", "Hallo, ich bin Chotu und lerne gerade sprechen."),
    ("fr", "Bonjour, je suis Chotu et j'apprends à parler."),
    ("ru", "Привет, я Чоту и учусь говорить."),
    ("ja", "こんにちは、チョトゥです。"),
    ("cmn", "你好，我是 Chotu。"),
]


def _wire_espeakng() -> None:
    try:
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        if hasattr(EspeakWrapper, "set_data_path"):
            EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    except ImportError:
        pass


def phonemize(text: str, lang: str) -> str:
    try:
        from phonemizer.backend import EspeakBackend

        backend = EspeakBackend(language=ESPEAK_ALIASES.get(lang, lang))
        ipa = backend.phonemize([text], strip=True)[0]
        if ipa.strip():
            return ipa
    except Exception:
        pass
    import uccharan

    return uccharan.phonemize(text, lang=lang)


def _clamp_voice(idx: int, num_speakers: int) -> int:
    """Speaker labels may contain one more cluster than the trained voice table."""
    return min(max(int(idx), 0), max(num_speakers - 1, 0))


def _peak_normalize(wav: torch.Tensor, target: float = 0.95) -> tuple[torch.Tensor, float]:
    peak = float(wav.abs().max())
    if peak <= 1e-8:
        return wav, peak
    return wav * (target / peak), peak


def lang_to_voice(labels_path: Path) -> dict[str, int]:
    mapping: dict[str, int] = {}
    if not labels_path.is_file():
        return mapping
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        lang = row.get("lang")
        if lang and lang not in mapping and row.get("spk_id") is not None:
            mapping[str(lang)] = int(row["spk_id"])
    return mapping


def load_models(pred_path: Path, voc_path: Path):
    pred_ck = torch.load(pred_path, map_location="cpu", weights_only=False)
    predictor = ChotuV04Predictor(pred_ck["model_config"])
    predictor.load_state_dict(pred_ck["model_state_dict"])
    predictor.eval()

    voc_ck = torch.load(voc_path, map_location="cpu", weights_only=False)
    vocoder = ChotuV04Vocoder(voc_ck["vocoder_config"])
    vocoder.load_state_dict(voc_ck["vocoder_state_dict"])
    vocoder.eval()

    layout = VoiceLayout.from_config(voc_ck.get("predictor_config") or {}, vocoder.config())
    voice_table = voc_ck["voice_table"].float()
    voc_film = layout.unpack(voice_table)["voc_film"].view(
        -1, len(vocoder.blocks), 2, vocoder.dim
    )
    return predictor, vocoder, voc_film


def synth(
    predictor: ChotuV04Predictor,
    vocoder: ChotuV04Vocoder,
    voc_film: torch.Tensor,
    ids: torch.Tensor,
    stress: torch.Tensor,
    tone: torch.Tensor,
    spk: torch.Tensor,
):
    with torch.inference_mode():
        t0 = time.perf_counter()
        durs, lf0, voi, mcep, bap, lat, energy = predictor.infer_single(
            ids, spk, stress=stress, tone=tone
        )
        t1 = time.perf_counter()
        wav = vocoder(
            lf0, voi, mcep, bap, lat, energy, voc_film[spk[0] : spk[0] + 1], mask=None
        )[0]
        t2 = time.perf_counter()
    return durs, lf0, voi, mcep, bap, lat, energy, wav, (t1 - t0), (t2 - t1)


def generate_long_samples(
    predictor: ChotuV04Predictor,
    vocoder: ChotuV04Vocoder,
    voc_film: torch.Tensor,
    voices: dict[str, int],
    labels_path: Path,
    vocab: str,
    out_dir: Path,
    max_utts: int = 3,
    max_seconds: float = 60.0,
) -> None:
    groups: dict[str, list[str]] = {}
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        lang, text = row.get("lang"), (row.get("text") or "").strip()
        if lang and text:
            groups.setdefault(str(lang), []).append(text)

    print(f"\n=== long samples ({len(groups)} languages) ===", flush=True)
    for i, (lang, texts) in enumerate(sorted(groups.items())):
        text = " ".join(texts[:max_utts])
        try:
            ipa = phonemize(text, lang)
        except Exception as exc:
            print(f"[skip] {lang}: phonemize failed: {exc}", flush=True)
            continue
        ids_np, stress_np, tone_np = text_ipa_to_v04_inputs(ipa, vocab)
        if ids_np.size == 0:
            print(f"[skip] {lang}: no phonemes", flush=True)
            continue
        ids = torch.from_numpy(ids_np)[None]
        stress = torch.from_numpy(stress_np)[None]
        tone = torch.from_numpy(tone_np)[None]
        spk_idx = _clamp_voice(
            voices.get(lang, i % max(predictor.num_speakers, 1)), predictor.num_speakers
        )
        spk = torch.tensor([spk_idx])
        *_, wav, t_pred, t_voc = synth(predictor, vocoder, voc_film, ids, stress, tone, spk)
        if max_seconds > 0 and len(wav) / 24000 > max_seconds:
            wav = wav[: int(max_seconds * 24000)]
        wav_n, peak = _peak_normalize(wav)
        path = out_dir / f"long_{i:02d}_{lang}_spk{int(spk[0]):03d}.wav"
        sf.write(str(path), wav_n.numpy(), 24000)
        print(
            f"[ok] {lang:>5} spk={int(spk[0]):3d} {len(wav) / 24000:6.2f}s "
            f"peak={peak:.4f} pred={t_pred:.3f}s voc={t_voc:.3f}s -> {path.name}",
            flush=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Sample and benchmark the v0.4 PyTorch models.")
    ap.add_argument(
        "--predictor-ckpt",
        default="/root/chotu_tts_v04/runs/v04_predictor/checkpoints/ckpt_best.pt",
    )
    ap.add_argument(
        "--vocoder-ckpt",
        default="/root/chotu_tts_v04/runs/v04_vocoder/checkpoints/voc_best.pt",
    )
    ap.add_argument("--labels", default="/root/chotu_work_v04/all_labels_spk.jsonl")
    ap.add_argument("--manifest", default="/root/chotu_work_v04/feats_80hz/manifest_with_feats.jsonl")
    ap.add_argument("--vocab", default="data/vocab_v04.json")
    ap.add_argument("--out-dir", default="samples_v04_night")
    ap.add_argument("--benchmark-rows", type=int, default=20)
    ap.add_argument("--long-samples", action="store_true", help="Generate one long sample per language")
    ap.add_argument("--long-utts", type=int, default=3, help="Utterances concatenated per long sample")
    ap.add_argument("--max-seconds", type=float, default=60.0, help="Trim long samples to this duration (0 = no trim)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    _wire_espeakng()

    predictor, vocoder, voc_film = load_models(
        Path(args.predictor_ckpt), Path(args.vocoder_ckpt)
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    voices = lang_to_voice(Path(args.labels))

    print(
        f"predictor_params={sum(p.numel() for p in predictor.parameters()):,} "
        f"vocoder_params={sum(p.numel() for p in vocoder.parameters()):,} "
        f"speakers={predictor.num_speakers}",
        flush=True,
    )

    # ---- samples ---------------------------------------------------------
    print("\n=== samples ===", flush=True)
    for i, (lang, text) in enumerate(SAMPLES):
        ipa = phonemize(text, lang)
        ids_np, stress_np, tone_np = text_ipa_to_v04_inputs(ipa, args.vocab)
        if ids_np.size == 0:
            print(f"[skip] {lang}: no phonemes")
            continue
        ids = torch.from_numpy(ids_np)[None]
        stress = torch.from_numpy(stress_np)[None]
        tone = torch.from_numpy(tone_np)[None]
        spk_idx = _clamp_voice(
            voices.get(lang, i % max(predictor.num_speakers, 1)), predictor.num_speakers
        )
        spk = torch.tensor([spk_idx])
        *_, wav, t_pred, t_voc = synth(predictor, vocoder, voc_film, ids, stress, tone, spk)
        wav_n, peak = _peak_normalize(wav)
        path = out_dir / f"{i:02d}_{lang}_spk{int(spk[0]):03d}.wav"
        sf.write(str(path), wav_n.numpy(), 24000)
        print(
            f"[ok] {lang} spk={int(spk[0])} {len(wav) / 24000:.2f}s peak={peak:.4f} "
            f"pred={t_pred:.3f}s voc={t_voc:.3f}s -> {path}",
            flush=True,
        )

    if args.long_samples:
        generate_long_samples(
            predictor,
            vocoder,
            voc_film,
            voices,
            Path(args.labels),
            args.vocab,
            out_dir,
            max_utts=args.long_utts,
            max_seconds=args.max_seconds,
        )

    # ---- benchmark / quality on manifest rows ----------------------------
    if args.benchmark_rows <= 0:
        return 0
    rows = [
        json.loads(line)
        for line in Path(args.manifest).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: args.benchmark_rows]
    if not rows:
        raise SystemExit(f"No rows in {args.manifest}")

    print(f"\n=== benchmark ({len(rows)} rows) ===", flush=True)
    records = []
    for i, row in enumerate(rows):
        with np.load(row["feat_path"]) as z:
            feats = {k: np.asarray(z[k]) for k in z.files}
        ids = torch.from_numpy(feats["ids"].astype(np.int64))[None]
        stress = torch.from_numpy(feats.get("stress", np.zeros_like(feats["ids"])).astype(np.int64))[None]
        tone = torch.from_numpy(feats.get("tone", np.zeros_like(feats["ids"])).astype(np.int64))[None]
        spk = torch.tensor(
            [
                _clamp_voice(
                    int(feats.get("spk_id", row.get("spk_id") or 0)),
                    predictor.num_speakers,
                )
            ]
        )

        durs, lf0, voi, mcep, bap, lat, energy, wav, t_pred, t_voc = synth(
            predictor, vocoder, voc_film, ids, stress, tone, spk
        )
        if i == 0:
            # First row warms up lazy allocations; do not count it.
            continue

        durs_gt = feats["durs"].astype(np.float64)
        durs_pred = durs.numpy().astype(np.float64)
        n = min(durs_gt.shape[0], durs_pred.shape[0])
        dur_mae = float(np.mean(np.abs(durs_pred[:n] - durs_gt[:n])))

        mcep_gt = feats["mcep"]
        t = min(mcep.shape[1], mcep_gt.shape[0])
        mcep_l1 = float(np.mean(np.abs(mcep[0, :t].numpy() - mcep_gt[:t])))

        lf0_gt = feats["log_f0"]
        voi_gt = feats["voicing"]
        t = min(lf0.shape[1], lf0_gt.shape[0], voi_gt.shape[0])
        voiced = voi_gt[:t] > 0.5
        f0_rmse = (
            float(np.sqrt(np.mean((lf0[0, :t].numpy()[voiced] - lf0_gt[:t][voiced]) ** 2)))
            if voiced.any()
            else float("nan")
        )

        gt_wav, gt_sr = sf.read(row["wav"], dtype="float32")
        mel_sim = float(
            mel_similarity(
                wav[None],
                torch.from_numpy(gt_wav).unsqueeze(0),
            )
        )
        audio_sec = len(wav) / 24000
        rec = {
            "dur_mae": dur_mae,
            "mcep_l1": mcep_l1,
            "f0_rmse": f0_rmse,
            "mel_sim": mel_sim,
            "audio_sec": audio_sec,
            "pred_sec": t_pred,
            "voc_sec": t_voc,
            "rtf": audio_sec / max(t_pred + t_voc, 1e-9),
        }
        records.append(rec)
        print(
            f"{row.get('lang', '?'):>5} dur_mae={dur_mae:6.3f} mcep_l1={mcep_l1:6.3f} "
            f"f0_rmse={f0_rmse:6.3f} mel_sim={mel_sim:6.3f} "
            f"pred={t_pred:5.3f}s voc={t_voc:5.3f}s rtf={rec['rtf']:5.1f}x",
            flush=True,
        )

    summary = {
        key: float(np.nanmean([r[key] for r in records]))
        for key in ("dur_mae", "mcep_l1", "f0_rmse", "mel_sim", "pred_sec", "voc_sec", "rtf")
    }
    summary["n_rows"] = len(records)
    summary["realtime_factor"] = summary["rtf"]
    print("\nSUMMARY:", json.dumps(summary, indent=2))
    (out_dir / "benchmark_v04_pt.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("wrote", out_dir / "benchmark_v04_pt.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
