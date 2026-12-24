"""Stream google/fleurs one language at a time on Colab T4 and emit labels.jsonl.

Usage::

    python scripts/colab_prep_fleurs.py \
        --manifest data/fleurs_uccharan_manifest.json \
        --out-dir /content/fleurs_prep \
        --max-min-per-lang 30 --langs en-us,hi --split train --dev-every 10
"""

from __future__ import annotations

import argparse
import importlib
import io
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

from chotu_tts.models.v04_ipa.prosody import split_prosody

# eSpeak-ng uses regional codes for some languages where uccharan uses bare codes.
ESPEAK_LANG_ALIASES: dict[str, str] = {
    "fr": "fr-fr",
}


def _require_deps(source: str = "hub") -> tuple[Any, Any, Any, Any]:
    """Import optional runtime deps with a clear install message."""
    required = {
        "numpy": "numpy",
        "phonemizer": "phonemizer",
        "soundfile": "soundfile",
    }
    if source == "tar":
        required["huggingface_hub"] = "huggingface_hub"
    else:
        required["datasets"] = "datasets"
    loaded: dict[str, Any] = {}
    missing: list[str] = []
    for mod_name, pkg_name in required.items():
        try:
            loaded[mod_name] = importlib.import_module(mod_name)
        except ImportError:
            missing.append(pkg_name)
    if missing:
        raise SystemExit(
            f"Missing required dependencies: {', '.join(missing)}. "
            "Install with: pip install datasets soundfile phonemizer espeakng-loader numpy huggingface_hub"
        )
    return (
        loaded.get("datasets"),
        loaded["numpy"],
        loaded["phonemizer"],
        loaded["soundfile"],
    )


def _wire_espeakng_loader() -> None:
    """Point phonemizer's eSpeak wrapper at bundled espeakng-loader if available."""
    try:
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        if hasattr(EspeakWrapper, "set_data_path"):
            EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    except ImportError:
        pass


def _make_phonemizer(uccharan_code: str, phonemizer_mod: Any) -> Callable[[str], str]:
    """Return a fast single-utterance phonemizer for ``uccharan_code``.

    Applies eSpeak aliases (e.g. ``fr`` -> ``fr-fr``) and falls back to
    ``uccharan.phonemize`` when eSpeak lacks a voice (e.g. ``tl``).
    """
    espeak_lang = ESPEAK_LANG_ALIASES.get(uccharan_code, uccharan_code)

    backend_mod = getattr(phonemizer_mod, "backend", None)
    espeak_cls = getattr(backend_mod, "EspeakBackend", None)
    if espeak_cls is None and getattr(phonemizer_mod, "__name__", None) == "phonemizer":
        try:
            from phonemizer.backend import EspeakBackend as espeak_cls
        except ImportError:
            espeak_cls = None
    if espeak_cls is not None:
        try:
            supported = espeak_cls.supported_languages()
        except Exception:
            supported = None
        if supported is not None and espeak_lang not in supported:
            try:
                import uccharan

                return lambda text: uccharan.phonemize(text, lang=uccharan_code)
            except ImportError as exc:
                raise RuntimeError(
                    f"eSpeak does not support {uccharan_code!r} (alias {espeak_lang!r}) "
                    "and uccharan is not importable for fallback."
                ) from exc
        backend = espeak_cls(language=espeak_lang)
        return lambda text: backend.phonemize([text], strip=True)[0]

    return lambda text: phonemizer_mod.phonemize(
        text,
        language=espeak_lang,
        backend="espeak",
        strip=True,
    )


def _resample_mono(np: Any, wav: Any, src_sr: int, target_sr: int) -> Any:
    """Convert to mono float32 and resample to target_sr."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 2:
        axis = 0 if arr.shape[0] < arr.shape[1] else 1
        arr = arr.mean(axis=axis)
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1).mean(axis=1)
    if src_sr == target_sr or arr.size == 0:
        return arr
    n_out = max(1, int(round(arr.shape[0] * (target_sr / float(src_sr)))))
    x_old = np.linspace(0.0, 1.0, num=arr.shape[0], endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, arr).astype(np.float32)


def _iter_hub_samples(
    *,
    fleurs_config: str,
    split: str,
    sample_rate: int,
    datasets_mod: Any,
    sf_mod: Any,
):
    """Stream FLEURS through `datasets` (decoding audio with soundfile)."""
    ds = datasets_mod.load_dataset(
        "google/fleurs",
        fleurs_config,
        split=split,
        streaming=True,
    )
    # Decode audio ourselves with soundfile: newer `datasets` versions route
    # audio decoding through torchcodec, which is a heavy optional dependency.
    try:
        ds = ds.cast_column("audio", datasets_mod.Audio(decode=False))
    except Exception:
        pass
    for idx, sample in enumerate(ds):
        text = (sample.get("transcription") or sample.get("raw_transcription") or "").strip()
        audio = sample.get("audio") or {}
        raw_arr = audio.get("array")
        src_sr = int(audio.get("sampling_rate", sample_rate))
        if raw_arr is None and audio.get("bytes") is not None:
            raw_arr, src_sr = sf_mod.read(io.BytesIO(audio["bytes"]), dtype="float32")
        yield idx, text, raw_arr, src_sr


def _iter_tar_samples(
    *,
    fleurs_config: str,
    split: str,
    sf_mod: Any,
):
    """Stream a downloaded FLEURS tar.gz member by member (low-RAM path).

    `datasets` keeps the decompressed tar stream in memory (~1.7 GB per
    language), which OOMs on small CPU hosts. `tarfile` in streaming mode only
    holds one member at a time.
    """
    import tarfile

    from huggingface_hub import hf_hub_download

    tsv_split = "dev" if split in ("dev", "validation") else split
    tsv_path = hf_hub_download(
        "google/fleurs", f"data/{fleurs_config}/{tsv_split}.tsv", repo_type="dataset"
    )
    tar_path = hf_hub_download(
        "google/fleurs", f"data/{fleurs_config}/audio/{tsv_split}.tar.gz", repo_type="dataset"
    )
    transcripts: dict[str, str] = {}
    for line in Path(tsv_path).read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) >= 4 and fields[1]:
            transcripts[fields[1]] = (fields[3] or fields[2]).strip()
    with tarfile.open(tar_path, "r|gz") as tf:
        for idx, member in enumerate(tf):
            if not member.isfile() or not member.name.endswith(".wav"):
                continue
            text = transcripts.get(Path(member.name).name, "")
            if not text:
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            raw_arr, src_sr = sf_mod.read(io.BytesIO(fh.read()), dtype="float32")
            yield idx, text, raw_arr, src_sr


def _process_language(
    *,
    uccharan_code: str,
    fleurs_config: str,
    out_dir: Path,
    split: str,
    max_min_per_lang: float,
    sample_rate: int,
    dev_every: int,
    cleanup_wavs: bool,
    post_lang_hook: str | None,
    datasets_mod: Any,
    np_mod: Any,
    phonemizer_mod: Any,
    sf_mod: Any,
    source: str = "hub",
    skip_existing: bool = False,
) -> dict[str, Any]:
    if max_min_per_lang < 0 or sample_rate <= 0 or dev_every < 0:
        raise ValueError("max_min_per_lang and dev_every must be >= 0, and sample_rate > 0")

    lang_dir = out_dir / uccharan_code
    wav_dir = lang_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    labels_path = lang_dir / "labels.jsonl"

    if skip_existing and labels_path.exists():
        existing = [
            json.loads(line)
            for line in labels_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if existing and all(Path(r.get("wav", "")).exists() for r in existing):
            total = sum(
                Path(r["wav"]).stat().st_size / (2.0 * sample_rate) for r in existing
            )
            n_dev = sum(1 for r in existing if r.get("split") == "dev")
            print(f"[{uccharan_code}] reusing {len(existing)} rows from {labels_path}")
            return {
                "uccharan_code": uccharan_code,
                "fleurs_config": fleurs_config,
                "rows": len(existing),
                "train": len(existing) - n_dev,
                "dev": n_dev,
                "minutes": round(total / 60.0, 2),
                "labels": str(labels_path),
            }

    cap_sec = max_min_per_lang * 60.0
    total_sec = 0.0
    n_train = 0
    n_dev = 0

    phonemize_fn = _make_phonemizer(uccharan_code, phonemizer_mod)

    if source == "tar":
        samples = _iter_tar_samples(fleurs_config=fleurs_config, split=split, sf_mod=sf_mod)
    else:
        samples = _iter_hub_samples(
            fleurs_config=fleurs_config,
            split=split,
            sample_rate=sample_rate,
            datasets_mod=datasets_mod,
            sf_mod=sf_mod,
        )

    rows: list[str] = []
    for idx, text, raw_arr, src_sr in samples:
        if total_sec >= cap_sec:
            break
        if not text or raw_arr is None:
            continue

        try:
            ipa = phonemize_fn(text)
        except Exception as exc:
            print(f"[{uccharan_code}] phonemize failed on idx={idx}: {exc}")
            continue
        if not ipa or not ipa.strip():
            continue
        base_ipa, stress_ids, tone_ids = split_prosody(ipa)
        if not base_ipa.strip():
            continue

        wav = _resample_mono(np_mod, raw_arr, src_sr, sample_rate)
        if wav.size == 0:
            continue
        dur = wav.shape[0] / float(sample_rate)

        item_split = "dev" if dev_every > 0 and len(rows) % dev_every == 0 else "train"
        wav_path = wav_dir / f"{uccharan_code}_{idx:06d}.wav"
        sf_mod.write(str(wav_path), wav, sample_rate, subtype="PCM_16")

        row = {
            "id": f"{uccharan_code}_{idx:06d}",
            "lang": uccharan_code,
            "text": text,
            "wav": str(wav_path.resolve()),
            "ipa": ipa,
            "base_ipa": base_ipa,
            "stress_ids": stress_ids,
            "tone_ids": tone_ids,
            "split": item_split,
        }
        rows.append(json.dumps(row, ensure_ascii=False))
        total_sec += dur
        if item_split == "dev":
            n_dev += 1
        else:
            n_train += 1

    labels_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")

    if post_lang_hook:
        cmd = post_lang_hook.format(
            lang=uccharan_code,
            lang_dir=str(lang_dir),
            labels=str(labels_path),
        )
        subprocess.run(cmd, shell=True, check=True)

    if cleanup_wavs and wav_dir.exists():
        shutil.rmtree(wav_dir)

    return {
        "uccharan_code": uccharan_code,
        "fleurs_config": fleurs_config,
        "rows": len(rows),
        "train": n_train,
        "dev": n_dev,
        "minutes": round(total_sec / 60.0, 2),
        "labels": str(labels_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream google/fleurs into per-lang labels.jsonl.")
    ap.add_argument("--manifest", default="data/fleurs_uccharan_manifest.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-min-per-lang", type=float, default=30.0)
    ap.add_argument("--sample-rate", type=int, default=24000)
    ap.add_argument("--langs", default=None, help="Optional comma-separated uccharan codes")
    ap.add_argument("--split", default="train")
    ap.add_argument("--dev-every", type=int, default=10)
    ap.add_argument(
        "--source",
        choices=["hub", "tar"],
        default="hub",
        help="hub: stream with `datasets`; tar: download the archive and stream members (low RAM).",
    )
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse a language's labels.jsonl when all referenced WAVs still exist.",
    )
    ap.add_argument(
        "--cleanup-wavs",
        action="store_true",
        help="Delete per-lang raw wavs/ directory after writing labels.jsonl (and optional hook).",
    )
    ap.add_argument(
        "--post-lang-hook",
        default=None,
        help="Optional shell command run per language ({lang}, {lang_dir}, {labels}).",
    )
    args = ap.parse_args()

    datasets_mod, np_mod, phonemizer_mod, sf_mod = _require_deps(args.source)
    _wire_espeakng_loader()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    entries: list[dict[str, str]] = manifest["supported"]
    if args.langs:
        wanted = {c.strip() for c in args.langs.split(",") if c.strip()}
        entries = [e for e in entries if e["uccharan_code"] in wanted]
        if not entries:
            raise SystemExit(f"No manifest entries matched --langs={args.langs!r}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for entry in entries:
        stats = _process_language(
            uccharan_code=entry["uccharan_code"],
            fleurs_config=entry["fleurs_config"],
            out_dir=out_dir,
            split=args.split,
            max_min_per_lang=args.max_min_per_lang,
            sample_rate=args.sample_rate,
            dev_every=args.dev_every,
            cleanup_wavs=args.cleanup_wavs,
            post_lang_hook=args.post_lang_hook,
            datasets_mod=datasets_mod,
            np_mod=np_mod,
            phonemizer_mod=phonemizer_mod,
            sf_mod=sf_mod,
            source=args.source,
            skip_existing=args.skip_existing,
        )
        print(
            f"[{stats['uccharan_code']} / {stats['fleurs_config']}] "
            f"{stats['rows']} rows (train={stats['train']}, dev={stats['dev']}), "
            f"{stats['minutes']:.2f} min -> {stats['labels']}"
        )


if __name__ == "__main__":
    main()
