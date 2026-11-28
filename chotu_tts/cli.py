"""Command-line interface for Chotu-TTS (`chotu-tts`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _fmt(vals: list[str]) -> str:
        return " | ".join(v.ljust(widths[i]) for i, v in enumerate(vals))

    sep = "-+-".join("-" * w for w in widths)
    lines = [_fmt(headers), sep]
    lines.extend(_fmt(r) for r in rows)
    return "\n".join(lines)


def _cmd_models(_args: argparse.Namespace) -> int:
    from chotu_tts.models.registry import MODEL_SPECS

    headers = ["Version", "Params", "INT8 Size", "Voice Dim", "SR", "HF Repo"]
    rows: list[list[str]] = []
    for ver, spec in MODEL_SPECS.items():
        params = getattr(spec, "params", None) or getattr(spec, "num_params", None) or "-"
        if isinstance(params, int):
            params_str = f"{params / 1e6:.2f}M" if params >= 1_000_000 else f"{params / 1e3:.0f}K"
        else:
            params_str = str(params)

        size_mb = (
            getattr(spec, "int8_mb", None)
            or getattr(spec, "onnx_int8_mb", None)
            or getattr(spec, "size_mb", None)
        )
        size_str = f"{size_mb:.2f} MB" if isinstance(size_mb, (int, float)) else str(size_mb or "-")

        vdim = getattr(spec, "voice_dim", getattr(spec, "speaker_dim", "-"))
        sr = getattr(spec, "sample_rate", 24000)
        repo = getattr(spec, "hf_repo", getattr(spec, "repo_id", f"KingNish/Chotu-TTS-{ver}"))
        rows.append([str(ver), params_str, size_str, str(vdim), str(sr), str(repo)])

    print(_format_table(headers, rows))
    return 0


def _cmd_speak(args: argparse.Namespace) -> int:
    from chotu_tts.infer.engine import ChotuTTS

    voice_arg = args.voice
    voice_path = None
    voice_name = None
    if voice_arg:
        p = Path(voice_arg).expanduser()
        if p.exists() and p.is_file():
            voice_path = p
        else:
            voice_name = voice_arg

    tts = ChotuTTS(
        version=args.version,
        quant=args.quant,
        model_path=args.model_path,
    )
    audio, sr = tts.speak(
        args.text,
        voice=voice_name,
        voice_path=voice_path,
        speed=args.speed,
    )
    out = tts.save_wav(args.out, audio, sr=sr)
    stats = tts.synthesizer.last_stats
    print(
        f"Saved {out} ({stats.audio_sec:.2f}s @ {sr} Hz | "
        f"TTFA {stats.ttfa_ms:.1f} ms | {stats.rtfx:.1f}x RT)"
    )
    return 0


def _cmd_clone(args: argparse.Namespace) -> int:
    from chotu_tts.infer.clone import clone_voice

    emb = clone_voice(
        audio_path=args.audio,
        output_bin=args.out,
        wespeaker_onnx=args.wespeaker_onnx,
    )
    print(
        f"Extracted {emb.shape[0]}-d L2-normalized voice embedding -> {args.out} "
        f"({emb.nbytes} bytes)"
    )
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    from chotu_tts.export import export_version

    kwargs: dict[str, Any] = {
        "version": args.version,
        "ckpt_path": args.ckpt,
        "out_dir": args.out,
    }
    try:
        result = export_version(**kwargs)
    except TypeError:
        result = export_version(args.version, args.ckpt, args.out)
    print(f"Exported {args.version} -> {result or args.out}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from chotu_tts.infer.engine import ChotuTTS

    tts = ChotuTTS(
        version=args.version,
        quant=args.quant,
        model_path=args.model_path,
    )
    res = tts.benchmark(
        text=args.text,
        runs=args.runs,
        voice=args.voice,
        speed=args.speed,
    )
    print(
        f"Chotu-TTS {args.version} ({args.quant}) | runs={int(res['runs'])} | "
        f"audio={res['audio_sec']:.2f}s | "
        f"TTFA={res['ttfa_ms_mean']:.1f} ms (min {res['ttfa_ms_min']:.1f} ms) | "
        f"total={res['total_ms_mean']:.1f} ms | "
        f"RTF={res['rtf_mean']:.4f} ({res['rtfx_mean']:.1f}x RT)"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chotu-tts",
        description="Chotu-TTS: sub-2 MB streaming neural TTS CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # models
    p_models = sub.add_parser("models", help="List Chotu-TTS v0.1..v0.5 model specs.")
    p_models.set_defaults(func=_cmd_models)

    # speak
    p_speak = sub.add_parser("speak", help="Synthesize speech to a 24 kHz WAV file.")
    p_speak.add_argument("text", help="Input text to synthesize.")
    p_speak.add_argument("-v", "--version", default="v0.5", help="Model version (v0.1..v0.5).")
    p_speak.add_argument("--voice", default=None, help="Preset voice name or local .bin/.npy path.")
    p_speak.add_argument("-o", "--out", default="out.wav", help="Output WAV path.")
    p_speak.add_argument(
        "--quant",
        default="int8_all",
        choices=("int8_all", "int8_mm", "fp32"),
        help="ONNX quantization variant.",
    )
    p_speak.add_argument("--speed", type=float, default=1.0, help="Speaking rate multiplier.")
    p_speak.add_argument("--model-path", default=None, help="Optional local ONNX path override.")
    p_speak.set_defaults(func=_cmd_speak)

    # clone
    p_clone = sub.add_parser("clone", help="Extract a 256-d WeSpeaker voice .bin from a reference WAV.")
    p_clone.add_argument("audio", help="Input reference WAV file.")
    p_clone.add_argument("-o", "--out", default="voice.bin", help="Output .bin path.")
    p_clone.add_argument("--wespeaker-onnx", default=None, help="Optional local WeSpeaker ONNX path.")
    p_clone.set_defaults(func=_cmd_clone)

    # export
    p_export = sub.add_parser("export", help="Export a PyTorch checkpoint to streaming ONNX.")
    p_export.add_argument("-v", "--version", default="v0.5", help="Model version (v0.1..v0.5).")
    p_export.add_argument("--ckpt", required=True, help="Input PyTorch checkpoint (.pt).")
    p_export.add_argument("--out", default="./onnx_out", help="Output directory for ONNX artifacts.")
    p_export.set_defaults(func=_cmd_export)

    # bench
    p_bench = sub.add_parser("bench", help="Benchmark streaming TTFA and RTF.")
    p_bench.add_argument("-v", "--version", default="v0.5", help="Model version (v0.1..v0.5).")
    p_bench.add_argument("--runs", type=int, default=5, help="Number of timed benchmark runs.")
    p_bench.add_argument(
        "--quant",
        default="int8_all",
        choices=("int8_all", "int8_mm", "fp32"),
        help="ONNX quantization variant.",
    )
    p_bench.add_argument("--voice", default=None, help="Preset voice name or local .bin path.")
    p_bench.add_argument("--speed", type=float, default=1.0, help="Speaking rate multiplier.")
    p_bench.add_argument(
        "--text",
        default="Hi, I am Chotu, a tiny streaming text to speech model running locally on CPU.",
        help="Benchmark sentence.",
    )
    p_bench.add_argument("--model-path", default=None, help="Optional local ONNX path override.")
    p_bench.set_defaults(func=_cmd_bench)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
