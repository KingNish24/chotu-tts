"""Export Chotu-TTS v0.3 (.pt) to the compact .ctts v1 binary format + external voices.

Zero protobuf, zero dead DSP buffers (phi_fused, bap_mat, w_sqrt, noise, creak
are generated deterministically by the C++ engine at load time), zero voice_table
inside the model file.

Supports:
  - fp32: raw float32 weights
  - int8: per-row symmetric INT8 weights + FP32 row scales (2D+ linear/conv/emb)
          while tiny 1D biases, norms, loop_emb, sink_k/v stay FP32.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

from chotu_tts.models.v03 import ChotuV03Predictor, ChotuV03Vocoder

DEFAULT_CKPT = (
    Path.home()
    / ".cache/huggingface/hub/models--KingNish--Chotu-TTS-v0.3/snapshots/"
    "f3b54cf7c861d5bc3e5c64942873edb71480dba8/chotu_tts_v0_3.pt"
)
DEFAULT_VOCAB = DEFAULT_CKPT.parent / "vocab.json"
DEFAULT_OUT = Path("outputs/ctts")

# Names whose weights are quantized to per-row symmetric INT8 in int8 mode.
def _should_quant_int8(name: str, arr: np.ndarray) -> bool:
    if arr.ndim < 2 or arr.size < 256:
        return False
    # Keep tiny sink/loop embeddings, norms, biases, phoneme emb, dur_head & encoder FP32
    # for exact duration parity (len_diff == 0). Decoder + Vocoder carry 87%+ of weights.
    if any(k in name for k in ("sink_k", "sink_v", "loop_emb", "norm", "bias", "emb.weight", "dur_head", "pred.encoder.")):
        return False
    return True


def pack_ctts(
    out_path: Path,
    header_fields: dict,
    tensors: list[tuple[str, np.ndarray]],
    int8_mode: bool,
) -> dict:
    # 128-byte fixed header:
    # 4s magic, 25 uint32, 2 float32, 4 uint32 (voc_lookahead + 3 reserved) = 128 B
    hdr_bytes = struct.pack(
        "<4s25I2f4I",
        b"CTTS",
        1,  # version
        1 if int8_mode else 0,  # flags
        len(tensors),
        int(header_fields["vocab_size"]),
        int(header_fields["pad_id"]),
        int(header_fields["voice_dim"]),
        int(header_fields["enc_dim"]),
        int(header_fields["enc_heads"]),
        int(header_fields["enc_loops"]),
        int(header_fields["enc_sinks"]),
        int(header_fields["enc_window"]),
        int(header_fields["enc_lookahead"]),
        int(header_fields["dec_dim"]),
        int(header_fields["dec_heads"]),
        int(header_fields["dec_loops"]),
        int(header_fields["dec_sinks"]),
        int(header_fields["dec_window"]),
        int(header_fields["dec_lookahead"]),
        int(header_fields["film_hidden"]),
        int(header_fields["n_mcep"]),
        int(header_fields["n_bap"]),
        int(header_fields["n_latent"]),
        int(header_fields["voc_dim"]),
        int(header_fields["voc_mid_dim"]),
        int(header_fields["voc_head_mid"]),
        float(header_fields["silence_gate_thresh"]),
        float(header_fields["silence_gate_slope"]),
        int(header_fields["voc_lookahead"]),
        0, 0, 0,
    )
    assert len(hdr_bytes) == 128, f"Header size {len(hdr_bytes)} != 128"

    # Build directory entries + aligned payload.
    encoded: list[tuple[str, int, tuple[int, ...], bytes]] = []
    n_i8 = 0
    n_f16 = 0
    n_f32 = 0
    for name, arr in tensors:
        arr = np.ascontiguousarray(arr.astype(np.float32))
        if int8_mode and name == "voc.stem.0.weight" and arr.ndim == 3:
            # Unfold [O, I, K] -> [O, K*I] so C++ runs INT8 linear_tensor directly!
            arr = np.ascontiguousarray(arr.transpose(0, 2, 1).reshape(arr.shape[0], -1))
        if int8_mode and _should_quant_int8(name, arr):
            rows = int(arr.shape[0])
            flat = arr.reshape(rows, -1)
            max_abs = np.max(np.abs(flat), axis=1)
            scales = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
            q = np.clip(np.round(flat / scales[:, None]), -127, 127).astype(np.int8)
            blob = scales.tobytes() + q.tobytes()
            encoded.append((name, 1, tuple(int(d) for d in arr.shape), blob))
            n_i8 += 1
        elif int8_mode and arr.nbytes >= 64:
            # Pack non-INT8 weights >= 64 B as FP16 (dtype=2) to shrink below ONNX int8_all.
            f16 = np.ascontiguousarray(arr.astype(np.float16))
            encoded.append((name, 2, tuple(int(d) for d in arr.shape), f16.tobytes()))
            n_f16 += 1
        else:
            encoded.append((name, 0, tuple(int(d) for d in arr.shape), arr.tobytes()))
            n_f32 += 1

    # Compute directory size first so offsets are absolute.
    dir_size = 0
    for name, _dt, dims, _blob in encoded:
        name_b = name.encode("utf-8")
        dir_size += 4 + len(name_b) + 4 + 4 * len(dims) + 16

    cur = 128 + dir_size
    cur = (cur + 15) & ~15

    dir_buf = bytearray()
    data_buf = bytearray(cur - (128 + dir_size))
    for name, dt, dims, blob in encoded:
        name_b = name.encode("utf-8")
        dir_buf += struct.pack("<I", len(name_b))
        dir_buf += name_b
        dir_buf += struct.pack("<BBH", dt, len(dims), 0)
        for d in dims:
            dir_buf += struct.pack("<I", d)
        dir_buf += struct.pack("<QQ", cur, len(blob))
        data_buf += blob
        pad = ((len(blob) + 15) & ~15) - len(blob)
        if pad:
            data_buf += b"\x00" * pad
        cur += len(blob) + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(hdr_bytes)
        f.write(dir_buf)
        f.write(data_buf)

    return {
        "path": str(out_path),
        "tensors": len(encoded),
        "int8_tensors": n_i8,
        "fp16_tensors": n_f16,
        "fp32_tensors": n_f32,
        "bytes": out_path.stat().st_size,
        "kb": round(out_path.stat().st_size / 1024.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--enc-window", type=int, default=28, help="28 for total=32, 60 for total=64")
    ap.add_argument("--dec-window", type=int, default=58, help="58 for total=64, 122 for total=128")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    pred = ChotuV03Predictor(ck.get("predictor_config") or ck.get("model_config") or {}).eval()
    voc = ChotuV03Vocoder(ck.get("vocoder_config") or {}).eval()
    pred_sd = ck.get("pred_state_dict") or ck.get("model_state_dict")
    voc_sd = ck["vocoder_state_dict"]
    pred.load_state_dict(pred_sd, strict=True)
    voc.load_state_dict(voc_sd, strict=True)

    # Export external BAKED FP16 voices (separate from .ctts).
    # Each voice .bin stores: enc_spk[enc_dim] + dec_spk_bias[dec_dim] + dec_film[dloops*2*dec_dim] + voc_film[4*2*voc_dim]
    # as contiguous FP16 (4,992 B for v0.3), so dec_spk_proj, dec_film, voc_film are completely removed from .ctts!
    voices = list(ck.get("voices") or [f"voice_{i}" for i in range(pred.num_speakers)])
    voices_dir = args.out_dir / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    v_index = {}
    with torch.no_grad():
        for i, name in enumerate(voices):
            spk_t = torch.tensor([i], dtype=torch.long)
            enc_spk = pred.get_enc_spk(spk_t).squeeze(0)
            dec_spk = pred.get_dec_spk(spk_t)
            dec_spk_bias = pred.dec_spk_proj(dec_spk).squeeze(0)
            dec_film = pred._film_from_voice(dec_spk).reshape(-1)
            voc_film = voc._film(dec_spk).reshape(-1)
            baked = torch.cat([enc_spk, dec_spk_bias, dec_film, voc_film], dim=0).cpu().numpy().astype(np.float16)
            vp = voices_dir / f"{name}.bin"
            baked.tofile(str(vp))
            v_index[name] = {
                "id": i,
                "file": vp.name,
                "dtype": "fp16",
                "format": "baked_v1",
                "numel": int(baked.size),
                "bytes": vp.stat().st_size,
            }
    (voices_dir / "index.json").write_text(json.dumps(v_index, indent=2), encoding="utf-8")

    # Collect trainable weights ONLY (drop voice_table, drop FiLM/dec_spk_proj baked into voices,
    # drop deterministic DSP buffers).
    skip_pred = {
        "voice_table",
        "dec_spk_proj.weight", "dec_spk_proj.bias",
        "dec_film.0.weight", "dec_film.0.bias",
        "dec_film.2.weight", "dec_film.2.bias",
    }
    tensors: list[tuple[str, np.ndarray]] = []
    for k, t in pred.state_dict().items():
        if k in skip_pred:
            continue
        tensors.append((f"pred.{k}", t.detach().cpu().numpy()))

    skip_voc = {
        "w_sqrt", "win_n", "phi_fused", "bap_mat", "noise_re", "noise_im", "creak_re", "creak_im",
        "voc_film.0.weight", "voc_film.0.bias",
        "voc_film.2.weight", "voc_film.2.bias",
    }
    for k, t in voc.state_dict().items():
        if k in skip_voc:
            continue
        # Flatten Conv1d [O, I, K] -> keep as-is; C++ will handle stem [O, I*K] & dwconv [C, K].
        tensors.append((f"voc.{k}", t.detach().cpu().numpy()))

    hdr = {
        "vocab_size": pred.vocab_size,
        "pad_id": pred.pad_id,
        "voice_dim": pred.voice_dim,
        "enc_dim": pred.enc_dim,
        "enc_heads": pred.enc_heads,
        "enc_loops": pred.enc_loops,
        "enc_sinks": pred.enc_sinks,
        "enc_window": args.enc_window,
        "enc_lookahead": pred.enc_lookahead,
        "dec_dim": pred.dec_dim,
        "dec_heads": pred.dec_heads,
        "dec_loops": pred.dec_loops,
        "dec_sinks": pred.dec_sinks,
        "dec_window": args.dec_window,
        "dec_lookahead": pred.dec_lookahead,
        "film_hidden": pred.film_hidden,
        "n_mcep": pred.n_mcep,
        "n_bap": pred.n_bap,
        "n_latent": pred.n_latent,
        "voc_dim": voc.dim,
        "voc_mid_dim": voc.mid_dim,
        "voc_head_mid": voc.head_mid,
        "silence_gate_thresh": voc.silence_gate_thresh,
        "silence_gate_slope": voc.silence_gate_slope,
        "voc_lookahead": voc.la,
    }

    info_f32 = pack_ctts(args.out_dir / "chotu_v0_3_fp32.ctts", hdr, tensors, int8_mode=False)
    info_i8 = pack_ctts(args.out_dir / "chotu_v0_3_int8.ctts", hdr, tensors, int8_mode=True)
    print(json.dumps({"voices": len(voices), "fp32": info_f32, "int8": info_i8}, indent=2))


if __name__ == "__main__":
    main()
