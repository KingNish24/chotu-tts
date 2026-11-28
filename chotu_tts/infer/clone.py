"""Zero-shot voice cloning via 256-d WeSpeaker ResNet34 speaker embeddings."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np

WESPEAKER_HF_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("KingNish/Chotu-TTS-v0.5", "wespeaker_resnet34.onnx"),
    ("wespeaker/wespeaker-voxceleb-resnet34-LM", "voxceleb_resnet34_LM.onnx"),
)


def _read_wav_stdlib(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        packed = np.zeros((b.shape[0], 4), dtype=np.uint8)
        packed[:, 1:4] = b
        arr = packed.view("<i4").reshape(-1).astype(np.float32) / 2147483648.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    return arr.astype(np.float32), int(sr)


def load_audio_16k_mono(audio_path: str | Path, target_sr: int = 16000) -> np.ndarray:
    """Load an audio file as mono float32 resampled to 16 kHz."""
    path = Path(audio_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Reference audio not found: {path}")

    audio: np.ndarray
    sr: int

    try:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        audio = data.mean(axis=1) if data.ndim > 1 else data
    except Exception:
        try:
            from scipy.io import wavfile

            sr, data = wavfile.read(str(path))
            if np.issubdtype(data.dtype, np.integer):
                max_val = float(np.iinfo(data.dtype).max)
                audio = data.astype(np.float32) / max_val
            else:
                audio = data.astype(np.float32)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
        except Exception:
            audio, sr = _read_wav_stdlib(path)

    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError(f"Reference audio is empty: {path}")

    if sr != target_sr:
        try:
            from math import gcd

            from scipy.signal import resample_poly

            g = gcd(int(sr), int(target_sr))
            audio = resample_poly(audio, target_sr // g, sr // g).astype(np.float32)
        except Exception:
            n_out = max(1, int(round(audio.size * target_sr / float(sr))))
            x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
            audio = np.interp(x_new, x_old, audio).astype(np.float32)

    return np.clip(audio, -1.0, 1.0)


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 1127.0 * np.log1p(hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (np.exp(mel / 1127.0) - 1.0)


def compute_fbank_80(
    audio_16k: np.ndarray,
    sr: int = 16000,
    n_mels: int = 80,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
    low_freq: float = 20.0,
    high_freq: float | None = None,
) -> np.ndarray:
    """Compute Kaldi-compatible 80-bin log-Mel filterbank features `[T, 80]` with CMN."""
    wav = np.asarray(audio_16k, dtype=np.float32).reshape(-1) * 32768.0
    if wav.size < win_length:
        wav = np.pad(wav, (0, win_length - wav.size))

    # Frame extraction
    n_frames = 1 + (wav.size - win_length) // hop_length
    stride = wav.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        wav,
        shape=(n_frames, win_length),
        strides=(hop_length * stride, stride),
    ).copy()

    # Remove DC offset + pre-emphasis (0.97) + Hamming window
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 0.03
    window = np.hamming(win_length).astype(np.float32)
    frames *= window[None, :]

    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (spec.real**2 + spec.imag**2).astype(np.float32)

    hi = high_freq if high_freq is not None else sr / 2.0
    mel_pts = np.linspace(
        _hz_to_mel(np.array(low_freq)),
        _hz_to_mel(np.array(hi)),
        n_mels + 2,
    )
    hz_pts = _mel_to_hz(mel_pts)
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    fb = np.zeros((n_mels, fft_freqs.size), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - f_left) / max(f_center - f_left, 1e-8)
        down = (f_right - fft_freqs) / max(f_right - f_center, 1e-8)
        fb[m] = np.maximum(0.0, np.minimum(up, down))

    energies = np.maximum(power @ fb.T, 1e-10)
    log_mel = np.log(energies).astype(np.float32)
    # Per-utterance cepstral mean normalization
    log_mel -= log_mel.mean(axis=0, keepdims=True)
    return log_mel


def _download_wespeaker_onnx(cache_dir: str | Path | None = None) -> Path | None:
    try:
        from huggingface_hub import hf_hub_download
    except Exception:
        return None

    for repo_id, filename in WESPEAKER_HF_CANDIDATES:
        try:
            kwargs: dict[str, Any] = {"repo_id": repo_id, "filename": filename}
            if cache_dir is not None:
                kwargs["cache_dir"] = str(cache_dir)
            return Path(hf_hub_download(**kwargs))
        except Exception:
            continue
    return None


def _extract_onnx(onnx_path: Path, audio_16k: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = getattr(inp, "shape", ()) or ()

    if len(shape) == 2:
        feed_arr = audio_16k[None, :].astype(np.float32)
    else:
        feats = compute_fbank_80(audio_16k)  # [T, 80]
        if len(shape) == 3 and shape[1] == 80 and shape[2] != 80:
            feed_arr = feats.T[None, :, :].astype(np.float32)
        else:
            feed_arr = feats[None, :, :].astype(np.float32)

    out = sess.run(None, {inp.name: feed_arr})[0]
    return np.asarray(out, dtype=np.float32).reshape(-1)


def _extract_pytorch(audio_16k: np.ndarray) -> np.ndarray:
    import torch

    from chotu_tts.core.wespeaker import WeSpeakerResNet34PT

    model = WeSpeakerResNet34PT()
    model.eval()
    feats = compute_fbank_80(audio_16k)
    with torch.no_grad():
        x = torch.from_numpy(feats[None, :, :])
        emb = model(x)
    return emb.detach().cpu().numpy().astype(np.float32).reshape(-1)


def clone_voice(
    audio_path: str | Path,
    output_bin: str | Path | None = None,
    wespeaker_onnx: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> np.ndarray:
    """Extract a 256-d L2-normalized WeSpeaker voice embedding from a reference WAV.

    Uses ONNX Runtime when `wespeaker_onnx` is supplied or downloadable from HF Hub,
    falling back to `chotu_tts.core.wespeaker.WeSpeakerResNet34PT` when PyTorch is available.
    """
    audio_16k = load_audio_16k_mono(audio_path, target_sr=16000)

    onnx_file: Path | None = None
    if wespeaker_onnx is not None:
        onnx_file = Path(wespeaker_onnx).expanduser()
        if not onnx_file.exists():
            raise FileNotFoundError(f"WeSpeaker ONNX model not found: {onnx_file}")
    else:
        onnx_file = _download_wespeaker_onnx(cache_dir=cache_dir)

    if onnx_file is not None:
        emb = _extract_onnx(onnx_file, audio_16k)
    else:
        emb = _extract_pytorch(audio_16k)

    emb = np.asarray(emb, dtype=np.float32).reshape(-1)
    if emb.size != 256:
        raise ValueError(f"Expected 256-d speaker embedding, got shape {emb.shape}")

    norm = float(np.linalg.norm(emb))
    if norm > 1e-8:
        emb = (emb / norm).astype(np.float32)

    if output_bin is not None:
        out_path = Path(output_bin).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        emb.astype("<f4").tofile(out_path)

    return emb
