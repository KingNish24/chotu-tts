"""Pure-PyTorch WeSpeaker ResNet34-LM speaker encoder & Kaldi 80-bin fbank helper.

Supports loading BN-folded weights directly from `voxceleb_resnet34_LM.onnx`,
or instantiating with freshly initialized weights for testing. Uses `torchaudio`
when available, with a pure-PyTorch/NumPy Kaldi mel-filterbank fallback so it
never requires `torchaudio` as a hard dependency.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WESPEAKER_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
WESPEAKER_FILE = "voxceleb_resnet34_LM.onnx"


def _kaldi_mel_scale(freq: np.ndarray) -> np.ndarray:
    return 1127.0 * np.log(1.0 + freq / 700.0)


def build_kaldi_mel_filterbank(
    num_mel_bins: int = 80,
    n_fft: int = 512,
    sample_rate: int = 16000,
    low_freq: float = 20.0,
    high_freq: float = 0.0,
) -> np.ndarray:
    """Build [n_fft // 2 + 1, num_mel_bins] triangular Kaldi mel filterbank in float32."""
    nyquist = 0.5 * float(sample_rate)
    hi = nyquist + high_freq if high_freq <= 0.0 else float(high_freq)
    lo_mel = float(_kaldi_mel_scale(np.array(low_freq, dtype=np.float64)))
    hi_mel = float(_kaldi_mel_scale(np.array(hi, dtype=np.float64)))
    mel_pts = np.linspace(lo_mel, hi_mel, num_mel_bins + 2, dtype=np.float64)

    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, nyquist, n_bins, dtype=np.float64)
    fft_mels = _kaldi_mel_scale(fft_freqs)

    fb = np.zeros((n_bins, num_mel_bins), dtype=np.float64)
    for m in range(num_mel_bins):
        left, center, right = mel_pts[m], mel_pts[m + 1], mel_pts[m + 2]
        up = (fft_mels - left) / max(center - left, 1e-12)
        down = (right - fft_mels) / max(right - center, 1e-12)
        fb[:, m] = np.maximum(0.0, np.minimum(up, down))
    fb[-1, :] = 0.0
    return fb.astype(np.float32)


def extract_fbank_numpy(
    wav_16k: np.ndarray,
    sample_rate: int = 16000,
    num_mel_bins: int = 80,
    frame_length_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    preemphasis: float = 0.97,
) -> np.ndarray:
    """Pure-NumPy Kaldi 80-bin Hamming-window log-mel fbank + per-utterance CMN -> [F, 80]."""
    x = np.asarray(wav_16k, dtype=np.float32).ravel()
    if len(x) < 4000:
        x = np.pad(x, (0, 4000 - len(x)))
    x = x * 32768.0

    win_len = int(round(sample_rate * frame_length_ms / 1000.0))
    hop_len = int(round(sample_rate * frame_shift_ms / 1000.0))
    n_fft = 1 << (win_len - 1).bit_length()
    num_frames = 1 + (len(x) - win_len) // hop_len
    stride = x.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(num_frames, win_len), strides=(hop_len * stride, stride)
    ).copy()

    frames -= frames.mean(axis=-1, keepdims=True)
    if preemphasis > 0.0:
        prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=-1)
        frames = frames - preemphasis * prev

    n = np.arange(win_len, dtype=np.float32)
    window = (0.54 - 0.46 * np.cos(2.0 * math.pi * n / (win_len - 1))).astype(np.float32)
    frames *= window[None, :]

    spec = np.fft.rfft(frames, n=n_fft, axis=-1)
    power = (spec.real**2 + spec.imag**2).astype(np.float32)
    mel_fb = build_kaldi_mel_filterbank(num_mel_bins, n_fft, sample_rate)
    mel = np.maximum(power @ mel_fb, float(np.finfo(np.float32).eps))
    fbank = np.log(mel)
    fbank -= fbank.mean(axis=0, keepdims=True)
    return fbank.astype(np.float32)


class DifferentiableKaldiFbank(nn.Module):
    """Batched differentiable Kaldi 80-bin log-mel fbank + CMN (with optional 24 kHz -> 16 kHz resample)."""

    def __init__(
        self,
        orig_sr: int = 24000,
        target_sr: int = 16000,
        num_mel_bins: int = 80,
        frame_length_ms: float = 25.0,
        frame_shift_ms: float = 10.0,
        preemphasis: float = 0.97,
        low_freq: float = 20.0,
        high_freq: float = 0.0,
    ) -> None:
        super().__init__()
        self.orig_sr = int(orig_sr)
        self.target_sr = int(target_sr)
        self.num_mel_bins = int(num_mel_bins)
        self.win_len = int(round(self.target_sr * frame_length_ms / 1000.0))
        self.hop_len = int(round(self.target_sr * frame_shift_ms / 1000.0))
        self.n_fft = 1 << (self.win_len - 1).bit_length()
        self.preemphasis = float(preemphasis)

        n = torch.arange(self.win_len, dtype=torch.float32)
        window = 0.54 - 0.46 * torch.cos(2.0 * math.pi * n / (self.win_len - 1))
        self.register_buffer("window", window)

        mel_fb: torch.Tensor | None = None
        resampler: nn.Module | None = None
        try:
            import torchaudio  # type: ignore[import-not-found]

            mel_energies, _ = torchaudio.compliance.kaldi.get_mel_banks(
                num_bins=self.num_mel_bins,
                window_length_padded=self.n_fft,
                sample_freq=float(self.target_sr),
                low_freq=float(low_freq),
                high_freq=float(high_freq),
                vtln_low=100.0,
                vtln_high=-500.0,
                vtln_warp_factor=1.0,
            )
            mel_fb = F.pad(mel_energies, (0, 1), mode="constant", value=0.0).t().contiguous()
            if self.orig_sr != self.target_sr:
                resampler = torchaudio.transforms.Resample(
                    orig_freq=self.orig_sr,
                    new_freq=self.target_sr,
                    resampling_method="sinc_interp_hann",
                    lowpass_filter_width=16,
                )
        except Exception:
            mel_fb = torch.from_numpy(
                build_kaldi_mel_filterbank(
                    num_mel_bins=self.num_mel_bins,
                    n_fft=self.n_fft,
                    sample_rate=self.target_sr,
                    low_freq=low_freq,
                    high_freq=high_freq,
                )
            )
            resampler = None

        self.register_buffer("mel_fb", mel_fb)
        self.resampler = resampler

    def _resample(self, wav: torch.Tensor) -> torch.Tensor:
        if self.orig_sr == self.target_sr:
            return wav
        if self.resampler is not None:
            return self.resampler(wav)
        out_len = max(1, int(round(wav.shape[-1] * self.target_sr / self.orig_sr)))
        return F.interpolate(wav.unsqueeze(1), size=out_len, mode="linear", align_corners=False).squeeze(1)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [B, T] at orig_sr (float32 in [-1, 1]) -> fbank: [B, F, 80] with CMN."""
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        x = self._resample(wav)
        if x.shape[-1] < 4000:
            x = F.pad(x, (0, 4000 - x.shape[-1]))

        x = x * 32768.0
        frames = x.unfold(dimension=-1, size=self.win_len, step=self.hop_len)
        frames = frames - frames.mean(dim=-1, keepdim=True)
        if self.preemphasis > 0.0:
            prev = torch.cat([frames[..., :1], frames[..., :-1]], dim=-1)
            frames = frames - self.preemphasis * prev
        frames = frames * self.window

        spec = torch.fft.rfft(frames, n=self.n_fft, dim=-1)
        power = spec.real * spec.real + spec.imag * spec.imag
        mel = torch.matmul(power, self.mel_fb)
        eps = float(torch.finfo(torch.float32).eps)
        fbank = torch.log(torch.clamp(mel, min=eps))
        return fbank - fbank.mean(dim=1, keepdim=True)


class _BasicBlockFolded(nn.Module):
    """BN-folded ResNet BasicBlock matching voxceleb_resnet34_LM.onnx."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True)
        if stride != 1 or in_ch != out_ch:
            self.shortcut: nn.Conv2d | None = nn.Conv2d(
                in_ch, out_ch, kernel_size=1, stride=stride, padding=0, bias=True
            )
        else:
            self.shortcut = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.conv1(x))
        out = self.conv2(out)
        res = self.shortcut(x) if self.shortcut is not None else x
        return F.relu(out + res)


class WeSpeakerResNet34PT(nn.Module):
    """Differentiable pure-PyTorch WeSpeaker ResNet34-LM returning L2-normalized [B, 256] embeddings."""

    def __init__(
        self,
        onnx_path: str | Path | None = None,
        orig_sr: int = 24000,
        freeze: bool = True,
    ) -> None:
        super().__init__()
        self.fbank = DifferentiableKaldiFbank(orig_sr=orig_sr, target_sr=16000)

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=True)
        self.layer1 = self._make_layer(32, 32, blocks=3, stride=1)
        self.layer2 = self._make_layer(32, 64, blocks=4, stride=2)
        self.layer3 = self._make_layer(64, 128, blocks=6, stride=2)
        self.layer4 = self._make_layer(128, 256, blocks=3, stride=2)
        self.seg_1 = nn.Linear(5120, 256, bias=True)
        self.register_buffer("mean_vec", torch.zeros(256, dtype=torch.float32))

        if onnx_path is not None:
            self.load_onnx_weights(Path(onnx_path))

        if freeze:
            self.eval()
            for p in self.parameters():
                p.requires_grad_(False)

    @staticmethod
    def _make_layer(in_ch: int, out_ch: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [_BasicBlockFolded(in_ch, out_ch, stride=stride)]
        for _ in range(1, blocks):
            layers.append(_BasicBlockFolded(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def _ordered_convs(self) -> list[nn.Conv2d]:
        convs: list[nn.Conv2d] = [self.conv1]
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            for blk in layer:
                convs.append(blk.conv1)
                convs.append(blk.conv2)
                if blk.shortcut is not None:
                    convs.append(blk.shortcut)
        return convs

    def load_onnx_weights(self, onnx_path: str | Path) -> None:
        """Load BN-folded Conv2d, Linear, and mean_vec weights from `voxceleb_resnet34_LM.onnx`."""
        import onnx
        from onnx import numpy_helper

        model = onnx.load(str(onnx_path))
        inits = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
        conv_nodes = [n for n in model.graph.node if n.op_type == "Conv"]
        pt_convs = self._ordered_convs()
        if len(conv_nodes) != len(pt_convs):
            raise RuntimeError(f"Conv count mismatch: onnx={len(conv_nodes)} vs pt={len(pt_convs)}")

        with torch.no_grad():
            for node, conv in zip(conv_nodes, pt_convs):
                w = torch.from_numpy(inits[node.input[1]].copy())
                b = torch.from_numpy(inits[node.input[2]].copy())
                if tuple(w.shape) != tuple(conv.weight.shape):
                    raise RuntimeError(f"Weight shape mismatch: {w.shape} vs {conv.weight.shape}")
                if tuple(b.shape) != tuple(conv.bias.shape):
                    raise RuntimeError(f"Bias shape mismatch: {b.shape} vs {conv.bias.shape}")
                conv.weight.copy_(w)
                conv.bias.copy_(b)
            self.seg_1.weight.copy_(torch.from_numpy(inits["model.seg_1.weight"].copy()))
            self.seg_1.bias.copy_(torch.from_numpy(inits["model.seg_1.bias"].copy()))
            self.mean_vec.copy_(torch.from_numpy(inits["mean_vec"].copy()))

    def forward_fbank(self, feats: torch.Tensor) -> torch.Tensor:
        """feats: [B, T, 80] -> L2-normalized embedding [B, 256]."""
        x = feats.transpose(1, 2).unsqueeze(1)
        x = F.relu(self.conv1(x))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        mean = x.mean(dim=-1)
        t_len = x.shape[-1]
        if t_len > 1:
            var = ((x - mean.unsqueeze(-1)) ** 2).sum(dim=-1) / float(t_len - 1)
        else:
            var = torch.zeros_like(mean)
        std = torch.sqrt(var + 1e-8)

        pooled = torch.cat([mean.flatten(1), std.flatten(1)], dim=1)
        emb = self.seg_1(pooled) - self.mean_vec
        return F.normalize(emb, p=2, dim=-1, eps=1e-12)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [B, T] float32 at orig_sr -> L2-normalized embedding [B, 256]."""
        return self.forward_fbank(self.fbank(wav))


__all__ = [
    "WESPEAKER_REPO",
    "WESPEAKER_FILE",
    "build_kaldi_mel_filterbank",
    "extract_fbank_numpy",
    "DifferentiableKaldiFbank",
    "WeSpeakerResNet34PT",
]
