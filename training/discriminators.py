"""GAN discriminators for Chotu-TTS vocoder training (HiFi-GAN style).

- MultiPeriodDiscriminator (MPD): sees waveform reshaped by period.
- MultiResolutionDiscriminator (MRD): sees STFT real/imag at several resolutions.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int, channels: tuple[int, ...] = (32, 128, 512, 1024)):
        super().__init__()
        self.period = period
        convs = []
        in_ch = 1
        for ch in channels:
            convs.append(weight_norm(nn.Conv2d(in_ch, ch, (5, 1), (3, 1), padding=(2, 0))))
            convs.append(nn.LeakyReLU(0.1))
            in_ch = ch
        convs.append(weight_norm(nn.Conv2d(in_ch, in_ch, (5, 1), 1, padding=(2, 0))))
        convs.append(nn.LeakyReLU(0.1))
        self.convs = nn.ModuleList(convs)
        self.conv_post = weight_norm(nn.Conv2d(in_ch, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # x: [B, T] -> [B, 1, T]
        x = x.unsqueeze(1)
        b, c, t = x.shape
        pad = (-t) % self.period
        if pad:
            x = F.pad(x, (0, pad))
        t = t + pad
        x = x.view(b, c, t // self.period, self.period)
        fmaps = []
        for layer in self.convs:
            x = layer(x)
            if isinstance(layer, nn.LeakyReLU):
                fmaps.append(x)
        out = self.conv_post(x)
        return torch.flatten(out, 1, -1), fmaps


class MultiPeriodDiscriminator(nn.Module):
    def __init__(
        self, periods: tuple[int, ...] = (2, 3, 5, 7, 11), channels: tuple[int, ...] = (32, 128, 512, 1024)
    ):
        super().__init__()
        self.discs = nn.ModuleList([PeriodDiscriminator(p, channels=channels) for p in periods])

    def forward(self, x: torch.Tensor):
        outs, fmapss = [], []
        for d in self.discs:
            o, fm = d(x)
            outs.append(o)
            fmapss.append(fm)
        return outs, fmapss


class ResolutionDiscriminator(nn.Module):
    def __init__(
        self,
        n_fft: int = 1024,
        hop: int = 120,
        win: int = 600,
        channels: tuple[int, ...] = (32, 128, 512),
        freq_stride: int = 1,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.win = win
        convs = []
        in_ch = 2
        for ch in channels:
            convs.append(weight_norm(nn.Conv2d(in_ch, ch, 3, (freq_stride, 1), padding=1)))
            convs.append(nn.LeakyReLU(0.1))
            in_ch = ch
        convs.append(weight_norm(nn.Conv2d(in_ch, in_ch, 3, 1, padding=1)))
        convs.append(nn.LeakyReLU(0.1))
        self.convs = nn.ModuleList(convs)
        self.conv_post = weight_norm(nn.Conv2d(in_ch, 1, 3, 1, padding=1))
        self.register_buffer("window", torch.hann_window(win), persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        spec = torch.stft(
            x, self.n_fft, hop_length=self.hop, win_length=self.win,
            window=self.window, return_complex=True,
        )
        x2 = torch.stack([spec.real, spec.imag], dim=1)  # [B, 2, F, T]
        fmaps = []
        for layer in self.convs:
            x2 = layer(x2)
            if isinstance(layer, nn.LeakyReLU):
                fmaps.append(x2)
        out = self.conv_post(x2)
        return torch.flatten(out, 1, -1), fmaps


class MultiResolutionDiscriminator(nn.Module):
    def __init__(
        self,
        resolutions: tuple[tuple[int, int, int], ...] = ((1024, 120, 600), (2048, 240, 1200), (512, 50, 240)),
        channels: tuple[int, ...] = (32, 128, 512),
        freq_stride: int = 1,
    ):
        super().__init__()
        self.discs = nn.ModuleList(
            [ResolutionDiscriminator(n_fft, hop, win, channels=channels, freq_stride=freq_stride) for n_fft, hop, win in resolutions]
        )

    def forward(self, x: torch.Tensor):
        outs, fmapss = [], []
        for d in self.discs:
            o, fm = d(x)
            outs.append(o)
            fmapss.append(fm)
        return outs, fmapss


DISC_PRESETS: dict[str, dict] = {
    "small": {
        "periods": (2, 3),
        "mpd_channels": (8, 16),
        "resolutions": ((512, 128, 256),),
        "mrd_channels": (8, 16),
    },
    "medium": {
        "periods": (2, 3, 5, 7),
        "mpd_channels": (16, 64, 128),
        "resolutions": ((512, 120, 240), (1024, 240, 600), (2048, 300, 1200)),
        "mrd_channels": (16, 64, 128),
    },
    # "medium" with the frequency axis halved per layer (as in UnivNet / DAC). The
    # unstrided spectrogram convolutions take over 95% of a "medium" step on Apple GPUs.
    "fast": {
        "periods": (2, 3, 5, 7),
        "mpd_channels": (16, 64, 128),
        "resolutions": ((512, 120, 240), (1024, 240, 600), (2048, 300, 1200)),
        "mrd_channels": (16, 64, 128),
        "mrd_freq_stride": 2,
    },
    "full": {
        "periods": (2, 3, 5, 7, 11),
        "mpd_channels": (32, 128, 512, 1024),
        "resolutions": ((1024, 120, 600), (2048, 240, 1200), (512, 50, 240)),
        "mrd_channels": (32, 128, 512),
    },
}


class CombinedDiscriminators(nn.Module):
    def __init__(
        self,
        periods: tuple[int, ...] = (2, 3, 5, 7, 11),
        mpd_channels: tuple[int, ...] = (32, 128, 512, 1024),
        resolutions: tuple[tuple[int, int, int], ...] = ((1024, 120, 600), (2048, 240, 1200), (512, 50, 240)),
        mrd_channels: tuple[int, ...] = (32, 128, 512),
        mrd_freq_stride: int = 1,
    ) -> None:
        super().__init__()
        self.mpd = MultiPeriodDiscriminator(periods, mpd_channels)
        self.mrd = MultiResolutionDiscriminator(resolutions, mrd_channels, mrd_freq_stride)

    @classmethod
    def from_preset(cls, name: str) -> CombinedDiscriminators:
        if name not in DISC_PRESETS:
            raise ValueError(f"Unknown discriminator preset {name!r}; expected one of {tuple(DISC_PRESETS)}")
        return cls(**DISC_PRESETS[name])

    def forward(self, x: torch.Tensor):
        o1, f1 = self.mpd(x)
        o2, f2 = self.mrd(x)
        return o1 + o2, f1 + f2


def disc_hinge_loss(real_outs: list[torch.Tensor], fake_outs: list[torch.Tensor]) -> torch.Tensor:
    loss = 0.0
    for r, f in zip(real_outs, fake_outs):
        loss = loss + torch.relu(1.0 - r).mean() + torch.relu(1.0 + f).mean()
    return loss / len(real_outs)


def gen_hinge_loss(fake_outs: list[torch.Tensor]) -> torch.Tensor:
    loss = 0.0
    for f in fake_outs:
        loss = loss + torch.relu(1.0 - f).mean()
    return loss / len(fake_outs)


def feature_matching_loss(fake_fmaps: list[list[torch.Tensor]], real_fmaps: list[list[torch.Tensor]]) -> torch.Tensor:
    loss = 0.0
    n = 0
    for fake, real in zip(fake_fmaps, real_fmaps):
        for ff, rf in zip(fake, real):
            loss = loss + F.l1_loss(ff, rf.detach())
            n += 1
    return loss / max(n, 1)
