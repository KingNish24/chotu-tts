from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    import numpy as np


class Backend(ABC):
    sample_rate: int

    @abstractmethod
    def synthesize(self, text: str, voice: str, **kwargs) -> "np.ndarray":
        """Return a full waveform as float32 mono array in [-1, 1]."""

    def stream(self, text: str, voice: str, **kwargs) -> Iterable["np.ndarray"]:
        """Yield waveform chunks. Backends may override for true streaming."""
        yield self.synthesize(text, voice, **kwargs)
