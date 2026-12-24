import numpy as np
import pytest

torch = pytest.importorskip("torch")

from training.dataset import prefetch
from training.discriminators import DISC_PRESETS, CombinedDiscriminators


def test_prefetch_keeps_seeded_order():
    a, b = np.random.default_rng(0), np.random.default_rng(0)
    batches = prefetch(lambda: int(a.integers(1000)))
    assert [next(batches) for _ in range(20)] == [int(b.integers(1000)) for _ in range(20)]


def test_prefetch_raises_in_the_caller():
    def boom():
        raise ValueError("bad clip")

    with pytest.raises(ValueError, match="bad clip"):
        next(prefetch(boom))


def test_fast_preset_shrinks_only_the_frequency_axis():
    x = torch.randn(2, 9600)
    fast = CombinedDiscriminators.from_preset("fast")
    medium = CombinedDiscriminators.from_preset("medium")
    n = len(DISC_PRESETS["fast"]["periods"])
    _, f = fast(x)
    _, m = medium(x)
    assert f[n][-1].shape[2] < m[n][-1].shape[2] / 4
    assert f[n][-1].shape[3] == m[n][-1].shape[3]
    assert sum(p.numel() for p in fast.parameters()) == sum(p.numel() for p in medium.parameters())
