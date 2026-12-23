import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("soundfile")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "data"))

from align_phonemes import viterbi


def test_viterbi_recovers_known_segments():
    durs = np.array([3, 1, 5, 2])
    logp = np.full((11, 4), -9.0)
    logp[np.arange(11), np.repeat(np.arange(4), durs)] = 0
    assert viterbi(logp).tolist() == durs.tolist()


def test_viterbi_visits_every_phoneme():
    d = viterbi(np.random.default_rng(0).random((40, 17)))
    assert d.sum() == 40 and d.min() >= 1
