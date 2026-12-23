import json

import pytest

pytest.importorskip("uccharan")

from chotu_tts.cli.textnorm import text_to_phoneme_ids
from chotu_tts.cli.vi_g2p import VI_EXTRA_VOCAB, is_english_word, phonemize_vi


def test_six_northern_tones_stay_distinct():
    out = phonemize_vi("ma má mà mả mã mạ", "north").split()
    assert out == ["m1aː", "m5aː", "m2aː", "m3aː", "m4aː", "m6aː"]


def test_southern_merges_hoi_and_nga_only():
    out = phonemize_vi("ma má mà mả mã mạ", "south").split()
    assert out[3] == out[4]
    assert len(set(out)) == 5


def test_southern_keeps_v_apart_from_d():
    vi, di = phonemize_vi("vì dì", "south").split()
    assert vi.startswith("v") and di.startswith("j")


@pytest.mark.parametrize("word,english", [
    ("email", True), ("meeting", True), ("deadline", True), ("Zoom", True),
    ("không", False), ("anh", False), ("nghe", False), ("tin", False),
])
def test_english_detection(word, english):
    assert is_english_word(word) is english


def test_code_switching_keeps_punctuation():
    out = phonemize_vi("Bạn check email chưa?", "north")
    assert "ʧˈɛk" in out and out.endswith("?") and " ?" not in out


def test_ids_need_vietnamese_vocab(tmp_path):
    base = {c: i + 40 for i, c in enumerate("abcm ː")}
    p = tmp_path / "vocab.json"
    p.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="vocab.json"):
        text_to_phoneme_ids("ma", p, "vn_trucly")
    p.write_text(json.dumps(base | VI_EXTRA_VOCAB))
    ids = text_to_phoneme_ids("má", p, "vn_trucly")
    assert ids[0] == ids[-1] == 0 and VI_EXTRA_VOCAB["5"] in ids


def test_extra_vocab_ids_are_unique_and_in_range():
    ids = list(VI_EXTRA_VOCAB.values())
    assert len(set(ids)) == len(ids) and all(0 < i < 178 for i in ids)
