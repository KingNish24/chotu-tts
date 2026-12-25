"""Pure-ctypes backend for the zero-dependency Chotu-TTS .ctts C++20 engine.

Zero numpy, zero huggingface_hub, zero ONNX/PyTorch dependencies.
Works on both CPython and PyPy.
"""
from __future__ import annotations

from array import array
import ctypes
import platform
import threading
from pathlib import Path
from typing import Iterator

from .base import Backend

_BIN_DIR = Path(__file__).resolve().parent.parent / "_bin"
_LIB_NAMES = {
    "Windows": "chotu_ctts.dll",
    "Linux": "libchotu_ctts.so",
    "Darwin": "libchotu_ctts.dylib",
}


def find_ctts_library() -> Path | None:
    name = _LIB_NAMES.get(platform.system(), "libchotu_ctts.so")
    for cand in (_BIN_DIR / name, Path("outputs/ctts") / name):
        if cand.is_file():
            return cand
    return None


def _load_lib(lib_path: Path | None = None) -> ctypes.CDLL:
    path = Path(lib_path) if lib_path else find_ctts_library()
    if path is None or not path.is_file():
        raise FileNotFoundError(
            "Chotu .ctts native library not found. Expected inside src/chotu_tts/_bin/."
        )
    lib = ctypes.CDLL(str(path))
    lib.ctts_last_error.argtypes = []
    lib.ctts_last_error.restype = ctypes.c_char_p

    lib.ctts_load_model.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.ctts_load_model.restype = ctypes.c_int

    lib.ctts_load_voice.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.ctts_load_voice.restype = ctypes.c_int

    lib.ctts_set_windows.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.ctts_set_windows.restype = None

    lib.ctts_set_threads.argtypes = [ctypes.c_int]
    lib.ctts_set_threads.restype = None

    lib.ctts_synthesize.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
    lib.ctts_synthesize.restype = ctypes.c_int

    lib.ctts_stream_init.argtypes = []
    lib.ctts_stream_init.restype = None

    lib.ctts_stream_step.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int]
    lib.ctts_stream_step.restype = ctypes.c_int

    lib.ctts_get_audio_ptr.argtypes = []
    lib.ctts_get_audio_ptr.restype = ctypes.POINTER(ctypes.c_float)

    lib.ctts_get_audio_len.argtypes = []
    lib.ctts_get_audio_len.restype = ctypes.c_int

    lib.ctts_sample_rate.argtypes = []
    lib.ctts_sample_rate.restype = ctypes.c_int
    return lib


def _split_first_phrase(text: str, max_words: int = 4) -> tuple[str, str]:
    """Split off the opening words/clause so G2P runs fast for chunk 0 TTFA."""
    s = " ".join(text.strip().split())
    words = s.split(" ")
    if len(words) <= max_words:
        return s, ""
    return " ".join(words[:max_words]), " ".join(words[max_words:])


class CttsBackend(Backend):
    """Native .ctts backend powered by chotu_ctts.{dll,so,dylib} via ctypes (zero numpy)."""

    def __init__(
        self,
        model_path: str | Path,
        vocab_path: str | Path,
        voice_path: str | Path | None = None,
        sample_rate: int = 24000,
        num_threads: int = 1,
        enc_window: int = 28,
        dec_window: int = 58,
        lib_path: str | Path | None = None,
        prewarm_g2p: bool = True,
    ) -> None:
        self.vocab_path = Path(vocab_path)
        self.model_path = Path(model_path)
        self._loaded_voice: Path | None = None

        g2p_thread: threading.Thread | None = None
        if prewarm_g2p:
            british = Path(voice_path).stem.startswith(("bf_", "bm_")) if voice_path is not None else False
            vocab_str = str(self.vocab_path)

            def _warm_g2p() -> None:
                try:
                    from chotu_tts.cli.textnorm import _get_g2p, _load_vocab

                    _load_vocab(vocab_str)
                    _get_g2p(british)("hello")
                except Exception:
                    pass

            g2p_thread = threading.Thread(target=_warm_g2p, daemon=True)
            g2p_thread.start()

        self._lib = _load_lib(Path(lib_path) if lib_path else None)
        self.sample_rate = int(self._lib.ctts_sample_rate() or sample_rate)

        self._lib.ctts_set_threads(int(num_threads))
        m_bytes = self.model_path.read_bytes()
        if not self._lib.ctts_load_model(m_bytes, len(m_bytes)):
            err = (self._lib.ctts_last_error() or b"unknown error").decode("utf-8", errors="replace")
            raise RuntimeError(f"Failed to load .ctts model {self.model_path}: {err}")
        self._lib.ctts_set_windows(int(enc_window), int(dec_window))

        if voice_path is not None:
            self._ensure_voice(voice_path)

        if g2p_thread is not None:
            g2p_thread.join()

    def _ensure_voice(self, voice_path: str | Path) -> None:
        vp = Path(voice_path)
        if self._loaded_voice == vp:
            return
        v_bytes = vp.read_bytes()
        if not self._lib.ctts_load_voice(v_bytes, len(v_bytes)):
            err = (self._lib.ctts_last_error() or b"unknown error").decode("utf-8", errors="replace")
            raise RuntimeError(f"Failed to load baked FP16 voice {vp}: {err}")
        self._loaded_voice = vp

    def _read_audio(self, n: int) -> array:
        out = array("f")
        if n <= 0:
            return out
        ptr = self._lib.ctts_get_audio_ptr()
        out.frombytes(ctypes.string_at(ptr, n * 4))
        return out

    def _encode_text(self, text: str, voice: str) -> list[int]:
        from chotu_tts.cli.textnorm import text_to_phoneme_ids

        return text_to_phoneme_ids(text, self.vocab_path, voice)

    def _ids_ptr(self, ids_arr: array) -> ctypes.POINTER(ctypes.c_int32):
        addr, _ = ids_arr.buffer_info()
        return ctypes.cast(addr, ctypes.POINTER(ctypes.c_int32))

    def synthesize(self, text: str, voice: str, voice_path: str | Path | None = None, **kwargs) -> array:
        if voice_path is not None:
            self._ensure_voice(voice_path)
        if self._loaded_voice is None:
            raise ValueError("No voice loaded. Pass voice_path=...")
        ids = self._encode_text(text, voice)
        if not ids:
            return array("f")
        arr = array("i", ids)
        n = int(self._lib.ctts_synthesize(self._ids_ptr(arr), len(arr)))
        return self._read_audio(n)

    def stream(
        self,
        text: str,
        voice: str,
        voice_path: str | Path | None = None,
        chunk_size: int = 2,
        lookahead: int = 2,
        chunk_growth: int = 8,
        **kwargs,
    ) -> Iterator[array]:
        if voice_path is not None:
            self._ensure_voice(voice_path)
        if self._loaded_voice is None:
            raise ValueError("No voice loaded. Pass voice_path=...")

        self._lib.ctts_stream_init()
        chunk = max(1, int(chunk_size))
        la = max(0, int(lookahead))
        growth = max(0, int(chunk_growth))

        head_txt, tail_txt = _split_first_phrase(text, max_words=4)
        if tail_txt:
            # First-phrase G2P: drop trailing EOS (0) on head, drop leading BOS (0) on tail later.
            head_ids = self._encode_text(head_txt, voice)[:-1]
            arr = array("i", head_ids)
            base_ptr = arr.buffer_info()[0]
            pos = 0
            total = len(arr)
            # Commit first chunk immediately before phonemizing the rest!
            commit0 = min(chunk, total)
            win0 = min(commit0 + la, total)
            n = int(self._lib.ctts_stream_step(ctypes.cast(base_ptr, ctypes.POINTER(ctypes.c_int32)), win0, commit0))
            if n > 0:
                yield self._read_audio(n)
            pos += commit0
            chunk += growth
            # Now phonemize tail and append (strip tail BOS so phoneme stream is seamless).
            tail_ids = self._encode_text(tail_txt, voice)[1:]
            arr = array("i", head_ids[pos:] + tail_ids)
            pos = 0
            total = len(arr)
        else:
            ids = self._encode_text(head_txt, voice)
            if not ids:
                return
            arr = array("i", ids)
            pos = 0
            total = len(arr)

        base_ptr = arr.buffer_info()[0]
        item_sz = arr.itemsize
        while pos < total:
            commit = min(chunk, total - pos)
            win = min(commit + la, total - pos)
            ptr = ctypes.cast(base_ptr + pos * item_sz, ctypes.POINTER(ctypes.c_int32))
            n = int(self._lib.ctts_stream_step(ptr, win, commit))
            if n > 0:
                yield self._read_audio(n)
            pos += commit
            chunk += growth
