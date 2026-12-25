from __future__ import annotations

from array import array
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Iterable


def _to_float_array(audio) -> array:
    if isinstance(audio, array) and audio.typecode == "f":
        return audio
    if hasattr(audio, "tobytes") and getattr(audio, "dtype", None) is not None and str(audio.dtype) == "float32":
        out = array("f")
        out.frombytes(audio.tobytes())
        return out
    return array("f", audio)


def save_wav(path: str | Path, audio, sample_rate: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    floats = _to_float_array(audio)
    pcm = array("h", (int((-1.0 if x < -1.0 else (1.0 if x > 1.0 else x)) * 32767.0) for x in floats))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def _play_with_system_command(path: Path) -> bool:
    if shutil.which("ffplay"):
        r = subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "error", str(path)])
        if r.returncode == 0:
            return True
    if sys.platform.startswith("win"):
        # winsound is stdlib on Windows.
        try:
            import winsound

            winsound.PlaySound(str(path), winsound.SND_FILENAME)
            return True
        except Exception:
            pass
        # PowerShell fallback (single quotes escaped for PowerShell).
        ps = shutil.which("powershell") or shutil.which("pwsh")
        if ps:
            safe = str(path).replace("'", "''")
            cmd = [
                ps,
                "-NoProfile",
                "-Command",
                f"(New-Object Media.SoundPlayer '{safe}').PlaySync()",
            ]
            if subprocess.run(cmd).returncode == 0:
                return True
    if shutil.which("aplay"):
        if subprocess.run(["aplay", str(path)]).returncode == 0:
            return True
    if shutil.which("paplay"):
        if subprocess.run(["paplay", str(path)]).returncode == 0:
            return True
    if sys.platform == "darwin" and shutil.which("afplay"):
        if subprocess.run(["afplay", str(path)]).returncode == 0:
            return True
    return False


def play_audio(audio, sample_rate: int) -> None:
    """Play audio using the best available backend."""
    # 1) sounddevice (best for in-memory playback)
    try:
        import numpy as np
        import sounddevice as sd  # type: ignore

        sd.play(np.asarray(audio, dtype=np.float32), sample_rate)
        sd.wait()
        return
    except Exception:
        pass

    # 2) system player via temp wav
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        save_wav(tmp_path, audio, sample_rate)
        if _play_with_system_command(tmp_path):
            return
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    raise RuntimeError(
        "No audio playback backend available. Install with `pip install chotu-tts[play]` "
        "or pass --out <file.wav>."
    )
