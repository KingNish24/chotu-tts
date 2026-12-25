# Building a Real-Time LLM Voice Agent with Chotu-TTS

[`examples/llm_duplex.py`](../examples/llm_duplex.py) demonstrates sentence-level duplex streaming using a placeholder `fake_llm_tokens()` generator. This guide shows how to connect it to a live OpenAI-compatible streaming LLM endpoint so Chotu-TTS starts synthesizing speech as soon as the first sentence arrives.

## Prerequisites

Install Chotu-TTS with the ONNX backend and the OpenAI Python SDK:

```bash
pip install "chotu-tts[onnx]" openai
```

On Linux, install PortAudio for direct speaker playback:

```bash
sudo apt install libportaudio2
```

Set your API key for an OpenAI-compatible provider. The example below uses [AI/ML API](https://aimlapi.com) (`https://api.aimlapi.com/v1`), which exposes 300+ chat and reasoning models through a single OpenAI-compatible endpoint:

```bash
export AIMLAPI_API_KEY="your-api-key"
```

## Streaming LLM Tokens into Chotu-TTS

Replace `fake_llm_tokens()` with a streaming chat completion generator and pipe each completed sentence straight into `tts.stream(...)`:

```python
import os
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import sounddevice as sd
from openai import OpenAI

from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path

client = OpenAI(
    base_url=os.environ.get("OPENAI_BASE_URL", "https://api.aimlapi.com/v1"),
    api_key=os.environ["AIMLAPI_API_KEY"],
)


def stream_llm_tokens(prompt: str, model: str = "gpt-4o-mini") -> Iterator[str]:
    """Yield text deltas from an OpenAI-compatible streaming endpoint."""
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a concise voice assistant. Reply in 2 to 3 short spoken sentences.",
            },
            {"role": "user", "content": prompt},
        ],
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def stream_llm_to_audio(
    tokens: Iterable[str],
    tts: OnnxBackend,
    voice_path: str | Path,
    voice: str = "af_heart",
) -> Iterator[np.ndarray]:
    """Buffer tokens into sentences and yield 24 kHz float32 audio chunks."""
    buf = ""
    for token in tokens:
        buf += token
        if buf.rstrip().endswith((".", "!", "?", "\n")):
            yield from tts.stream(buf.strip(), voice=voice, voice_path=voice_path)
            buf = ""
    if buf.strip():
        yield from tts.stream(buf.strip(), voice=voice, voice_path=voice_path)


def main() -> None:
    tts = OnnxBackend(
        model_path=get_onnx_model_path("int8_mm"),
        vocab_path=get_vocab_path(),
    )
    voice_path = get_voice_path("af_heart")

    tokens = stream_llm_tokens("Explain why small on-device TTS models matter for voice agents.")

    with sd.OutputStream(samplerate=tts.sample_rate, channels=1, dtype="float32") as out:
        for audio_chunk in stream_llm_to_audio(tokens, tts, voice_path):
            out.write(audio_chunk.reshape(-1, 1))


if __name__ == "__main__":
    main()
```

## Notes for Low-Latency Voice Agents

- **Model choice:** Use a fast low-TTFT model (`gpt-4o-mini`, `deepseek-chat`, or `meta-llama/Llama-3.3-70B-Instruct-Turbo`) so the first sentence closes quickly.
- **Short sentences:** Instructing the LLM to answer in short sentences reduces time-to-first-audio because Chotu-TTS starts synthesizing on the first sentence boundary (`.`, `!`, `?`, `\n`).
- **Any OpenAI-compatible backend:** Override `OPENAI_BASE_URL` to point at any other OpenAI-compatible server or local gateway without changing the streaming loop.
