# chotu-tts (JS/Wasm)

Ultra-small streaming text-to-speech in the browser and Node: the `.ctts`
C++20 engine compiled to WebAssembly, uccharan G2P, model/voices fetched
from Hugging Face on first use (then cached). 24 kHz mono `Float32Array`.

```sh
npm i chotu-tts
```

```js
import { ChotuTTS } from "chotu-tts";

const tts = await ChotuTTS.create({ voice: "af_heart" }); // bf_*/bm_* = British G2P
const pcm = await tts.synthesize("Hello from Chotu TTS!"); // Float32Array @ 24 kHz

for await (const chunk of tts.stream("Streaming, chunk by chunk.")) {
  // play chunk (e.g. AudioContext) as it arrives
}
```

Custom pronunciations live in **your app**: convert a word to IPA at
inference time, then pass the phonemes straight to the model.

```js
tts.synthesizePhonemes("pətˈɑn");      // IPA -> model
tts.synthesizeIds([0, 12, 30, 0]);     // or raw Chotu phoneme ids
```

Options: `model: "int8" | "fp32"`, `modelBytes` / `voiceBytes` / `vocab`
overrides (offline use), `repoId` / `revision` for alternate HF repos.
Voices: `af_bella` (default), `af_heart`, `af_nicole`, `am_adam`,
`am_fenrir`, `am_michael`, `bf_emma`, `bm_lewis`.

See `examples/node.mjs`. Python package: https://pypi.org/project/chotu-tts/
