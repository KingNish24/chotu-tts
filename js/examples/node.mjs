// Node example: synthesize to a WAV file (model/voice/vocab fetched from HF, cached on disk).
import { writeFileSync } from "node:fs";
import { ChotuTTS } from "../src/index.js";

const tts = await ChotuTTS.create({ voice: "af_heart" });
const pcm = await tts.synthesize("Hello from Chotu TTS, running in Node!");

// App-side custom pronunciation: your dictionary converts a word to IPA at
// inference time, then the phonemes go straight to the model.
const custom = tts.synthesizePhonemes("pətˈɑn"); // "Pathan", en-us reading

const all = Float32Array.from([...pcm, ...custom]);
const data = Buffer.alloc(44 + all.length * 2);
data.write("RIFF", 0); data.writeUInt32LE(36 + all.length * 2, 4); data.write("WAVEfmt ", 8);
data.writeUInt32LE(16, 16); data.writeUInt16LE(1, 20); data.writeUInt16LE(1, 22);
data.writeUInt32LE(tts.sampleRate, 24); data.writeUInt32LE(tts.sampleRate * 2, 28);
data.writeUInt16LE(2, 32); data.writeUInt16LE(16, 34); data.write("data", 36);
data.writeUInt32LE(all.length * 2, 40);
all.forEach((s, i) => data.writeInt16LE(Math.max(-32767, Math.min(32767, Math.round(s * 32767))), 44 + i * 2));
writeFileSync("hello.wav", data);
console.log(`wrote hello.wav (${(all.length / tts.sampleRate).toFixed(2)}s @ ${tts.sampleRate} Hz)`);
