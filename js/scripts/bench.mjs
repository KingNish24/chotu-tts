// Single-thread Wasm benchmark: batch RTF + stream TTFA/RTF (warm, local model
// bytes when available, else HF fetch). Usage: node scripts/bench.mjs [rounds]
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { ChotuTTS, textToPhonemeIds } from "../src/index.js";

const root = join(dirname(fileURLToPath(import.meta.url)), "../..");
const TEXT = "The quick brown fox jumps over the lazy dog. ".repeat(12).trim();
const ROUNDS = Number(process.argv[2] ?? 3);
const median = (a) => a.slice().sort((x, y) => x - y)[Math.floor(a.length / 2)];
const fmt = (a) => `[${a.map((x) => x.toFixed(3)).join(", ")}]`;

async function benchModel(label, opts) {
  const tts = await ChotuTTS.create({ voice: "af_bella", ...opts });
  await tts.synthesize("Warm up."); // JIT tier-up + uccharan load
  const ids = await textToPhonemeIds(TEXT, { voice: "af_bella", vocab: tts.vocab });
  const audioS = tts.synthesizeIds(ids).length / tts.sampleRate;
  const batch = [], ttfa = [], streamRtf = [];
  for (let r = 0; r < ROUNDS; r++) {
    let t = performance.now();
    const a = tts.synthesizeIds(ids);
    batch.push((performance.now() - t) / 1000 / (a.length / tts.sampleRate));
    t = performance.now();
    let first = 0, n = 0;
    for await (const c of tts.streamIds(ids)) { if (!first) first = performance.now() - t; n += c.length; }
    ttfa.push(first);
    streamRtf.push(((performance.now() - t) / 1000) / (n / tts.sampleRate));
  }
  console.log(`\n== ${label} (audio ${audioS.toFixed(2)}s) ==`);
  console.log(`batch  RTF median=${median(batch).toFixed(4)} ${fmt(batch)}`);
  console.log(`stream TTFA median=${median(ttfa).toFixed(1)}ms ${fmt(ttfa)}`);
  console.log(`stream RTF median=${median(streamRtf).toFixed(4)} ${fmt(streamRtf)}`);
  // correctness guard: finite audio
  const probe = tts.synthesizeIds(ids.slice(0, 40));
  console.log(`finite=${probe.every(Number.isFinite)} samples=${probe.length}`);
}

const int8Path = join(root, "outputs/ctts/chotu_v0_3_int8.ctts");
const fp32Path = join(root, "outputs/ctts/chotu_v0_3_fp32.ctts");
await benchModel("int8", existsSync(int8Path) ? { modelBytes: readFileSync(int8Path) } : {});
if (existsSync(fp32Path)) await benchModel("fp32", { modelBytes: readFileSync(fp32Path) });
