import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import {
  ChotuTTS, ipaToPhonemeIds, isBritishVoice, loadVocab, textToPhonemeIds,
} from "../src/index.js";

const root = join(dirname(fileURLToPath(import.meta.url)), "../..");
const wasmBuilt = existsSync(join(root, "js/wasm/chotu_tts.mjs")) && existsSync(join(root, "js/src/engine.js"));
// The .ctts model used below is a local training output (not in git), so skip
// end-to-end on fresh checkouts such as CI.
const modelPath = process.env.CHOTU_TEST_CTTS || join(root, "outputs/ctts/chotu_v0_3_int8.ctts");
const e2eReady = wasmBuilt && existsSync(modelPath) && existsSync(join(root, "outputs/ctts/voices/af_bella.bin"));

// Expected IPA strings are Python uccharan@1.2.2 (kokoro profile) outputs,
// verified byte-identical between the Python and npm builds.
const FIXTURES = [
  ["Hello world.", "af_bella", "həlˈO wˈɜɹld."],
  ["Hello world.", "bf_emma", "həlˈQ wˈɜːld."],
  ["schedule tomato", "af_bella", "skˈɛʤˌul təmˈATO"],
  ["schedule tomato", "bf_emma", "ʃˈɛdjuːl təmˈɑːtQ"],
];

test("isBritishVoice", () => {
  assert.equal(isBritishVoice("bf_emma"), true);
  assert.equal(isBritishVoice("bm_lewis"), true);
  assert.equal(isBritishVoice("af_bella"), false);
});

test("ipaToPhonemeIds adds BOS/EOS and skips unknown chars", () => {
  assert.deepEqual(ipaToPhonemeIds("ab?", { a: 3, b: 4 }), [0, 3, 4, 0]);
  assert.throws(() => ipaToPhonemeIds("???", {}), /No phonemes/);
});

test("textToPhonemeIds matches Python uccharan fixtures (US and GB)", async () => {
  // Hermetic: use the committed vocab fixture instead of fetching from
  // Hugging Face, so CI failures here mean code broke, not the network.
  const vocab = await loadVocab({ vocab: readFileSync(join(dirname(fileURLToPath(import.meta.url)), "fixtures/vocab.json")) });
  for (const [text, voice, ipa] of FIXTURES) {
    assert.deepEqual(await textToPhonemeIds(text, { voice, vocab }), ipaToPhonemeIds(ipa, vocab), `${voice}: ${text}`);
  }
});

test("empty text throws", async () => {
  await assert.rejects(textToPhonemeIds("   ", { vocab: {} }), /empty/);
});

test("end-to-end: synth, phoneme synth parity, and stream", { skip: !e2eReady && "wasm or local .ctts model not built (npm run build:wasm)" }, async () => {
  const voicePath = join(root, "outputs/ctts/voices/af_bella.bin");
  const tts = await ChotuTTS.create({
    voice: "af_bella",
    modelBytes: readFileSync(modelPath),
    voiceBytes: readFileSync(voicePath),
  });

  const audio = await tts.synthesize("Hello world.");
  assert.ok(audio.length > 2400, `expected >100ms audio, got ${audio.length} samples`);
  assert.ok(audio.every((s) => Number.isFinite(s)), "audio contains NaN/Infinity");
  assert.ok(audio.some((s) => s !== 0), "audio is all silence");

  // App-side dictionary path: IPA for "Pathan" (en-us) must give the identical
  // waveform as going through text G2P.
  const viaText = await tts.synthesize("Pathan");
  const viaIpa = tts.synthesizePhonemes("pətˈɑn");
  assert.deepEqual([...viaIpa], [...viaText]);

  const chunks = [];
  for await (const c of tts.stream("Hello world, this is a streaming test.")) chunks.push(c);
  const streamed = chunks.reduce((n, c) => n + c.length, 0);
  assert.ok(chunks.length >= 1 && streamed > 2400, `stream yielded ${chunks.length} chunks / ${streamed} samples`);
});
