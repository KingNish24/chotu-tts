// Chotu-TTS JS twin of the Python `ctts` backend: .ctts Wasm engine (HF-fetched
// model/voices) + uccharan G2P. Custom pronunciations are the app's job: convert
// a word to IPA in the app, then call synthesizePhonemes() (or feed ids directly).
import { phonemize as ucPhonemize } from "uccharan";
import { ChotuWasm } from "./engine.js";

export const VOICES = [
  "af_bella", "af_heart", "af_nicole", "am_adam",
  "am_fenrir", "am_michael", "bf_emma", "bm_lewis",
];
export const HF_REPO_ID = "KingNish/Chotu-TTS-v0.3";
export const SAMPLE_RATE = 24000;

const CTTS_FILES = { int8: "chotu_v0_3_int8.ctts", fp32: "chotu_v0_3_fp32.ctts" };
const memCache = new Map();

export function isBritishVoice(voice) {
  return String(voice).startsWith("bf_") || String(voice).startsWith("bm_");
}

const toU8 = (v) =>
  v instanceof Uint8Array ? v : new Uint8Array(v instanceof ArrayBuffer ? v : (v.buffer ?? v));

// Node-only fs cache mirroring Python hub.py (~/.cache/chotu-tts/<repo--id>/<file>).
async function fsCacheFile(filename, repoId, cacheDir) {
  if (!globalThis.process?.versions?.node) return null;
  try {
    const fs = await import(/* @vite-ignore */ "node:fs/promises");
    const os = await import(/* @vite-ignore */ "node:os");
    const path = await import(/* @vite-ignore */ "node:path");
    const base = cacheDir || process.env.CHOTU_CACHE_DIR || path.join(os.homedir(), ".cache", "chotu-tts");
    const p = path.join(base, repoId.replaceAll("/", "--"), filename);
    try { return { fs, path, p, data: toU8(await fs.readFile(p)) }; }
    catch { return { fs, path, p, data: null }; }
  } catch { return null; }
}

/** Fetch a file from the HF model repo (memory + Node fs cache, HTTP cache in browsers). */
export async function fetchFile(filename, opts = {}) {
  const repoId = opts.repoId ?? HF_REPO_ID;
  const revision = opts.revision ?? "main";
  const key = `${repoId}@${revision}/${filename}`;
  if (memCache.has(key)) return memCache.get(key);

  const fc = await fsCacheFile(filename, repoId, opts.cacheDir);
  if (fc?.data) { memCache.set(key, fc.data); return fc.data; }

  const url = `https://huggingface.co/${repoId}/resolve/${revision}/${filename}`;
  const res = await (opts.fetchImpl ?? fetch)(url, { headers: { "User-Agent": "chotu-tts" } });
  if (!res.ok) throw new Error(`Failed to fetch ${filename} from ${url}: HTTP ${res.status}`);
  const bytes = toU8(await res.arrayBuffer());
  memCache.set(key, bytes);
  if (fc) {
    try {
      await fc.fs.mkdir(fc.path.dirname(fc.p), { recursive: true });
      await fc.fs.writeFile(fc.p, bytes);
    } catch { /* cache is best-effort */ }
  }
  return bytes;
}

export async function loadVocab(opts = {}) {
  const v = opts.vocab;
  if (v && typeof v === "object" && !(v instanceof Uint8Array) && !(v instanceof ArrayBuffer)) return v;
  if (v) return JSON.parse(new TextDecoder().decode(toU8(v instanceof ArrayBuffer || v instanceof Uint8Array ? v : new TextEncoder().encode(String(v)))));
  return JSON.parse(new TextDecoder().decode(await fetchFile("vocab.json", opts)));
}

/** IPA string -> Chotu phoneme ids (BOS/EOS = 0), chars missing from vocab are skipped. */
export function ipaToPhonemeIds(ipa, vocab) {
  const ids = [0];
  for (const ch of String(ipa)) if (ch in vocab) ids.push(Number(vocab[ch]));
  ids.push(0);
  if (ids.length <= 2) throw new Error("No phonemes were produced for the input. Check the text/IPA (English expected for v0.3).");
  return ids;
}

/** Text -> IPA via uccharan (kokoro profile; British bf_/bm_ voices use en-gb). */
export async function phonemize(text, opts = {}) {
  const lang = opts.lang ?? (isBritishVoice(opts.voice ?? "af_bella") ? "en-gb" : "en-us");
  return ucPhonemize(text, { lang, profile: "kokoro" });
}

/** Text -> Chotu phoneme ids, mirroring Python textnorm.text_to_phoneme_ids. */
export async function textToPhonemeIds(text, opts = {}) {
  const clean = String(text).trim().split(/\s+/).join(" ");
  if (!clean) throw new Error("Text is empty.");
  const vocab = await loadVocab(opts);
  return ipaToPhonemeIds(await phonemize(clean, opts), vocab);
}

const resolveModelFile = (m = "int8") => CTTS_FILES[m] ?? m;
const resolveVoiceFile = (voice) => `voices_ctts/${voice.endsWith(".bin") ? voice : voice + ".bin"}`;

// Same first-phrase split (4 words) as Python CttsBackend.stream, for fast TTFA.
function splitFirstPhrase(text, maxWords = 4) {
  const words = String(text).trim().split(/\s+/).filter(Boolean);
  return words.length <= maxWords ? [words.join(" "), ""] : [words.slice(0, maxWords).join(" "), words.slice(maxWords).join(" ")];
}

export class ChotuTTS {
  constructor(engine, vocab, opts = {}) {
    this.engine = engine;
    this.vocab = vocab;
    this.voice = opts.voice ?? "af_bella";
    this._opts = opts;
    this.sampleRate = engine.sampleRate || SAMPLE_RATE;
    this._voiceBytes = new Map();
    if (opts.voiceBytes) this._voiceBytes.set(this.voice, toU8(opts.voiceBytes));
  }

  static async create(opts = {}) {
    const voice = opts.voice ?? "af_bella";
    // Default: try the relaxed-SIMD build first (fused multiply-add where the
    // engine supports it), fall back to base SIMD128 if instantiation fails.
    const factories = [];
    if (opts.moduleFactory) factories.push(opts.moduleFactory);
    else {
      const rels = [
        ...(opts.relaxedSimd === false ? [] : ["../wasm/relaxed/chotu_tts.mjs"]),
        "../wasm/chotu_tts.mjs",
      ];
      for (const rel of rels) {
        try { factories.push((await import(/* @vite-ignore */ rel)).default); } catch { /* not built */ }
      }
      if (!factories.length) {
        throw new Error("Chotu Wasm engine not built. Run `npm run build:wasm` (needs emsdk em++ on PATH), or pass opts.moduleFactory.");
      }
    }
    const modOpts = {};
    if (opts.wasmUrl) modOpts.locateFile = (p) => (p.endsWith(".wasm") ? opts.wasmUrl : p);
    let engine = null, lastErr;
    for (const f of factories) {
      try { engine = await initEngine(f, modOpts); break; } catch (e) { lastErr = e; }
    }
    if (!engine) throw lastErr;
    const tts = new ChotuTTS(engine, await loadVocab(opts), opts);
    const modelBytes = opts.modelBytes
      ? toU8(opts.modelBytes)
      : await fetchFile(resolveModelFile(opts.model ?? "int8"), opts);
    tts.engine.loadModel(modelBytes);
    if (opts.encWindow !== undefined || opts.decWindow !== undefined) {
      tts.engine.setWindows(opts.encWindow ?? 28, opts.decWindow ?? 58);
    }
    await tts.loadVoice(voice, opts.voiceBytes);
    return tts;
  }

  async loadVoice(voice, voiceBytes) {
    this.voice = voice;
    if (voiceBytes) { this._voiceBytes.set(voice, toU8(voiceBytes)); }
    else if (!this._voiceBytes.has(voice)) {
      if (!VOICES.includes(voice)) throw new Error(`Unknown voice "${voice}". Options: ${VOICES.join(", ")}`);
      this._voiceBytes.set(voice, await fetchFile(resolveVoiceFile(voice), this._opts));
    }
    this.engine.loadVoice(this._voiceBytes.get(voice));
  }

  async _ensureVoice(opts = {}) {
    if (opts.voice && opts.voice !== this.voice) await this.loadVoice(opts.voice, opts.voiceBytes);
  }

  synthesizeIds(ids) {
    return this.engine.synthesize(Int32Array.from(ids));
  }

  /** App-side dictionary path: IPA phonemes go straight to the model. */
  synthesizePhonemes(ipa) {
    return this.synthesizeIds(ipaToPhonemeIds(ipa, this.vocab));
  }

  async synthesize(text, opts = {}) {
    await this._ensureVoice(opts);
    return this.synthesizeIds(await textToPhonemeIds(text, { ...opts, voice: opts.voice ?? this.voice, vocab: this.vocab }));
  }

  *_chunksFromIds(ids, state) {
    while (state.pos < ids.length) {
      const commit = Math.min(state.chunk, ids.length - state.pos);
      const win = Math.min(commit + state.la, ids.length - state.pos);
      const out = this.engine.streamStep(ids.slice(state.pos, state.pos + win), commit);
      if (out.length) yield out;
      state.pos += commit;
      state.chunk += state.growth;
    }
  }

  async *streamIds(ids, opts = {}) {
    this.engine.streamInit();
    yield* this._chunksFromIds(Int32Array.from(ids), {
      pos: 0, chunk: Math.max(1, opts.chunkSize ?? 2), la: Math.max(0, opts.lookahead ?? 2), growth: Math.max(0, opts.chunkGrowth ?? 8),
    });
  }

  async *streamPhonemes(ipa, opts = {}) {
    yield* this.streamIds(ipaToPhonemeIds(ipa, this.vocab), opts);
  }

  async *stream(text, opts = {}) {
    await this._ensureVoice(opts);
    const voice = opts.voice ?? this.voice;
    const base = { voice, vocab: this.vocab };
    const state = { pos: 0, chunk: Math.max(1, opts.chunkSize ?? 2), la: Math.max(0, opts.lookahead ?? 2), growth: Math.max(0, opts.chunkGrowth ?? 8) };
    this.engine.streamInit();
    const [headTxt, tailTxt] = splitFirstPhrase(text);
    if (!tailTxt) {
      yield* this._chunksFromIds(Int32Array.from(await textToPhonemeIds(headTxt, base)), state);
      return;
    }
    // Commit the first head chunk before phonemizing the tail (Python parity).
    const headIds = Int32Array.from(await textToPhonemeIds(headTxt, base)).slice(0, -1);
    const commit0 = Math.min(state.chunk, headIds.length);
    const win0 = Math.min(commit0 + state.la, headIds.length);
    const first = this.engine.streamStep(headIds.slice(0, win0), commit0);
    if (first.length) yield first;
    state.pos += commit0;
    state.chunk += state.growth;
    const tailIds = Int32Array.from(await textToPhonemeIds(tailTxt, base)).slice(1);
    const rest = Int32Array.from([...headIds.slice(state.pos), ...tailIds]);
    state.pos = 0;
    yield* this._chunksFromIds(rest, state);
  }
}

async function initEngine(factory, modOpts) {
  const mod = await factory(modOpts);
  return new ChotuWasm(mod);
}

export default ChotuTTS;
