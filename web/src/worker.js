import * as ort from "onnxruntime-web/wasm";
import { toMisaki } from "./misaki.js";
import { phonemize, phonemizeWords } from "./phonemize.js";
import { writeWavHeader } from "./utils.js";
import { extractOnnxFromZip } from "./zip.js";

// Global onnxruntime settings
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
ort.env.wasm.simd = true;
ort.env.wasm.proxy = false; // already inside a worker
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/";

const SAMPLE_RATE = 24000;
const CLONER_SAMPLE_RATE = 16000;
const DEFAULT_MODEL_ID = "chotu_tts_v0_6";

const VP_FILM_LEN = 2786;
const VP_STYLE_LEN = 8 * 192;
const VP_PROSODY_LEN = 16;
const VP_SPK_LEN = 192;
const VP_TOTAL_FLOATS = VP_FILM_LEN + VP_STYLE_LEN + VP_PROSODY_LEN + VP_SPK_LEN;

const MODEL_REGISTRY = {
  chotu_tts_v0_6: {
    id: "chotu_tts_v0_6",
    modelUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.6/resolve/main/chotu_tts_v0_6_int8_all.onnx",
    modelCacheKey: "https://huggingface.co/KingNish/Chotu-TTS-v0.6/resolve/main/chotu_tts_v0_6_int8_all.onnx",
    clonerUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.6/resolve/main/chotu_v0_6_cloner_int8.onnx",
    clonerCacheKey: "https://huggingface.co/KingNish/Chotu-TTS-v0.6/resolve/main/chotu_v0_6_cloner_int8.onnx",
    vocabUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.6/resolve/main/vocab.json",
    voiceBaseUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.6/resolve/main/voices",
    cacheName: "chotu-tts-v0.6-cache",
    modelName: "Chotu TTS v0.6 (Zero-Shot)",
    isZip: false,
    isV2Engine: true,
    isVoicePack: true,
    decKvShape: [4, 2, 1, 4, 40, 48],
    olaTailLen: 212,
    dynamicVoices: true,
  },
  chotu_tts_v0_5: {
    id: "chotu_tts_v0_5",
    modelUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.5/resolve/main/chotu_tts_v0_5_int8_all.onnx",
    modelCacheKey: "https://huggingface.co/KingNish/Chotu-TTS-v0.5/resolve/main/chotu_tts_v0_5_int8_all.onnx",
    vocabUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.5/resolve/main/vocab.json",
    voiceBaseUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.5/resolve/main/voices",
    cacheName: "chotu-tts-v0.5-cache",
    modelName: "Chotu TTS v0.5 (1.30 MB)",
    isZip: false,
    isV2Engine: true,
    decKvShape: [4, 2, 1, 4, 40, 48],
    olaTailLen: 212,
    voiceDim: 256,
    dynamicVoices: true,
  },
  chotu_tts_v0_3: {
    id: "chotu_tts_v0_3",
    modelUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.3/resolve/main/chotu_tts_v0_3_int8_all.onnx",
    modelCacheKey: "https://huggingface.co/KingNish/Chotu-TTS-v0.3/resolve/main/chotu_tts_v0_3_int8_all.onnx",
    vocabUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.3/resolve/main/vocab.json",
    voiceBaseUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.3/resolve/main/voices",
    cacheName: "chotu-tts-v0.3-cache",
    modelName: "Chotu TTS v0.3 (0.97 MB)",
    isZip: false,
    isV2Engine: true,
    decKvShape: [4, 2, 1, 4, 40, 40],
    olaTailLen: 212,
    voiceDim: 224,
  },
  chotu_tts_v0_2: {
    id: "chotu_tts_v0_2",
    modelUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.2/resolve/main/chotu_tts_v0_2_int8_all.onnx",
    modelCacheKey: "https://huggingface.co/KingNish/Chotu-TTS-v0.2/resolve/main/chotu_tts_v0_2_int8_all.onnx",
    vocabUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.2/resolve/main/vocab.json",
    voiceBaseUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.2/resolve/main/voices",
    cacheName: "chotu-tts-v0.2-cache",
    modelName: "Chotu TTS v0.2 (0.91 MB)",
    isZip: false,
    isV2Engine: true,
    decKvShape: [4, 2, 1, 4, 32, 32],
    olaTailLen: 300,
    voiceDim: 224,
  },
  chotu_tts_v0_1: {
    id: "chotu_tts_v0_1",
    modelUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.1/resolve/main/chotu_tts_v0_1_int8.zip",
    modelCacheKey: "https://huggingface.co/KingNish/Chotu-TTS-v0.1/resolve/main/chotu_tts_v0_1_int8.onnx",
    vocabUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.1/resolve/main/config.json",
    cacheName: "chotu-tts-v0.1-cache",
    modelName: "Chotu TTS v0.1 (INT8)",
    isZip: true,
    isV2Engine: false,
  },
};

function getModelConfig(modelId) {
  return MODEL_REGISTRY[modelId] || MODEL_REGISTRY[DEFAULT_MODEL_ID];
}

let activeModelId = null;
let currentSession = null;
let clonerSession = null;
let clonerModelId = null;

function f16ToF32(h) {
  const s = (h >> 15) & 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 0x1f) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

const _f32Buf = new ArrayBuffer(4);
const _f32View = new Float32Array(_f32Buf);
const _u32View = new Uint32Array(_f32Buf);
function f32ToF16(val) {
  _f32View[0] = val;
  const x = _u32View[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 112;
  let mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >>> (1 - exp);
    return sign + ((mant + 0x1000) >>> 13);
  }
  if (exp >= 31) return sign | 0x7c00 | (mant ? 1 : 0);
  return sign + (exp << 10) + ((mant + 0x1000) >>> 13);
}

const CRC32_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[i] = c >>> 0;
  }
  return t;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function parseChotuVP(arrayBuffer) {
  if (arrayBuffer.byteLength < 16) throw new Error("VoicePack too small");
  const dv = new DataView(arrayBuffer);
  if (dv.getUint8(0) !== 0x43 || dv.getUint8(1) !== 0x48 || dv.getUint8(2) !== 0x56 || dv.getUint8(3) !== 0x50) {
    throw new Error("Invalid VoicePack magic (expected CHVP)");
  }
  const version = dv.getUint8(4);
  if (version !== 1) throw new Error(`Unsupported VoicePack version: ${version}`);
  const dtype = dv.getUint8(5); // 0 = fp16, 1 = fp32
  const elemBytes = dtype === 0 ? 2 : dtype === 1 ? 4 : 0;
  if (!elemBytes) throw new Error(`Unsupported VoicePack dtype: ${dtype}`);
  const neededBytes = 16 + VP_TOTAL_FLOATS * elemBytes;
  if (arrayBuffer.byteLength < neededBytes) {
    throw new Error(`Truncated VoicePack: expected >= ${neededBytes} bytes, got ${arrayBuffer.byteLength}`);
  }
  const flat = new Float32Array(VP_TOTAL_FLOATS);
  let off = 16;
  if (dtype === 0) {
    for (let i = 0; i < VP_TOTAL_FLOATS; i++, off += 2) flat[i] = f16ToF32(dv.getUint16(off, true));
  } else {
    for (let i = 0; i < VP_TOTAL_FLOATS; i++, off += 4) flat[i] = dv.getFloat32(off, true);
  }
  let p = 0;
  const film_pack = flat.slice(p, (p += VP_FILM_LEN));
  const style_tokens = flat.slice(p, (p += VP_STYLE_LEN));
  const prosody_stats = flat.slice(p, (p += VP_PROSODY_LEN));
  const spk_id = flat.slice(p, (p += VP_SPK_LEN));
  return { film_pack, style_tokens, prosody_stats, spk_id };
}

function encodeChotuVP({ film_pack, style_tokens, prosody_stats, spk_id }) {
  const payloadBytes = VP_TOTAL_FLOATS * 2;
  const out = new Uint8Array(16 + payloadBytes);
  const dv = new DataView(out.buffer);
  out[0] = 0x43; out[1] = 0x48; out[2] = 0x56; out[3] = 0x50; // "CHVP"
  dv.setUint8(4, 1); // version 1
  dv.setUint8(5, 0); // dtype 0 = fp16
  dv.setUint16(6, 0, true); // flags
  dv.setUint32(8, payloadBytes, true);
  let off = 16;
  const writeArr = (arr, len) => {
    for (let i = 0; i < len; i++, off += 2) dv.setUint16(off, f32ToF16(arr[i] || 0), true);
  };
  writeArr(film_pack, VP_FILM_LEN);
  writeArr(style_tokens, VP_STYLE_LEN);
  writeArr(prosody_stats, VP_PROSODY_LEN);
  writeArr(spk_id, VP_SPK_LEN);
  dv.setUint32(12, crc32(out.subarray(16)), true);
  return out;
}

function disposeTensors(obj) {
  if (!obj) return;
  for (const val of Object.values(obj)) {
    if (val && typeof val.dispose === "function") {
      try { val.dispose(); } catch {}
    }
  }
}

// ORT sessions are not re-entrant: every run() goes through a single promise chain
let runQueue = Promise.resolve();
function runExclusive(fn) {
  const p = runQueue.then(() => fn());
  runQueue = p.catch(() => {});
  return p;
}

let vocabMap = null;
let vocabModelId = null;
let currentGenerationId = 0;
let isGenerating = false;

// Full-text G2P cache mapping `${modelId}::${trimmed}` -> { ipa, ids, tokChars, wordTokenRanges }
const g2pCache = new Map();
const MAX_G2P_CACHE_ENTRIES = 32;

// On-demand voice embedding cache: `${modelId}::${voiceId}` -> Float32Array(voiceDim)
const voiceCache = new Map();
// Dynamic voice index cache: modelId -> [{ id, name, file, bytes, rank, mean_f0_hz }]
const voiceIndexCache = new Map();

// Precomputed linear crossfade ramp (240 samples = 10ms at 24 kHz)
const CROSSFADE_SAMPLES = 240;
const CROSSFADE_ALPHA = new Float32Array(CROSSFADE_SAMPLES);
for (let i = 0; i < CROSSFADE_SAMPLES; i++) {
  CROSSFADE_ALPHA[i] = i / (CROSSFADE_SAMPLES - 1);
}

// Download helper with Cache API (caches uncompressed .onnx bytes under cacheKey)
async function fetchWithProgress(url, cacheName, onProgress, signal, cacheKey = url, { isZip = false, label = "model" } = {}) {
  let cache = null;
  try {
    cache = await caches.open(cacheName);
    const cachedResponse = await cache.match(cacheKey);
    if (cachedResponse) {
      onProgress(100, "Loaded from browser cache");
      return await cachedResponse.arrayBuffer();
    }
  } catch (e) {
    console.warn("Cache API warning:", e);
  }

  onProgress(0, `Streaming ${label} weights...`);
  const response = await fetch(url, { signal });
  if (!response.ok) {
    throw new Error(`Failed to download ${url}: ${response.statusText}`);
  }

  const contentLength = response.headers.get("content-length");
  const total = contentLength ? parseInt(contentLength, 10) : 0;
  let loaded = 0;

  const reader = response.body.getReader();
  let pre = total > 0 ? new Uint8Array(total) : null;
  const chunks = [];

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (pre && loaded + value.length <= total) {
      pre.set(value, loaded);
    } else {
      if (pre) {
        chunks.push(pre.subarray(0, loaded));
        pre = null;
      }
      chunks.push(value);
    }
    loaded += value.length;
    if (total > 0) {
      const pct = Math.round((loaded / total) * 100);
      onProgress(pct, `Downloading model weights: ${pct}% (${(loaded / 1048576).toFixed(2)} / ${(total / 1048576).toFixed(2)} MB)`);
    } else {
      onProgress(null, `Downloading model weights: ${(loaded / 1048576).toFixed(2)} MB`);
    }
  }

  let allChunks;
  if (pre && loaded === total) {
    allChunks = pre;
  } else {
    allChunks = new Uint8Array(loaded);
    let position = 0;
    for (const chunk of chunks) {
      allChunks.set(chunk, position);
      position += chunk.length;
    }
  }
  chunks.length = 0;
  pre = null;

  const onnxBytes = isZip ? await extractOnnxFromZip(allChunks) : allChunks;
  allChunks = null;

  if (cache) {
    try {
      const cacheResponse = new Response(onnxBytes, {
        headers: { "Content-Type": "application/octet-stream" },
      });
      await cache.put(cacheKey, cacheResponse);
    } catch (e) {
      console.warn("Cache put error:", e);
    }
  }

  return onnxBytes.buffer;
}

async function loadVocab(modelId = activeModelId || DEFAULT_MODEL_ID) {
  const cfg = getModelConfig(modelId);
  if (vocabMap && vocabModelId === cfg.id) return vocabMap;

  let cache = null;
  try {
    cache = await caches.open(cfg.cacheName);
    const cachedResponse = await cache.match(cfg.vocabUrl);
    if (cachedResponse) {
      const json = await cachedResponse.json();
      const nextVocab = json.vocab || json;
      if (vocabModelId && vocabModelId !== cfg.id) g2pCache.clear();
      vocabMap = nextVocab;
      vocabModelId = cfg.id;
      return vocabMap;
    }
  } catch (e) {
    console.warn("Vocab cache warning:", e);
  }

  const res = await fetch(cfg.vocabUrl);
  if (!res.ok) {
    throw new Error(`Failed to fetch vocab: ${res.statusText}`);
  }
  if (cache) {
    try {
      await cache.put(cfg.vocabUrl, res.clone());
    } catch (e) {
      console.warn("Vocab cache put error:", e);
    }
  }
  const json = await res.json();
  const nextVocab = json.vocab || json;
  if (vocabModelId && vocabModelId !== cfg.id) g2pCache.clear();
  vocabMap = nextVocab;
  vocabModelId = cfg.id;
  return vocabMap;
}

async function loadVoiceIndex(cfg) {
  if (!cfg.dynamicVoices || !cfg.voiceBaseUrl) return null;
  if (voiceIndexCache.has(cfg.id)) return voiceIndexCache.get(cfg.id);

  const url = `${cfg.voiceBaseUrl}/index.json`;
  let json = null;
  let cache = null;
  try {
    cache = await caches.open(cfg.cacheName);
    const cachedResponse = await cache.match(url);
    if (cachedResponse) {
      json = await cachedResponse.json();
    }
  } catch (e) {
    console.warn("Voice index cache warning:", e);
  }

  if (!json) {
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Failed to fetch voice index: ${res.statusText}`);
    }
    if (cache) {
      try {
        await cache.put(url, res.clone());
      } catch (e) {
        console.warn("Voice index cache put error:", e);
      }
    }
    json = await res.json();
  }

  const defaultExt = cfg.isVoicePack ? ".chotuvp" : ".bin";
  const rawList = Array.isArray(json?.voices) ? json.voices : Array.isArray(json) ? json : [];
  const voices = rawList
    .map((entry, idx) => {
      if (typeof entry === "string") {
        const id = entry.replace(/\.(bin|chotuvp)$/i, "");
        return { id, name: id, file: `${id}${defaultExt}`, bytes: null, rank: idx, mean_f0_hz: null };
      }
      const id = entry?.id || entry?.name || (entry?.file ? entry.file.replace(/\.(bin|chotuvp)$/i, "") : "");
      if (!id) return null;
      return {
        id,
        name: entry.name || id,
        file: entry.file || `${id}${defaultExt}`,
        bytes: entry.bytes ?? null,
        rank: typeof entry.rank === "number" ? entry.rank : idx,
        mean_f0_hz: typeof entry.mean_f0_hz === "number" ? entry.mean_f0_hz : null,
      };
    })
    .filter(Boolean);

  voiceIndexCache.set(cfg.id, voices);
  return voices;
}

async function loadVoice(voiceId = "af_heart", modelId = activeModelId || DEFAULT_MODEL_ID) {
  const cfg = getModelConfig(modelId);
  const indexList = voiceIndexCache.get(cfg.id);
  const fallbackId = cfg.dynamicVoices ? indexList?.[0]?.id || "af_heart" : "af_heart";
  const safeId = voiceId || fallbackId;
  const cacheKey = `${cfg.id}::${safeId}`;
  if (voiceCache.has(cacheKey)) return voiceCache.get(cacheKey);

  const indexEntry = indexList?.find((v) => v.id === safeId);
  const fileName = indexEntry?.file || `${safeId}${cfg.isVoicePack ? ".chotuvp" : ".bin"}`;
  const url = `${cfg.voiceBaseUrl}/${fileName}`;

  let cache = null;
  let buffer = null;
  try {
    cache = await caches.open(cfg.cacheName);
    const cachedResponse = await cache.match(url);
    if (cachedResponse) {
      buffer = await cachedResponse.arrayBuffer();
    }
  } catch (e) {
    console.warn("Voice cache warning:", e);
  }

  if (!buffer) {
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Failed to load voice "${safeId}": ${res.statusText}`);
    }
    if (cache) {
      try {
        await cache.put(url, res.clone());
      } catch (e) {
        console.warn("Voice cache put error:", e);
      }
    }
    buffer = await res.arrayBuffer();
  }

  if (cfg.isVoicePack) {
    const pack = parseChotuVP(buffer);
    voiceCache.set(cacheKey, pack);
    return pack;
  }

  const voiceDim = cfg.voiceDim || 224;
  const vec = new Float32Array(buffer);
  if (vec.length !== voiceDim) {
    throw new Error(`Invalid voice vector "${safeId}": expected ${voiceDim} floats, got ${vec.length}`);
  }
  voiceCache.set(cacheKey, vec);
  return vec;
}

async function loadClonerSession(cfg) {
  if (!cfg.clonerUrl) throw new Error(`Model ${cfg.id} does not support voice cloning`);
  if (clonerSession && clonerModelId === cfg.id) return clonerSession;

  self.postMessage({
    status: "cloning_progress",
    progress: 0,
    text: "Loading voice cloner...",
  });

  const clonerBuf = await fetchWithProgress(
    cfg.clonerUrl,
    cfg.cacheName,
    (pct, text) => {
      self.postMessage({ status: "cloning_progress", progress: pct, text });
    },
    undefined,
    cfg.clonerCacheKey || cfg.clonerUrl,
    { isZip: false, label: "voice cloner" }
  );

  self.postMessage({
    status: "cloning_progress",
    progress: 95,
    text: "Compiling voice cloner...",
  });

  await runExclusive(async () => {
    const oldCloner = clonerSession;
    clonerSession = await createSession(clonerBuf);
    clonerModelId = cfg.id;
    if (oldCloner) {
      try { await oldCloner.release?.(); } catch {}
    }
  });

  return clonerSession;
}

async function cloneVoice({ pcm16k, name = "__cloned__", modelId = "chotu_tts_v0_6" }) {
  const cfg = getModelConfig(modelId);
  if (!cfg.clonerUrl) {
    throw new Error(`Model ${cfg.id} does not support voice cloning`);
  }
  const raw = pcm16k instanceof Float32Array ? pcm16k : new Float32Array(pcm16k);
  if (!raw || raw.length === 0) {
    throw new Error("Empty audio sample for voice cloning");
  }

  const minSamples = Math.round(1.5 * CLONER_SAMPLE_RATE); // 1.5s
  const maxSamples = 10 * CLONER_SAMPLE_RATE; // 10s
  let clipped;
  if (raw.length > maxSamples) {
    clipped = raw.subarray(0, maxSamples);
  } else if (raw.length < minSamples) {
    clipped = new Float32Array(minSamples);
    clipped.set(raw, 0);
  } else {
    clipped = raw;
  }

  const session = await loadClonerSession(cfg);
  self.postMessage({
    status: "cloning_progress",
    progress: 98,
    text: "Extracting voiceprint...",
  });

  const audioTensor = new ort.Tensor("float32", clipped, [1, clipped.length]);
  let results = null;
  let ms = 0;
  try {
    results = await runExclusive(async () => {
      const t0 = performance.now();
      const out = await session.run({ audio: audioTensor });
      ms = Math.round((performance.now() - t0) * 10) / 10;
      return out;
    });

    const pack = {
      film_pack: Float32Array.from(results.film_pack.data),
      style_tokens: Float32Array.from(results.style_tokens.data),
      prosody_stats: Float32Array.from(results.prosody_stats.data),
      spk_id: Float32Array.from(results.spk_id.data),
    };

    const voiceKey = name || "__cloned__";
    voiceCache.set(`${cfg.id}::${voiceKey}`, pack);
    const packBytes = encodeChotuVP(pack);

    self.postMessage(
      {
        type: "cloned",
        status: "cloned",
        name: voiceKey,
        ms,
        packBytes,
      },
      [packBytes.buffer]
    );
  } finally {
    audioTensor.dispose();
    disposeTensors(results);
  }
}

async function loadModelBytes(modelId = activeModelId || DEFAULT_MODEL_ID, onProgress = () => {}) {
  const cfg = getModelConfig(modelId);
  return fetchWithProgress(cfg.modelUrl, cfg.cacheName, onProgress, undefined, cfg.modelCacheKey, {
    isZip: cfg.isZip,
    label: cfg.modelName,
  });
}

async function createSession(buffer) {
  return ort.InferenceSession.create(buffer, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
    enableCpuMemArena: false,
    enableMemPattern: false,
  });
}

function createV2InitialStates(cfg) {
  const decKvShape = cfg.decKvShape;
  const decKvLen = decKvShape.reduce((acc, d) => acc * d, 1);
  const olaTailLen = cfg.olaTailLen;
  return {
    enc_kv: new ort.Tensor("float32", new Float32Array(4 * 2 * 1 * 4 * 24 * 24), [4, 2, 1, 4, 24, 24]),
    dec_kv: new ort.Tensor("float32", new Float32Array(decKvLen), decKvShape),
    enc_pos: new ort.Tensor("int64", new BigInt64Array([0n]), [1]),
    dec_pos: new ort.Tensor("int64", new BigInt64Array([0n]), [1]),
    stem_buf: new ort.Tensor("float32", new Float32Array(1 * 75 * 3), [1, 75, 3]),
    conv_buf: new ort.Tensor("float32", new Float32Array(1 * 120 * 48), [1, 120, 48]),
    phase_state: new ort.Tensor("float32", new Float32Array(1), [1]),
    ola_tail: new ort.Tensor("float32", new Float32Array(olaTailLen), [1, olaTailLen]),
    noise_pos: new ort.Tensor("int64", new BigInt64Array([0n]), [1]),
  };
}

let initInFlight = null;
let initTargetModelId = null;

async function initEngine(requestedModelId = activeModelId || DEFAULT_MODEL_ID) {
  const cfg = getModelConfig(requestedModelId);

  if (currentSession && activeModelId === cfg.id && !initInFlight) {
    const voices = cfg.dynamicVoices ? await loadVoiceIndex(cfg) : null;
    self.postMessage({
      status: "ready",
      device: "wasm",
      model: activeModelId,
      modelName: cfg.modelName,
      ...(voices ? { voices } : {}),
    });
    return;
  }

  if (initInFlight && initTargetModelId === cfg.id) {
    await initInFlight;
    return;
  }

  // Wait for any previous load to finish before switching (loop prevents concurrent loads)
  while (initInFlight) {
    try { await initInFlight; } catch {}
  }
  if (currentSession && activeModelId === cfg.id) return;

  initTargetModelId = cfg.id;
  initInFlight = doInitEngine(cfg);
  try {
    await initInFlight;
  } finally {
    initInFlight = null;
    initTargetModelId = null;
  }
}

async function doInitEngine(cfg) {
  // Cancel any in-flight generation before switching models
  currentGenerationId++;
  isGenerating = false;

  const switchingVocab = activeModelId !== null && activeModelId !== cfg.id;
  if (switchingVocab) {
    g2pCache.clear();
  }

  self.postMessage({
    status: "loading",
    device: "wasm",
    model: cfg.id,
    modelName: cfg.modelName,
    progress: 0,
    text: `Preparing ${cfg.modelName} on WASM SIMD...`,
  });

  // Release previous session inside runExclusive before loading new model bytes
  if (currentSession) {
    await runExclusive(async () => {
      const oldSession = currentSession;
      currentSession = null;
      activeModelId = null;
      if (oldSession) {
        try { await oldSession.release?.(); } catch (e) { console.warn("Old session release failed:", e); }
      }
    });
  }

  let [, modelBuffer, voices] = await Promise.all([
    loadVocab(cfg.id),
    loadModelBytes(cfg.id, (pct, text) => {
      self.postMessage({
        status: "download_progress",
        model: cfg.id,
        progress: pct,
        text,
      });
    }),
    cfg.dynamicVoices ? loadVoiceIndex(cfg) : Promise.resolve(null),
  ]);

  self.postMessage({
    status: "loading",
    progress: 92,
    text: "Compiling neural graph kernels for WASM SIMD...",
  });

  await runExclusive(async () => {
    const oldSession = currentSession;
    currentSession = await createSession(modelBuffer);
    activeModelId = cfg.id;
    if (oldSession) {
      try { await oldSession.release?.(); } catch (e) { console.warn("Old session release failed:", e); }
    }
  });
  modelBuffer = null;

  // Warm-up: force WASM kernel compilation + G2P load now so first synthesis has ultra-low TTFA
  self.postMessage({
    status: "loading",
    progress: 98,
    text: cfg.isV2Engine
      ? `Warming up ${cfg.modelName} streaming engine...`
      : "Warming up Wait-2 streaming engine...",
  });
  try {
    if (cfg.isV2Engine) {
      await warmupSessionV2(cfg);
    } else {
      await warmupSessionV1();
    }
  } catch (e) {
    console.warn("Warm-up skipped:", e);
  }

  self.postMessage({
    status: "ready",
    device: "wasm",
    model: activeModelId,
    modelName: cfg.modelName,
    ...(voices ? { voices } : {}),
  });
}

async function warmupSessionV2(cfg) {
  // Preload eSpeak-NG G2P in parallel with dummy ORT warmup
  const g2pWarm = phonemize("hi").catch(() => {});

  const voiceFeeds = cfg.isVoicePack
    ? {
        film_pack: new ort.Tensor("float32", new Float32Array(VP_FILM_LEN), [1, VP_FILM_LEN]),
        style_tokens: new ort.Tensor("float32", new Float32Array(VP_STYLE_LEN), [1, 8, 192]),
        prosody_stats: new ort.Tensor("float32", new Float32Array(VP_PROSODY_LEN), [1, VP_PROSODY_LEN]),
      }
    : {
        voice_vec: new ort.Tensor("float32", new Float32Array(cfg.voiceDim || 224), [1, cfg.voiceDim || 224]),
      };
  const dummyChunk = new ort.Tensor("int64", new BigInt64Array([50n, 156n, 25n, 16n, 50n, 156n, 25n, 4n]), [1, 8]);
  const dummyCommit = new ort.Tensor("int64", new BigInt64Array([4n]), [1]);

  try {
    for (let i = 0; i < 2; i++) {
      const states = createV2InitialStates(cfg);
      const feeds = {
        phoneme_chunk: dummyChunk,
        ...voiceFeeds,
        commit_len: dummyCommit,
        ...states,
      };
      let results = null;
      try {
        results = await runExclusive(() => currentSession.run(feeds));
      } finally {
        disposeTensors(states);
        disposeTensors(results);
      }
    }
  } finally {
    disposeTensors(voiceFeeds);
    dummyChunk.dispose();
    dummyCommit.dispose();
  }

  await g2pWarm;
}

async function warmupSessionV1() {
  const vocab = await loadVocab("chotu_tts_v0_1");
  const rawPs = await phonemize("hi");
  const ps = toMisaki(rawPs);
  const { idsFull } = buildTokenSequence(ps, vocab);

  const feeds = {
    input_ids: new ort.Tensor("int64", idsFull, [1, idsFull.length]),
    speed: new ort.Tensor("float32", new Float32Array([1.0]), [1]),
    num_dec_loops: new ort.Tensor("int64", new BigInt64Array([4n]), [1]),
    tok_start: new ort.Tensor("int64", new BigInt64Array([0n]), [1]),
    tok_end: new ort.Tensor("int64", new BigInt64Array([BigInt(idsFull.length)]), [1]),
    frame_start: new ort.Tensor("int64", new BigInt64Array([0n]), [1]),
    frame_end: new ort.Tensor("int64", new BigInt64Array([4n]), [1]),
    kv1_cache_in: new ort.Tensor("float32", new Float32Array(0), [2, 1, 2, 0, 32]),
    kv2_cache_in: new ort.Tensor("float32", new Float32Array(0), [2, 2, 1, 2, 0, 32]),
    conv_cache_in: new ort.Tensor("float32", new Float32Array(36 * 1 * 4 * 256), [36, 1, 4, 256]),
    f0_prev2_in: new ort.Tensor("float32", new Float32Array([140.0, 140.0, 140.0, 140.0]), [1, 4]),
    c0_in: new ort.Tensor("float32", new Float32Array([0.0]), [1]),
  };

  let results = null;
  try {
    results = await runExclusive(() => currentSession.run(feeds));
  } finally {
    disposeTensors(feeds);
    disposeTensors(results);
  }
}

function buildTokenSequence(misakiPhonemes, vocab) {
  const tokChars = ["<BOS>"];
  const ids = [0n];
  for (const ch of misakiPhonemes) {
    if (ch in vocab) {
      tokChars.push(ch);
      ids.push(BigInt(vocab[ch]));
    }
  }
  tokChars.push("<EOS>");
  ids.push(0n);
  return {
    tokChars,
    idsFull: BigInt64Array.from(ids),
  };
}

/**
 * Slice a [..., W_out, 32] flattened Float32Array along the frame dimension:
 * - If trimLast is true, drops the final lookahead frame (`W_eff = W_out - 1`)
 * - Keeps at most the last `maxFrames` (64) frames
 */
function sliceKvCache(data, outerCount, wOut, trimLast = false, maxFrames = 64) {
  const wEff = Math.max(0, trimLast ? wOut - 1 : wOut);
  const wKeep = Math.min(maxFrames, wEff);
  const fStart = wEff - wKeep;
  const featDim = 32;
  const out = new Float32Array(outerCount * wKeep * featDim);
  if (wKeep === 0) {
    return { data: out, wPast: 0 };
  }
  const srcBlockStride = wOut * featDim;
  const dstBlockStride = wKeep * featDim;
  const srcFrameOffset = fStart * featDim;
  for (let b = 0; b < outerCount; b++) {
    const srcStart = b * srcBlockStride + srcFrameOffset;
    const sub = data.subarray(srcStart, srcStart + dstBlockStride);
    out.set(sub, b * dstBlockStride);
  }
  return { data: out, wPast: wKeep };
}

/**
 * Slice `conv_cache_out` of shape `[36, 1, 5, 256]` into `[36, 1, 4, 256]`:
 * - If hasLookahead is true, keeps frames `0..4` (`[:, :, :4, :]`)
 * - Else keeps frames `1..5` (`[:, :, 1:5, :]`)
 */
function sliceConvCache(data, hasLookahead) {
  const outerBlocks = 36;
  const inFrames = 5;
  const outFrames = 4;
  const channels = 256;
  const out = new Float32Array(outerBlocks * outFrames * channels);
  const fOffset = hasLookahead ? 0 : 1;
  const srcStride = inFrames * channels;
  const dstStride = outFrames * channels;
  const srcOffset = fOffset * channels;
  for (let b = 0; b < outerBlocks; b++) {
    const start = b * srcStride + srcOffset;
    out.set(data.subarray(start, start + dstStride), b * dstStride);
  }
  return out;
}

async function runStepSession(feeds) {
  return runExclusive(async () => {
    try {
      return await currentSession.run(feeds);
    } catch (err) {
      if (!/Session already started|session.*(released|invalid)/i.test(err?.message || "")) {
        throw err;
      }
      console.warn("Session unhealthy, recreating:", err);
      const broken = currentSession;
      const modelBuffer = await loadModelBytes(activeModelId || DEFAULT_MODEL_ID);
      currentSession = await createSession(modelBuffer);
      try { await broken?.release?.(); } catch {}
      return await currentSession.run(feeds);
    }
  });
}

const PAUSE_PUNC_SET = new Set([" ", ";", ":", ",", ".", "!", "?", "—", "…", '"', "“", "”", "(", ")", "«", "»"]);

/**
 * Converts full input text into phoneme tokens (`{ ipa, ids, tokChars, wordTokenRanges }`)
 * in a single pass without splitting into sentences.
 */
async function textToPhonemeTokens(text, modelId = activeModelId || DEFAULT_MODEL_ID) {
  const cfg = getModelConfig(modelId);
  const includeBosEos = cfg.id === "chotu_tts_v0_1";
  const trimmed = (text || "").trim();
  if (!trimmed) {
    return {
      ipa: "",
      ids: includeBosEos ? new BigInt64Array([0n, 0n]) : new BigInt64Array(0),
      tokChars: includeBosEos ? ["<BOS>", "<EOS>"] : [],
      wordTokenRanges: [],
    };
  }

  const cacheKey = `${cfg.id}::${trimmed}`;
  if (g2pCache.has(cacheKey)) {
    const cached = g2pCache.get(cacheKey);
    g2pCache.delete(cacheKey);
    g2pCache.set(cacheKey, cached);
    return cached;
  }

  const [vocab, { ps, words }] = await Promise.all([loadVocab(cfg.id), phonemizeWords(trimmed)]);

  const tokChars = includeBosEos ? ["<BOS>"] : [];
  const idsList = includeBosEos ? [0n] : [];
  const rawPsUnits = [];
  let curUnitStart = null;
  let curUnitChars = "";

  for (const ch of ps) {
    if (ch in vocab) {
      const tokIdx = idsList.length;
      tokChars.push(ch);
      idsList.push(BigInt(vocab[ch]));
      if (!PAUSE_PUNC_SET.has(ch)) {
        if (curUnitStart === null) {
          curUnitStart = tokIdx;
          curUnitChars = ch;
        } else {
          curUnitChars += ch;
        }
      } else if (curUnitStart !== null) {
        rawPsUnits.push({ tokStart: curUnitStart, tokEnd: tokIdx, chars: curUnitChars });
        curUnitStart = null;
        curUnitChars = "";
      }
    }
  }
  if (curUnitStart !== null) {
    rawPsUnits.push({ tokStart: curUnitStart, tokEnd: idsList.length, chars: curUnitChars });
  }

  // Expand eSpeak coarticulated preposition+article contractions (e.g. "ɪnðə" -> "ɪn" + "ðə")
  const totalExpectedUnits = words.reduce((acc, w) => acc + (w.unitCount || 1), 0);
  const psUnits = [];
  let deficit = totalExpectedUnits - rawPsUnits.length;
  for (const u of rawPsUnits) {
    const m = deficit > 0 ? u.chars.match(/^(ɪn|tə|əv|ɒn|ɔn|æt|fɔɹ|fə|wɪð)(ð[əɪi])$/) : null;
    if (m && u.tokEnd - u.tokStart >= 2) {
      const splitTok = u.tokStart + m[1].length;
      psUnits.push({ tokStart: u.tokStart, tokEnd: splitTok, chars: m[1] });
      psUnits.push({ tokStart: splitTok, tokEnd: u.tokEnd, chars: m[2] });
      deficit--;
    } else {
      psUnits.push(u);
    }
  }

  const exactUnitMatch = psUnits.length > 0 && totalExpectedUnits === psUnits.length;
  let unitCursor = 0;
  const totalPhWeight = words.reduce((acc, w) => acc + (w.phonemeWeight || 1), 0) || 1;
  let cumPhWeight = 0;
  const defaultTokStart = includeBosEos ? 1 : 0;

  const wordTokenRanges = words.map((w, wIdx) => {
    let wordTokStart = defaultTokStart;
    let wordTokEnd = Math.max(defaultTokStart + 1, idsList.length);

    if (exactUnitMatch) {
      const count = Math.max(1, w.unitCount || 1);
      const firstU = psUnits[Math.min(unitCursor, psUnits.length - 1)];
      const lastU = psUnits[Math.min(unitCursor + count - 1, psUnits.length - 1)];
      wordTokStart = firstU.tokStart;
      wordTokEnd = lastU.tokEnd;
      unitCursor += count;
    } else if (psUnits.length === words.length) {
      wordTokStart = psUnits[wIdx].tokStart;
      wordTokEnd = psUnits[wIdx].tokEnd;
    } else if (psUnits.length > 0) {
      const wWeight = w.phonemeWeight || 1;
      const startRatio = cumPhWeight / totalPhWeight;
      const endRatio = (cumPhWeight + wWeight) / totalPhWeight;
      const uStart = Math.min(psUnits.length - 1, Math.floor(startRatio * psUnits.length));
      const uEnd = Math.min(
        psUnits.length - 1,
        Math.max(uStart, Math.ceil(endRatio * psUnits.length) - 1)
      );
      wordTokStart = psUnits[uStart].tokStart;
      wordTokEnd = psUnits[uEnd].tokEnd;
    }
    cumPhWeight += w.phonemeWeight || 1;

    return {
      wordIndex: wIdx,
      text: w.text,
      charStart: w.charStart,
      charEnd: w.charEnd,
      hasPunc: w.hasPunc,
      tokStart: wordTokStart,
      tokEnd: Math.max(wordTokStart + 1, wordTokEnd),
    };
  });

  if (includeBosEos) {
    tokChars.push("<EOS>");
    idsList.push(0n);
  }

  const entry = {
    ipa: ps,
    ids: BigInt64Array.from(idsList),
    tokChars,
    wordTokenRanges,
  };

  if (g2pCache.size >= MAX_G2P_CACHE_ENTRIES) {
    const oldestKey = g2pCache.keys().next().value;
    g2pCache.delete(oldestKey);
  }
  g2pCache.set(cacheKey, entry);
  return entry;
}

async function generateV2({ text, voiceId, genId, t0, cfg }) {
  const trimmedText = text.trim();
  const [g2pEntry, voiceData] = await Promise.all([
    textToPhonemeTokens(trimmedText, cfg.id),
    loadVoice(voiceId, cfg.id),
  ]);
  if (genId !== currentGenerationId) return;

  const {
    ids: idsFull,
    tokChars,
    wordTokenRanges = [],
  } = g2pEntry;
  const L = idsFull.length;

  if (L === 0) {
    throw new Error("Could not extract any valid phonemes from input text.");
  }

  const voiceFeeds = cfg.isVoicePack
    ? {
        film_pack: new ort.Tensor("float32", voiceData.film_pack, [1, VP_FILM_LEN]),
        style_tokens: new ort.Tensor("float32", voiceData.style_tokens, [1, 8, 192]),
        prosody_stats: new ort.Tensor("float32", voiceData.prosody_stats, [1, VP_PROSODY_LEN]),
      }
    : {
        voice_vec: new ort.Tensor("float32", voiceData, [1, cfg.voiceDim || 224]),
      };
  let states = createV2InitialStates(cfg);

  const allPcmChunks = [];
  const tokTimeStart = new Float32Array(L);
  const tokTimeEnd = new Float32Array(L);
  let wordTimings = [];
  let metaSent = false;
  let ttfaMs = null;
  let emittedAudioSec = 0;
  let pos = 0;
  let chunkIdx = 0;

  try {
    while (pos < L) {
      await new Promise((r) => setTimeout(r, 0));
      if (genId !== currentGenerationId) return;

      const commit = Math.min(chunkIdx === 0 ? 4 : 64, L - pos);
      const lookahead = chunkIdx === 0 ? 4 : 8;
      const end = Math.min(L, pos + commit + lookahead);
      const chunkSlice = idsFull.subarray(pos, end);

      const phonemeTensor = new ort.Tensor("int64", chunkSlice, [1, chunkSlice.length]);
      const commitTensor = new ort.Tensor("int64", new BigInt64Array([BigInt(commit)]), [1]);
      const prevStates = states;

      const feeds = {
        phoneme_chunk: phonemeTensor,
        ...voiceFeeds,
        commit_len: commitTensor,
        ...prevStates,
      };

      let results = null;
      let stepMs = 0;
      try {
        const tStep0 = performance.now();
        results = await runStepSession(feeds);
        stepMs = performance.now() - tStep0;
      } finally {
        phonemeTensor.dispose();
        commitTensor.dispose();
      }

      // Swap state tensors immediately so previous states are disposed cleanly
      states = {
        enc_kv: results.new_enc_kv,
        dec_kv: results.new_dec_kv,
        enc_pos: results.new_enc_pos,
        dec_pos: results.new_dec_pos,
        stem_buf: results.new_stem_buf,
        conv_buf: results.new_conv_buf,
        phase_state: results.new_phase_state,
        ola_tail: results.new_ola_tail,
        noise_pos: results.new_noise_pos,
      };
      disposeTensors(prevStates);

      const audioOut = results.audio_chunk;
      const audioData = audioOut.data;
      const rawChunk = new Float32Array(audioData.length);
      for (let i = 0; i < audioData.length; i++) {
        const v = audioData[i];
        rawChunk[i] = v < -1.0 ? -1.0 : v > 1.0 ? 1.0 : v;
      }
      try { audioOut.dispose(); } catch {}

      if (genId !== currentGenerationId) return;

      allPcmChunks.push(rawChunk);

      const nowPerf = performance.now();
      if (ttfaMs === null) {
        ttfaMs = nowPerf - t0;
      }

      const durationSec = rawChunk.length / SAMPLE_RATE;
      const chunkDurMs = durationSec * 1000.0;
      const chunkFrames = Math.max(1, Math.round(rawChunk.length / 600));
      const rtf = chunkDurMs / Math.max(stepMs, 0.1);

      // Map committed token range [pos, pos + commit) proportionally across emitted audio duration
      const tokenDur = commit > 0 ? durationSec / commit : 0;
      for (let i = 0; i < commit; i++) {
        const t = pos + i;
        tokTimeStart[t] = emittedAudioSec + i * tokenDur;
        tokTimeEnd[t] = emittedAudioSec + (i + 1) * tokenDur;
      }
      emittedAudioSec += durationSec;
      const resolvedTokEnd = pos + commit;
      const avgSecPerTok = emittedAudioSec / Math.max(1, resolvedTokEnd);

      wordTimings = [];
      for (let wi = 0; wi < wordTokenRanges.length; wi++) {
        const w = wordTokenRanges[wi];
        let startSec;
        let endSec;
        if (w.tokStart < resolvedTokEnd) {
          startSec = wi === 0 ? 0 : tokTimeStart[Math.min(w.tokStart, resolvedTokEnd - 1)];
          const endTok = Math.min(w.tokEnd - 1, resolvedTokEnd - 1);
          const rawEndSec = Math.max(startSec + 0.01, tokTimeEnd[endTok]);
          const nextW = wi + 1 < wordTokenRanges.length ? wordTokenRanges[wi + 1] : null;
          endSec =
            nextW && nextW.tokStart < resolvedTokEnd
              ? Math.max(rawEndSec, tokTimeStart[nextW.tokStart])
              : rawEndSec;
        } else {
          startSec = wi > 0 ? wordTimings[wi - 1].end : emittedAudioSec;
          endSec = startSec + Math.max(0.02, (w.tokEnd - w.tokStart) * avgSecPerTok);
        }
        wordTimings.push({
          wordIndex: w.wordIndex,
          charStart: w.charStart,
          charEnd: w.charEnd,
          start: startSec,
          end: endSec,
        });
      }

      if (!metaSent) {
        metaSent = true;
        self.postMessage({
          status: "meta",
          genId,
          tokens: tokChars,
          totalTokens: L,
          encMs: Math.round(stepMs * 10) / 10,
          chunkFrames,
          wordTimings,
        });
      }

      const chunkCopy = rawChunk.slice();
      self.postMessage(
        {
          status: "chunk",
          genId,
          chunkIndex: chunkIdx,
          chunkFrames,
          stepMs: Math.round(stepMs * 10) / 10,
          chunkDurMs: Math.round(chunkDurMs * 10) / 10,
          rtf: Math.round(rtf * 10) / 10,
          wordTimings,
          audioChunk: chunkCopy,
          durationSec,
          ttfaMs,
        },
        [chunkCopy.buffer]
      );

      pos += commit;
      chunkIdx++;
    }
  } finally {
    disposeTensors(states);
    disposeTensors(voiceFeeds);
  }

  if (genId !== currentGenerationId) return;

  const totalLen = allPcmChunks.reduce((acc, c) => acc + c.length, 0);
  const fullAudio = new Float32Array(totalLen);
  let offset = 0;
  for (const c of allPcmChunks) {
    fullAudio.set(c, offset);
    offset += c.length;
  }

  const elapsedMs = performance.now() - t0;
  const durationSec = totalLen / SAMPLE_RATE;
  const rtfx = durationSec / Math.max(elapsedMs / 1000, 0.001);

  const wavBlob = writeWavHeader(fullAudio, SAMPLE_RATE);
  const audioUrl = URL.createObjectURL(wavBlob);

  self.postMessage({
    status: "complete",
    genId,
    audio: audioUrl,
    rawAudio: fullAudio,
    text,
    durationSec,
    elapsedMs,
    ttfaMs: ttfaMs ?? elapsedMs,
    rtfx,
    totalChunks: chunkIdx,
    wordTimings,
    device: "wasm",
    model: activeModelId,
  });
}

// On startup: report defaults so the main thread can drive preloading
self.postMessage({
  status: "idle",
  defaultDevice: "wasm",
  defaultModel: DEFAULT_MODEL_ID,
});

self.addEventListener("message", async (e) => {
  const data = e.data;
  if (!data || !data.type) return;

  if (data.type === "stop") {
    currentGenerationId++;
    isGenerating = false;
    return;
  }

  if (data.type === "load" || data.type === "load_model" || data.type === "switch_config") {
    const requestedModelId = data.modelId || data.model || activeModelId || DEFAULT_MODEL_ID;
    try {
      await initEngine(requestedModelId);
    } catch (err) {
      self.postMessage({ status: "error", error: err.message || String(err) });
    }
    return;
  }

  if (data.type === "prefetch" || data.type === "prewarm") {
    const targetText = (data.text || data.sentence || "").trim();
    if (!targetText || isGenerating) return;
    try {
      const { ipa } = await textToPhonemeTokens(targetText, activeModelId || DEFAULT_MODEL_ID);
      self.postMessage({
        status: "prefetched",
        type: "prefetched",
        text: targetText,
        ipa,
      });
    } catch {}
    return;
  }

  if (data.type === "clone") {
    try {
      await cloneVoice({
        pcm16k: data.pcm16k,
        name: data.name || "__cloned__",
        modelId: data.modelId || activeModelId || "chotu_tts_v0_6",
      });
    } catch (err) {
      console.error("Voice clone error:", err);
      self.postMessage({
        type: "clone_error",
        status: "clone_error",
        error: err.message || String(err),
      });
    }
    return;
  }

  if (data.type === "generate" || data.type === "synthesize") {
    const {
      text,
      speed = 1.0,
      numDecLoops = 4,
      modelId,
      model,
      voice,
      voiceId,
    } = data;

    if (!text || !text.trim()) {
      self.postMessage({ status: "error", error: "Please enter some text." });
      return;
    }

    const requestedModelId = modelId || model || activeModelId || DEFAULT_MODEL_ID;
    if (!currentSession || activeModelId !== requestedModelId) {
      try {
        await initEngine(requestedModelId);
      } catch (err) {
        self.postMessage({ status: "error", error: err.message || String(err) });
        return;
      }
    }

    const genId = ++currentGenerationId;
    isGenerating = true;
    self.postMessage({ status: "generating_start", genId });
    const t0 = performance.now();

    try {
      const cfg = getModelConfig(activeModelId);
      if (cfg.isV2Engine) {
        const defaultVoiceId = cfg.dynamicVoices
          ? voiceIndexCache.get(cfg.id)?.[0]?.id || "af_heart"
          : "af_heart";
        await generateV2({
          text,
          voiceId: voiceId || voice || defaultVoiceId,
          genId,
          t0,
          cfg,
        });
        return;
      }

      const trimmedText = text.trim();
      const g2pEntry = await textToPhonemeTokens(trimmedText, "chotu_tts_v0_1");
      if (genId !== currentGenerationId) return;

      const {
        ids: idsFull,
        tokChars,
        wordTokenRanges = [],
      } = g2pEntry;
      const T_total = idsFull.length;

      if (T_total <= 2) {
        throw new Error("Could not extract any valid phonemes from input text.");
      }

      const speedTensor = new ort.Tensor("float32", new Float32Array([speed]), [1]);
      const loopsCount = Math.max(1, Math.min(10, Math.round(numDecLoops)));
      const loopsTensor = new ort.Tensor("int64", new BigInt64Array([BigInt(loopsCount)]), [1]);

      // Persistent Stateful Caches across all token windows & frame chunks
      let kv1Data = new Float32Array(0);
      let kv1Past = 0;
      let kv2Data = new Float32Array(0);
      let kv2Past = 0;
      let convData = new Float32Array(36 * 1 * 4 * 256);
      let f0Prev2Data = new Float32Array([140.0, 140.0, 140.0, 140.0]);
      let c0Data = new Float32Array([0.0]);

      let prevTailPcm = null;
      let ttfaMs = null;
      let tokA = 0;
      let globalFCur = 0;
      let chunkIdx = 0;
      let emittedAudioMs = 0;
      let firstChunkWallTime = null;
      let minDynamicChunkFrames = 4;
      let maxDynamicChunkFrames = 4;
      const allPcmChunks = [];
      let metaSent = false;

      const tokFrameStart = new Int32Array(T_total);
      const tokFrameEnd = new Int32Array(T_total);
      let resolvedTokEnd = 0;
      let wordTimings = [];
      let fLocal = 0;
      const knownDurFrames = new Int32Array(T_total).fill(3);

      // Unbounded dynamic chunk granularity: starts at 4 frames (100ms) for minimum TTFA,
      // and increases by +16 frames on each chunk with NO upper cap (4, 20, 36, 52, ...)
      const selectDynamicChunkFrames = () => 4 + chunkIdx * 16;

      try {
      while (tokA < T_total) {
        await new Promise((r) => setTimeout(r, 0));
        if (genId !== currentGenerationId) return;

        const stepChunkFrames = selectDynamicChunkFrames();
        const minNeededTokens = chunkIdx === 0 ? 4 : Math.ceil((fLocal + stepChunkFrames + 6) / 1.5);
        const winTokens = Math.min(256, Math.max(4 + chunkIdx * 8, minNeededTokens));
        const tokB = Math.min(T_total, tokA + winTokens);
        const tokEAct = tokB;

        // 16 past tokens sliding window + 0 lookahead tokens
        const winS = Math.max(0, tokA - 16);
        const winE = tokB;
        const winIds = idsFull.subarray(winS, winE);

        const reqFEnd = fLocal + stepChunkFrames + 1;

        const stepFeeds = {
          input_ids: new ort.Tensor("int64", winIds, [1, winIds.length]),
          tok_start: new ort.Tensor("int64", new BigInt64Array([BigInt(tokA - winS)]), [1]),
          tok_end: new ort.Tensor("int64", new BigInt64Array([BigInt(tokEAct - winS)]), [1]),
          frame_start: new ort.Tensor("int64", new BigInt64Array([BigInt(fLocal)]), [1]),
          frame_end: new ort.Tensor("int64", new BigInt64Array([BigInt(reqFEnd)]), [1]),
          kv1_cache_in: new ort.Tensor("float32", kv1Data, [2, 1, 2, kv1Past, 32]),
          kv2_cache_in: new ort.Tensor("float32", kv2Data, [2, 2, 1, 2, kv2Past, 32]),
          conv_cache_in: new ort.Tensor("float32", convData, [36, 1, 4, 256]),
          f0_prev2_in: new ort.Tensor("float32", f0Prev2Data, [1, 4]),
          c0_in: new ort.Tensor("float32", c0Data, [1]),
        };

        const feeds = {
          ...stepFeeds,
          speed: speedTensor,
          num_dec_loops: loopsTensor,
        };

        let results = null;
        try {
        const tStep0 = performance.now();
        results = await runStepSession(feeds);
        const stepMs = performance.now() - tStep0;
        await new Promise((r) => setTimeout(r, 0));
        if (genId !== currentGenerationId) return;

        const pcmWin = results.waveform.data;
        const f0Win = results.f0_hz.data;
        const durActRaw = results.dur_frames.data;
        const kv1Out = results.kv1_cache_out;
        const kv2Out = results.kv2_cache_out;
        const convOut = results.conv_cache_out;
        const cSub = results.c_subframes.data;

        const emitLen = durActRaw.length;
        const dEmitWin = new Int32Array(emitLen);
        const startFramesWin = new Int32Array(emitLen);
        const endFramesWin = new Int32Array(emitLen);
        const winBaseFrame = Math.max(0, globalFCur - fLocal);
        let sumFrames = 0;
        for (let i = 0; i < emitLen; i++) {
          const d = Number(durActRaw[i]);
          dEmitWin[i] = d;
          const prevSum = sumFrames;
          startFramesWin[i] = prevSum;
          sumFrames += d;
          endFramesWin[i] = sumFrames;
          const t = tokA + i;
          if (t < T_total) {
            knownDurFrames[t] = d;
            tokFrameStart[t] = winBaseFrame + prevSum;
            tokFrameEnd[t] = winBaseFrame + sumFrames;
          }
        }
        const winEmitFrames = sumFrames;
        resolvedTokEnd = Math.max(resolvedTokEnd, Math.min(T_total, tokA + emitLen));

        if (resolvedTokEnd > 0) {
          const avgFramesPerTok = tokFrameEnd[resolvedTokEnd - 1] / resolvedTokEnd;
          wordTimings = [];
          for (let wi = 0; wi < wordTokenRanges.length; wi++) {
            const w = wordTokenRanges[wi];
            let startFrame, endFrame;
            if (w.tokStart < resolvedTokEnd) {
              startFrame = wi === 0 ? 0 : tokFrameStart[Math.min(w.tokStart, resolvedTokEnd - 1)];
              const endTok = Math.min(w.tokEnd - 1, resolvedTokEnd - 1);
              const rawEndFrame = Math.max(startFrame + 1, tokFrameEnd[endTok]);
              const nextW = wi + 1 < wordTokenRanges.length ? wordTokenRanges[wi + 1] : null;
              endFrame =
                nextW && nextW.tokStart < resolvedTokEnd
                  ? Math.max(rawEndFrame, tokFrameStart[nextW.tokStart])
                  : rawEndFrame;
            } else {
              const prevEnd = wi > 0 ? (wordTimings[wi - 1].end * SAMPLE_RATE) / 600 : resolvedTokEnd * avgFramesPerTok;
              startFrame = prevEnd;
              endFrame = startFrame + Math.max(1, (w.tokEnd - w.tokStart) * avgFramesPerTok);
            }
            wordTimings.push({
              wordIndex: w.wordIndex,
              charStart: w.charStart,
              charEnd: w.charEnd,
              start: (startFrame * 600) / SAMPLE_RATE,
              end: (endFrame * 600) / SAMPLE_RATE,
            });
          }
        }

        if (!metaSent) {
          metaSent = true;
          self.postMessage({
            status: "meta",
            genId,
            tokens: tokChars,
            durFrames: Array.from(knownDurFrames),
            totalTokens: T_total,
            totalFrames: Math.round(
              resolvedTokEnd > 0 ? (tokFrameEnd[resolvedTokEnd - 1] / resolvedTokEnd) * T_total : T_total * 2.5
            ),
            encMs: Math.round(stepMs * 10) / 10,
            numDecLoops: loopsCount,
            chunkFrames: stepChunkFrames,
            wordTimings,
          });
        }

        if (winEmitFrames <= 0) {
          tokA = tokB;
          fLocal = 0;
          continue;
        }

        const fEndLocal = Math.min(winEmitFrames, fLocal + stepChunkFrames);
        const cEmit = fEndLocal - fLocal;
        if (cEmit <= 0) {
          tokA = tokB;
          fLocal = 0;
          continue;
        }

        const actualDecoded = Math.floor(f0Win.length / 2);
        const hasLookahead = actualDecoded > cEmit;

        const wOut1 = kv1Out.dims[3];
        const wOut2 = kv2Out.dims[4];
        const kv1Sliced = sliceKvCache(kv1Out.data, 4, wOut1, hasLookahead, 64);
        const kv2Sliced = sliceKvCache(kv2Out.data, 8, wOut2, hasLookahead, 64);
        kv1Data = kv1Sliced.data;
        kv1Past = kv1Sliced.wPast;
        kv2Data = kv2Sliced.data;
        kv2Past = kv2Sliced.wPast;
        convData = sliceConvCache(convOut.data, hasLookahead);

        // Update f0_prev2 with last 4 values of concat(f0_prev2, f0_win[0 : C_emit * 2])
        const emittedSubframes = cEmit * 2;
        const nextF0Prev2 = new Float32Array(4);
        if (emittedSubframes >= 4) {
          nextF0Prev2.set(f0Win.subarray(emittedSubframes - 4, emittedSubframes));
        } else {
          const keepOld = 4 - emittedSubframes;
          nextF0Prev2.set(f0Prev2Data.subarray(4 - keepOld, 4), 0);
          nextF0Prev2.set(f0Win.subarray(0, emittedSubframes), keepOld);
        }
        f0Prev2Data = nextF0Prev2;

        // Update c0 with [c_subframes[C_emit * 2 - 1]]
        c0Data = new Float32Array([cSub[emittedSubframes - 1]]);

        const relE = cEmit * 600;
        const hasNext = hasLookahead && relE + CROSSFADE_SAMPLES <= pcmWin.length;
        const rawChunk = new Float32Array(relE);
        rawChunk.set(pcmWin.subarray(0, relE));

        if (prevTailPcm !== null && rawChunk.length >= CROSSFADE_SAMPLES) {
          for (let i = 0; i < CROSSFADE_SAMPLES; i++) {
            const a = CROSSFADE_ALPHA[i];
            rawChunk[i] = (1.0 - a) * prevTailPcm[i] + a * rawChunk[i];
          }
        }

        if (hasNext) {
          prevTailPcm = new Float32Array(CROSSFADE_SAMPLES);
          prevTailPcm.set(pcmWin.subarray(relE, relE + CROSSFADE_SAMPLES));
        } else {
          prevTailPcm = null;
        }

        for (let i = 0; i < rawChunk.length; i++) {
          const v = rawChunk[i];
          rawChunk[i] = v < -1.0 ? -1.0 : v > 1.0 ? 1.0 : v;
        }
        allPcmChunks.push(rawChunk);

        const nowPerf = performance.now();
        if (ttfaMs === null) {
          ttfaMs = nowPerf - t0;
          firstChunkWallTime = nowPerf;
        }

        // Searchsorted right for fEndLocal - 1 inside endFramesWin
        const targetFrame = fEndLocal - 1;
        let tokRelOwner = 0;
        while (tokRelOwner < endFramesWin.length && endFramesWin[tokRelOwner] <= targetFrame) {
          tokRelOwner++;
        }
        const tokOwner = Math.min(
          T_total - 1,
          tokA + Math.min(Math.max(0, dEmitWin.length - 1), tokRelOwner)
        );
        const wait2Tok = Math.min(T_total - 1, tokOwner + 2);

        const durationSec = rawChunk.length / SAMPLE_RATE;
        const chunkDurMs = durationSec * 1000.0;
        const rtf = chunkDurMs / Math.max(stepMs, 0.1);
        emittedAudioMs += chunkDurMs;
        const bufferedAudioMs = Math.max(0, Math.round(emittedAudioMs - Math.max(0, nowPerf - firstChunkWallTime)));
        if (chunkIdx === 0) {
          minDynamicChunkFrames = cEmit;
          maxDynamicChunkFrames = cEmit;
        } else {
          if (cEmit < minDynamicChunkFrames) minDynamicChunkFrames = cEmit;
          if (cEmit > maxDynamicChunkFrames) maxDynamicChunkFrames = cEmit;
        }
        const kvKb = Math.round(((kv1Data.byteLength + kv2Data.byteLength + convData.byteLength) / 1024.0) * 10) / 10;

        const chunkCopy = rawChunk.slice();
        self.postMessage(
          {
            status: "chunk",
            genId,
            chunkIndex: chunkIdx,
            chunkFrames: cEmit,
            targetChunkFrames: stepChunkFrames,
            minChunkFrames: minDynamicChunkFrames,
            maxChunkFrames: maxDynamicChunkFrames,
            bufferedAudioMs,
            fStart: globalFCur,
            fEnd: globalFCur + cEmit,
            tokOwner,
            wait2Tok,
            stepMs: Math.round(stepMs * 10) / 10,
            chunkDurMs: Math.round(chunkDurMs * 10) / 10,
            rtf: Math.round(rtf * 10) / 10,
            kvCacheFrames: kv2Past,
            kvCacheKb: kvKb,
            wordTimings,
            audioChunk: chunkCopy,
            durationSec,
            ttfaMs,
          },
          [chunkCopy.buffer]
        );

        globalFCur += cEmit;
        chunkIdx++;

        if (fEndLocal >= winEmitFrames) {
          tokA = tokB;
          fLocal = 0;
        } else {
          let nextTokRel = 0;
          while (nextTokRel < endFramesWin.length && endFramesWin[nextTokRel] <= fEndLocal) {
            nextTokRel++;
          }
          if (nextTokRel >= endFramesWin.length) {
            tokA = tokB;
            fLocal = 0;
          } else {
            tokA = tokA + nextTokRel;
            fLocal = Math.max(0, fEndLocal - startFramesWin[nextTokRel]);
          }
        }
        } finally {
          disposeTensors(stepFeeds);
          disposeTensors(results);
        }
      }
      } finally {
        speedTensor.dispose();
        loopsTensor.dispose();
      }

      if (genId !== currentGenerationId) return;

      const totalLen = allPcmChunks.reduce((acc, c) => acc + c.length, 0);
      const fullAudio = new Float32Array(totalLen);
      let offset = 0;
      for (const c of allPcmChunks) {
        fullAudio.set(c, offset);
        offset += c.length;
      }

      const elapsedMs = performance.now() - t0;
      const durationSec = totalLen / SAMPLE_RATE;
      const rtfx = durationSec / Math.max(elapsedMs / 1000, 0.001);

      const wavBlob = writeWavHeader(fullAudio, SAMPLE_RATE);
      const audioUrl = URL.createObjectURL(wavBlob);

      self.postMessage({
        status: "complete",
        genId,
        audio: audioUrl,
        rawAudio: fullAudio,
        text,
        durationSec,
        elapsedMs,
        ttfaMs: ttfaMs ?? elapsedMs,
        rtfx,
        totalChunks: chunkIdx,
        minChunkFrames: minDynamicChunkFrames,
        maxChunkFrames: maxDynamicChunkFrames,
        wordTimings,
        device: "wasm",
        model: activeModelId,
      });
    } catch (err) {
      if (genId !== currentGenerationId) return;
      console.error("Synthesis error:", err);
      self.postMessage({ status: "error", error: err.message || String(err) });
    } finally {
      if (genId === currentGenerationId) isGenerating = false;
    }
  }
});
