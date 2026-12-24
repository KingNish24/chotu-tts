// Runs phonemizer + model off the main thread and streams audio back.
// Everything the first sentence needs starts downloading at once.
const bytes = async (url) => {
  const res = await fetch(new URL(url, import.meta.url));
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  return new Uint8Array(await res.arrayBuffer());
};
const g2p = import("./vi_g2p.js");
g2p.catch(() => {}); // boot() reports it

const FIXED = new Set(["phoneme_chunk", "voice_vec", "commit_len"]);
const STATES = {
  enc_kv: [4, 2, 1, 4, 60, 24], dec_kv: [4, 2, 1, 4, 122, 40], enc_pos: [1], dec_pos: [1],
  stem_buf: [1, 88, 3], conv_buf: [1, 120, 90], phase_state: [1], ola_tail: [1, 212], noise_pos: [1],
};
const INT64 = new Set(["enc_pos", "dec_pos", "noise_pos"]);
let ort, session, vocab;
const voices = {};
let current = 0;

async function boot({ ep }) {
  // WASM is the default; ?ep=webgpu exists to compare the two.
  const gpu = ep === "webgpu";
  const files = Promise.all([
    bytes(gpu ? "./model/model.onnx" : "./model/model.ort"),
    gpu ? undefined : bytes("./vendor/ort/ort-wasm-simd-threaded.wasm"),
  ]);
  files.catch(() => {}); // awaited below
  ort = await import(gpu ? "./vendor/ort/ort.webgpu.min.mjs" : "./vendor/ort/ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
  ort.env.wasm.numThreads = 1; // GitHub Pages cannot send the headers threads need
  const [, v, s] = await Promise.all([
    g2p.then((m) => m.loadG2p()),
    fetch("./model/vocab.json").then((r) => r.json()),
    files.then(([model, wasm]) => {
      if (wasm) ort.env.wasm.wasmBinary = wasm;
      return ort.InferenceSession.create(model, {
        executionProviders: gpu ? ["webgpu", "wasm"] : ["wasm"],
        graphOptimizationLevel: "all",
      });
    }),
  ]);
  vocab = v;
  session = s;
}

const loadVoice = async (id) =>
  (voices[id] ??= new Float32Array(await (await fetch(`./model/voices/${id}.bin`)).arrayBuffer()));

const zeros = () =>
  Object.fromEntries(Object.entries(STATES).map(([k, dims]) => {
    const n = dims.reduce((a, b) => a * b, 1);
    return [k, INT64.has(k)
      ? new ort.Tensor("int64", new BigInt64Array(n), dims)
      : new ort.Tensor("float32", new Float32Array(n), dims)];
  }));

const splitSentences = (t) =>
  (t.match(/[^.!?…\n]+[.!?…]*/gu) ?? []).map((s) => s.trim()).filter((s) => /[\p{L}\p{N}]/u.test(s));

async function speak({ job, text, voice }) {
  const { phonemizeVi, regionOf, toIds } = await g2p;
  const t0 = performance.now();
  const vec = new ort.Tensor("float32", await loadVoice(voice), [1, 224]);
  let first = null, samples = 0, compute = 0;
  const phonesOut = [];
  for (const sentence of splitSentences(text.replace(/(\d)\.(?=\d)/g, "$1"))) {
    const phones = await phonemizeVi(sentence, regionOf(voice));
    phonesOut.push(phones);
    const ids = toIds(phones, vocab);
    let states = zeros(), pos = 0, chunk = 2;
    while (pos < ids.length) {
      if (job !== current) return;
      const commit = Math.min(chunk, ids.length - pos);
      const win = ids.slice(pos, pos + commit + 2);
      const t = performance.now();
      const out = await session.run({
        phoneme_chunk: new ort.Tensor("int64", BigInt64Array.from(win, BigInt), [1, win.length]),
        voice_vec: vec,
        commit_len: new ort.Tensor("int64", BigInt64Array.of(BigInt(commit)), [1]),
        ...states,
      });
      compute += performance.now() - t;
      states = Object.fromEntries(Object.keys(states).map((k) => [k, out[`new_${k}`]]));
      const audio = Float32Array.from(out.audio_chunk.data);
      first ??= performance.now() - t0;
      samples += audio.length;
      postMessage({ type: "audio", job, audio }, [audio.buffer]);
      pos += commit;
      chunk += 8;
      await new Promise((r) => setTimeout(r)); // let a newer request interrupt
    }
  }
  postMessage({ type: "done", job, first, compute, seconds: samples / 24000, phones: phonesOut.join(" ") });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "init") {
      await boot(data);
      postMessage({ type: "ready" });
      // Fetch what the first sentence would otherwise wait for; English data stays on demand.
      const { phonemizeVi, regionOf } = await g2p;
      if (data.voice) await Promise.all([loadVoice(data.voice), phonemizeVi("xin chào", regionOf(data.voice))]).catch(() => {});
    } else if (data.type === "stop") {
      current = data.job;
    } else {
      current = data.job;
      await speak(data);
    }
  } catch (e) {
    postMessage({ type: "error", message: String(e?.message ?? e) });
  }
};
