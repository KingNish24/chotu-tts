const $ = (id) => document.getElementById(id);
const RATE = 24000;
const LEAD = 0.12; // seconds of head start before the first sound
const worker = new Worker("./worker.js", { type: "module" });
let ctx, playAt = 0, job = 0, chunks = [], sources = [];

const status = (t) => ($("status").textContent = t);
const voices = await (await fetch("./model/voices.json")).json();
$("voice").append(...voices.map((v) => new Option(v.label, v.id)));
$("voiceRow").hidden = voices.length < 2;
for (const b of document.querySelectorAll("[data-text]"))
  b.onclick = () => { $("text").value = b.dataset.text; speak(); };

function stop() {
  job++;
  worker.postMessage({ type: "stop", job });
  for (const s of sources) try { s.stop(); } catch {}
  sources = [];
  $("stop").disabled = true;
}

function speak() {
  const text = $("text").value.trim();
  if (!text || $("speak").disabled) return;
  stop();
  // At the model's own rate the browser does not resample each chunk, so joins are exact.
  ctx ??= new AudioContext({ sampleRate: RATE });
  ctx.resume();
  playAt = 0;
  chunks = [];
  $("download").hidden = $("stats").hidden = true;
  $("stop").disabled = false;
  status("Đang đọc…");
  worker.postMessage({ type: "speak", job, text, voice: $("voice").value });
}

function play(audio) {
  const buf = ctx.createBuffer(1, audio.length, RATE);
  buf.copyToChannel(audio, 0);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  // Late chunk (or the first): restart with enough lead to cover the next one, on a whole sample.
  if (playAt < ctx.currentTime + 0.01) playAt = Math.ceil((ctx.currentTime + LEAD) * RATE) / RATE;
  src.start(playAt);
  playAt += buf.duration;
  sources.push(src);
}

function wavBlob() {
  const n = chunks.reduce((a, c) => a + c.length, 0);
  const v = new DataView(new ArrayBuffer(44 + n * 2));
  const str = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); str(8, "WAVEfmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, RATE, true); v.setUint32(28, RATE * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, n * 2, true);
  let o = 44;
  for (const c of chunks) for (const x of c) { v.setInt16(o, Math.max(-1, Math.min(1, x)) * 32767, true); o += 2; }
  return new Blob([v], { type: "audio/wav" });
}

worker.onmessage = ({ data: m }) => {
  if (m.type === "ready") {
    $("speak").disabled = false;
    status("Sẵn sàng. Mọi thứ chạy ngay trên máy bạn.");
    document.body.dataset.ready = "1";
  } else if (m.type === "error") {
    status(`Có lỗi: ${m.message}`);
    document.body.dataset.error = m.message;
  } else if (m.job !== job) {
    return;
  } else if (m.type === "audio") {
    chunks.push(m.audio);
    play(m.audio);
  } else if (m.type === "done") {
    if (!chunks.length) return status("Không có gì để đọc.");
    $("first").textContent = `${Math.round(m.first)} ms`;
    $("speed").textContent = `${(m.seconds * 1000 / m.compute).toFixed(0)}x`;
    $("length").textContent = `${m.seconds.toFixed(1)} giây`;
    $("phones").textContent = m.phones;
    URL.revokeObjectURL($("download").href);
    $("download").href = URL.createObjectURL(wavBlob());
    $("download").hidden = $("stats").hidden = false;
    status("Xong.");
    document.body.dataset.done = JSON.stringify({ first: m.first, compute: m.compute, seconds: m.seconds });
  }
};
worker.onerror = (e) => status(`Không tải được mô hình: ${e.message ?? ""}`);

$("speak").onclick = speak;
$("stop").onclick = () => { stop(); status("Đã dừng."); };
$("text").onkeydown = (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) speak(); };
worker.postMessage({ type: "init", voice: $("voice").value, ep: new URLSearchParams(location.search).get("ep") });
