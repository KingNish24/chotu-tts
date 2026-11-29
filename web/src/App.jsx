import { useRef, useState, useEffect, useLayoutEffect, useMemo, useCallback } from "react";
import { Volume2, Square, Download, AlertCircle, Play, Pause, RotateCcw, ArrowUpRight, Loader2, Mic, Upload, Sparkles } from "lucide-react";
import { AudioStreamQueue } from "./audioStreamer.js";
import LoadingScreen from "./LoadingScreen.jsx";
import { writeWavHeader } from "./utils.js";

const PRESETS = [
  {
    id: "system",
    tag: "Intro",
    label: "Welcome",
    text: "Chotu is a compact voice engine that speaks natural audio right in your browser, completely offline.",
  },
  {
    id: "narrative",
    tag: "Story",
    label: "The Lighthouse",
    text: "The lighthouse keeper counted every ship that passed. Each one carried a story he would never hear. Still, he wrote them all down.",
  },
  {
    id: "telemetry",
    tag: "Numbers",
    label: "Dates & Money",
    text: "On August 21, 2015, the team raised $1,234.56 and shipped 3 updates in 48 hours.",
  },
  {
    id: "phonetics",
    tag: "Pronunciation",
    label: "Tricky Words",
    text: "The colonel ate quiche in Leicester while reading a novel about chaos and choir.",
  },
  {
    id: "prosody",
    tag: "Pauses",
    label: "Natural Rhythm",
    text: "Wait — really? Yes... but only sometimes; not always. Okay!",
  },
  {
    id: "longform",
    tag: "Long Story",
    label: "Midnight Train",
    text: "The train left the station a little after midnight, carrying its usual mix of sleepers and strangers. Rain moved across the windows in long streaks, and nobody spoke much.\n\nIn the third carriage, a woman read the same page twice without noticing. Across from her, a boy pressed his forehead to the glass and watched the country slide past.\n\nBy morning the rain had stopped. The fields were bright and careless, as if the night had never happened at all.",
  },
];

const MODELS = {
  chotu_tts_v0_6: {
    id: "chotu_tts_v0_6",
    label: "Chotu TTS v0.6 · Zero-Shot Cloning",
    shortLabel: "v0.6",
    sizeLabel: "Zero-Shot",
    version: "v0.6",
    device: "On-Device",
    hfUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.6",
    hasVoices: true,
    hasSpeedLoops: false,
    dynamicVoices: true,
    supportsCloning: true,
    voiceUnitLabel: "9.1 KB each",
  },
  chotu_tts_v0_5: {
    id: "chotu_tts_v0_5",
    label: "Chotu TTS v0.5 · 1.30 MB",
    shortLabel: "v0.5",
    sizeLabel: "1.30 MB",
    version: "v0.5",
    device: "On-Device",
    hfUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.5",
    hasVoices: true,
    hasSpeedLoops: false,
    dynamicVoices: true,
    supportsCloning: false,
    voiceUnitLabel: "1 KB each",
  },
  chotu_tts_v0_3: {
    id: "chotu_tts_v0_3",
    label: "Chotu TTS v0.3 · 0.97 MB",
    shortLabel: "v0.3",
    sizeLabel: "0.97 MB",
    version: "v0.3",
    device: "On-Device",
    hfUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.3",
    hasVoices: true,
    hasSpeedLoops: false,
    dynamicVoices: false,
    supportsCloning: false,
  },
  chotu_tts_v0_2: {
    id: "chotu_tts_v0_2",
    label: "Chotu TTS v0.2 · 0.91 MB",
    shortLabel: "v0.2",
    sizeLabel: "0.91 MB",
    version: "v0.2",
    device: "On-Device",
    hfUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.2",
    hasVoices: true,
    hasSpeedLoops: false,
    dynamicVoices: false,
    supportsCloning: false,
  },
  chotu_tts_v0_1: {
    id: "chotu_tts_v0_1",
    label: "Chotu TTS v0.1 · <2 MB",
    shortLabel: "v0.1",
    sizeLabel: "<2 MB",
    version: "v0.1",
    device: "On-Device",
    hfUrl: "https://huggingface.co/KingNish/Chotu-TTS-v0.1",
    hasVoices: false,
    hasSpeedLoops: true,
    dynamicVoices: false,
    supportsCloning: false,
  },
};

const MODEL_LIST = [
  MODELS.chotu_tts_v0_6,
  MODELS.chotu_tts_v0_5,
  MODELS.chotu_tts_v0_3,
  MODELS.chotu_tts_v0_2,
  MODELS.chotu_tts_v0_1,
];

const CLONED_VOICE_ID = "__cloned__";

async function decodeTo16kMono(arrayBuffer) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const maxDurSec = Math.min(decoded.duration, 10.0);
    const targetSamples = Math.max(1, Math.round(maxDurSec * 16000));
    const offline = new OfflineAudioContext(1, targetSamples, 16000);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start(0);
    const rendered = await offline.startRendering();
    return new Float32Array(rendered.getChannelData(0));
  } finally {
    try { await ctx.close(); } catch {}
  }
}

const VOICES = [
  { id: "af_bella", label: "Bella", accent: "US · F" },
  { id: "am_michael", label: "Michael", accent: "US · M" },
  { id: "bm_lewis", label: "Lewis", accent: "UK · M" },
  { id: "af_heart", label: "Heart", accent: "US · F" },
  { id: "am_adam", label: "Adam", accent: "US · M" },
  { id: "am_fenrir", label: "Fenrir", accent: "US · M" },
  { id: "bf_emma", label: "Emma", accent: "UK · F" },
  { id: "af_nicole", label: "Nicole", accent: "US · F" },
];

function formatDynamicVoice(entry, idx) {
  const id = typeof entry === "string" ? entry : entry.id || entry.name || `voice_${idx + 1}`;
  let label = id;
  if (/^libritts_/i.test(id)) {
    label = `Libri ${id.replace(/^libritts_/i, "")}`;
  } else if (/^[ab][fm]_/i.test(id)) {
    const raw = id.slice(3);
    label = raw.charAt(0).toUpperCase() + raw.slice(1);
  } else {
    label = id.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
  }
  const f0 =
    typeof entry === "object" && typeof entry.mean_f0_hz === "number"
      ? Math.round(entry.mean_f0_hz)
      : null;
  return {
    id,
    label,
    accent: f0 ? `${f0} Hz` : `#${idx + 1}`,
  };
}

function getLoopBadge(loops) {
  if (loops <= 2) return `${loops} · Fast`;
  if (loops === 3) return `${loops} · Balanced`;
  if (loops === 4) return `${loops} · Clear`;
  return `${loops} · Studio`;
}

// Shared text styles for the backdrop highlight layer and the textarea,
// so the mirrored layers never drift apart in line wrapping or glyph offsets
const TEXT_CLS =
  "p-4 text-sm sm:text-[15px] font-sans leading-[1.75] tracking-normal break-words whitespace-pre-wrap [scrollbar-gutter:stable]";

function getStageMeta(pct, loadText, sizeLabel) {
  if (pct < 16) {
    return {
      phase: "Starting audio engine",
      sub: "Setting up local voice player",
      step: 0,
    };
  }
  if (pct < 78) {
    return {
      phase: "Downloading voice model",
      sub:
        loadText && loadText.includes("MB")
          ? loadText
          : `Saving voice model (${sizeLabel}) for offline use`,
      step: 1,
    };
  }
  if (pct < 93) {
    return {
      phase: "Preparing voice",
      sub: "Optimizing for your device",
      step: 2,
    };
  }
  if (pct < 99.5) {
    return {
      phase: "Almost ready",
      sub: "Warming up speech engine",
      step: 3,
    };
  }
  return {
    phase: "Ready",
    sub: "Voice loaded · Ready to speak offline",
    step: 4,
  };
}

export default function App() {
  const worker = useRef(null);
  const streamQueue = useRef(null);
  const backdropRef = useRef(null);
  const wrapRef = useRef(null);
  const textareaRef = useRef(null);
  const [highlightRects, setHighlightRects] = useState([]);
  const preloadRequested = useRef(false);
  const expectedModelIdRef = useRef("chotu_tts_v0_6");
  const infoTimerRef = useRef(null);
  const fileInputRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const recordTimerRef = useRef(null);
  const recordStartRef = useRef(0);
  const clonedBlobUrlRef = useRef(null);

  const [modelId, setModelId] = useState("chotu_tts_v0_6");
  const [voice, setVoice] = useState("");
  const [dynamicVoicesByModel, setDynamicVoicesByModel] = useState({});
  const [clonedVoice, setClonedVoice] = useState(null); // { id, label, ms, bytes, blobUrl }
  const [isCloning, setIsCloning] = useState(false);
  const [cloneStatus, setCloneStatus] = useState("");
  const [isRecording, setIsRecording] = useState(false);
  const [recordSec, setRecordSec] = useState(0);
  const [isSwitchingModel, setIsSwitchingModel] = useState(false);
  const [inputText, setInputText] = useState(PRESETS[0].text);
  const [speed, setSpeed] = useState(1);
  const [numDecLoops, setNumDecLoops] = useState(4);
  const [status, setStatus] = useState("idle"); // idle | loading | ready | generating | error
  const [loadText, setLoadText] = useState("");
  const [downloadProgress, setDownloadProgress] = useState(0);
  const [infoMessage, setInfoMessage] = useState(null);
  const [currentAudio, setCurrentAudio] = useState(null);
  const [playbackTime, setPlaybackTime] = useState(0);
  const [isPlayingMaster, setIsPlayingMaster] = useState(false);
  const [isEditedSinceGen, setIsEditedSinceGen] = useState(false);
  const [wordTimings, setWordTimings] = useState([]);
  const [streamDuration, setStreamDuration] = useState(0);
  const [phonemePreview, setPhonemePreview] = useState("");
  const [streamStats, setStreamStats] = useState(null);

  // Choreographed 0.0 -> 100.0% intro counter
  const [showIntro, setShowIntro] = useState(
    () => (typeof navigator === "undefined" ? false : navigator.connection?.saveData !== true)
  );
  const [displayProgress, setDisplayProgress] = useState(0);
  const [replayTrigger, setReplayTrigger] = useState(0);

  const activeGenIdRef = useRef(0);
  const isStoppedRef = useRef(false);

  const resetAudio = () => {
    setCurrentAudio(null);
    setPlaybackTime(0);
    setIsEditedSinceGen(false);
    setWordTimings([]);
    setStreamDuration(0);
    setStreamStats(null);
    setHighlightRects([]);
  };

  useEffect(() => {
    const url = currentAudio?.url;
    return () => {
      if (url && url.startsWith("blob:")) {
        URL.revokeObjectURL(url);
      }
    };
  }, [currentAudio?.url]);

  // Account for any leading whitespace stripped by inputText.trim()
  const trimOffset = useMemo(() => {
    const trimmed = inputText.trim();
    if (!trimmed) return 0;
    const idx = inputText.indexOf(trimmed);
    return idx === -1 ? 0 : idx;
  }, [inputText]);

  // Words calculated with exact phonemic durations from worker G2P
  const wordSpans = useMemo(() => {
    return wordTimings.map((w) => ({
      start: w.start,
      end: w.end,
      charStart: trimOffset + w.charStart,
      charEnd: trimOffset + w.charEnd,
    }));
  }, [wordTimings, trimOffset]);

  // Active word-level highlight span: stays locked onto the current word across inter-word gaps
  // so the highlight and "SPEAKING" indicator never hide or flicker between words while playing
  const activeSpan = useMemo(() => {
    const isAudioActive = isPlayingMaster || status === "generating" || playbackTime > 0;
    if (isEditedSinceGen || !isAudioActive || wordSpans.length === 0) return null;

    let w = null;
    for (let i = wordSpans.length - 1; i >= 0; i--) {
      if (playbackTime >= wordSpans[i].start) {
        w = wordSpans[i];
        break;
      }
    }
    if (!w) w = wordSpans[0];

    // Once playback has finished and stopped, clear the highlight
    if (!isPlayingMaster && status !== "generating" && playbackTime <= 0) {
      return null;
    }

    return {
      start: w.charStart,
      end: w.charEnd,
      text: inputText.slice(w.charStart, w.charEnd),
    };
  }, [playbackTime, wordSpans, isEditedSinceGen, inputText, isPlayingMaster, status]);

  // Measure the active word line boxes (Range.getClientRects) relative to the editor wrapper
  const measureHighlight = useCallback(() => {
    const backdrop = backdropRef.current;
    const ta = textareaRef.current;
    const wrap = wrapRef.current;
    if (!backdrop || !ta || !wrap) return;
    backdrop.style.width = `${ta.clientWidth}px`;
    backdrop.style.transform = `translateY(${-ta.scrollTop}px)`;

    const textNode = backdrop.firstChild;
    if (!activeSpan || textNode?.nodeType !== Node.TEXT_NODE || activeSpan.start >= textNode.length) {
      setHighlightRects((prev) => (prev.length ? [] : prev));
      return;
    }

    const len = textNode.length;
    const base = wrap.getBoundingClientRect();
    const offX = base.left + wrap.clientLeft;
    const offY = base.top + wrap.clientTop;

    const range = document.createRange();
    range.setStart(textNode, Math.max(0, Math.min(activeSpan.start, len)));
    range.setEnd(textNode, Math.max(0, Math.min(activeSpan.end, len)));
    const rawRects = Array.from(range.getClientRects()).filter((r) => r.width > 0.5 && r.height > 0.5);

    // Auto-scroll textarea during playback if the spoken word moves outside the visible viewport
    if (rawRects.length > 0 && isPlayingMaster) {
      const firstRect = rawRects[0];
      const rectTopInWrap = firstRect.top - offY;
      const rectBottomInWrap = rectTopInWrap + firstRect.height;

      if (rectTopInWrap < 16) {
        ta.scrollTop = Math.max(0, ta.scrollTop + rectTopInWrap - 28);
        backdrop.style.transform = `translateY(${-ta.scrollTop}px)`;
      } else if (rectBottomInWrap > ta.clientHeight - 20) {
        ta.scrollTop = ta.scrollTop + (rectBottomInWrap - ta.clientHeight) + 32;
        backdrop.style.transform = `translateY(${-ta.scrollTop}px)`;
      }
    }

    const updatedRects = Array.from(range.getClientRects())
      .filter((r) => r.width > 0.5 && r.height > 0.5)
      .map((r) => ({
        left: r.left - offX,
        top: r.top - offY,
        width: r.width,
        height: r.height,
      }));

    setHighlightRects(updatedRects);
  }, [activeSpan, isPlayingMaster]);

  useLayoutEffect(() => {
    measureHighlight();
  }, [measureHighlight, inputText]);

  useEffect(() => {
    const ro = new ResizeObserver(measureHighlight);
    if (wrapRef.current) ro.observe(wrapRef.current);
    if (textareaRef.current) ro.observe(textareaRef.current);
    return () => ro.disconnect();
  }, [measureHighlight]);

  const totalDuration = currentAudio
    ? currentAudio.durationSec
    : wordSpans.length > 0
      ? Math.max(streamDuration, wordSpans[wordSpans.length - 1].end)
      : streamDuration;

  useEffect(() => {
    streamQueue.current = new AudioStreamQueue(24000);
    streamQueue.current.onTimeUpdate = (time) => {
      setPlaybackTime(time);
    };
    streamQueue.current.onPlayStateChange = (playing) => {
      setIsPlayingMaster(playing);
    };

    worker.current ??= new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

    const onMessage = (e) => {
      const data = e.data;
      if (!data) return;

      if (data.status === "meta" || data.status === "chunk" || data.status === "complete") {
        if (
          isStoppedRef.current ||
          activeGenIdRef.current === -1 ||
          (data.genId !== undefined && data.genId !== activeGenIdRef.current)
        ) {
          return;
        }
      }

      switch (data.status) {
        case "idle":
          setStatus("idle");
          break;
        case "loading":
          if (data.model && data.model !== expectedModelIdRef.current) break;
          setStatus("loading");
          if (data.text) setLoadText(data.text);
          if (data.progress !== undefined) setDownloadProgress(data.progress);
          break;
        case "download_progress":
          if (data.model && data.model !== expectedModelIdRef.current) break;
          if (data.text) setLoadText(data.text);
          if (data.progress !== null) setDownloadProgress(data.progress);
          break;
        case "ready": {
          if (data.model && data.model !== expectedModelIdRef.current) break;
          const loadedModel = MODELS[data.model];
          if (loadedModel?.dynamicVoices && Array.isArray(data.voices) && data.voices.length > 0) {
            const formatted = data.voices.map(formatDynamicVoice);
            setDynamicVoicesByModel((prev) => ({
              ...prev,
              [data.model]: formatted,
            }));
            setVoice((prev) => {
              if (loadedModel.supportsCloning && prev === CLONED_VOICE_ID) return prev;
              return formatted.some((v) => v.id === prev) ? prev : formatted[0].id;
            });
          } else if (loadedModel?.hasVoices && !loadedModel.dynamicVoices) {
            setVoice((prev) => (VOICES.some((v) => v.id === prev) ? prev : VOICES[0].id));
          }
          setStatus("ready");
          setDownloadProgress(100);
          setIsSwitchingModel(false);
          break;
        }
        case "cloning_progress":
          setIsCloning(true);
          if (data.text) setCloneStatus(data.text);
          break;
        case "cloned": {
          if (clonedBlobUrlRef.current) {
            URL.revokeObjectURL(clonedBlobUrlRef.current);
          }
          const packBytes = data.packBytes instanceof Uint8Array
            ? data.packBytes
            : new Uint8Array(data.packBytes || 0);
          const blob = new Blob([packBytes], { type: "application/octet-stream" });
          const blobUrl = URL.createObjectURL(blob);
          clonedBlobUrlRef.current = blobUrl;
          const voiceKey = data.name || CLONED_VOICE_ID;
          setClonedVoice({
            id: voiceKey,
            label: "My Cloned Voice",
            ms: data.ms ?? 0,
            bytes: packBytes.byteLength || 9076,
            blobUrl,
          });
          setVoice(voiceKey);
          setIsCloning(false);
          setCloneStatus("");
          break;
        }
        case "clone_error":
          setIsCloning(false);
          setCloneStatus("");
          setInfoMessage(`Clone error: ${data.error}`);
          clearTimeout(infoTimerRef.current);
          infoTimerRef.current = setTimeout(() => setInfoMessage(null), 5000);
          break;
        case "prefetched":
          if (typeof data.ipa === "string") {
            setPhonemePreview(data.ipa);
          }
          break;
        case "generating_start":
          if (isStoppedRef.current) return;
          activeGenIdRef.current = data.genId;
          setStatus("generating");
          resetAudio();
          break;
        case "meta": {
          if (Array.isArray(data.wordTimings) && data.wordTimings.length > 0) {
            setWordTimings(data.wordTimings);
          }
          break;
        }
        case "chunk": {
          streamQueue.current.enqueue(data.audioChunk);
          setStreamDuration((prev) => prev + (data.durationSec || 0));
          setStreamStats({
            chunkIndex: data.chunkIndex + 1,
            stepMs: data.stepMs,
            rtf: data.rtf,
            ttfaMs: data.ttfaMs,
          });
          if (Array.isArray(data.wordTimings) && data.wordTimings.length > 0) {
            setWordTimings(data.wordTimings);
          }
          break;
        }
        case "info":
          setInfoMessage(data.message);
          setTimeout(() => setInfoMessage(null), 5000);
          break;
        case "complete":
          setStatus("ready");
          if (Array.isArray(data.wordTimings) && data.wordTimings.length > 0) {
            setWordTimings(data.wordTimings);
          }
          streamQueue.current.handoffToMaster(data.rawAudio);
          setCurrentAudio({
            url: data.audio,
            durationSec: data.durationSec,
            rtfx: data.rtfx,
            genSec: data.elapsedMs / 1000,
            ttfaMs: data.ttfaMs || 0,
            totalChunks: data.totalChunks || 1,
          });
          break;
        case "error":
          setStatus("error");
          setIsSwitchingModel(false);
          setInfoMessage(`Error: ${data.error}`);
          streamQueue.current.stop();
          break;
      }
    };

    worker.current.addEventListener("message", onMessage);
    if (navigator.connection?.saveData !== true) {
      preloadRequested.current = true;
      worker.current.postMessage({
        type: "load",
        modelId: "chotu_tts_v0_6",
      });
    }
    return () => {
      worker.current?.removeEventListener("message", onMessage);
      streamQueue.current?.stop();
      clearInterval(recordTimerRef.current);
      if (mediaStreamRef.current) {
        mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      }
      if (clonedBlobUrlRef.current) {
        URL.revokeObjectURL(clonedBlobUrlRef.current);
      }
    };
  }, []);

  // Choreographed progress driver: smoothly advances 0.0% -> 100.0%
  const statusRef = useRef(status);
  const dlRef = useRef(downloadProgress);
  useEffect(() => {
    statusRef.current = status;
    dlRef.current = downloadProgress;
  }, [status, downloadProgress]);

  useEffect(() => {
    if (!showIntro) return;
    let raf = 0;
    let current = 0;
    let lastTime = performance.now();
    let holdTimer = 0;

    const tick = (now) => {
      const dt = Math.min(0.06, (now - lastTime) / 1000);
      lastTime = now;

      const isWorkerDone = statusRef.current === "ready" || statusRef.current === "error";
      const realCeiling = isWorkerDone ? 100 : Math.max(18, Math.min(96, dlRef.current || 0));

      const speedPerSec = isWorkerDone ? 62 : current < realCeiling ? 42 : 3.5;
      const cap = isWorkerDone ? 100 : Math.min(97.4, realCeiling + 12);

      current = Math.min(cap, current + speedPerSec * dt);
      setDisplayProgress(current);

      if (current >= 99.9 && isWorkerDone) {
        setDisplayProgress(100);
        holdTimer = window.setTimeout(() => {
          setShowIntro(false);
        }, 320);
        return;
      }
      raf = requestAnimationFrame(tick);
    };

    raf = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(raf);
      clearTimeout(holdTimer);
    };
  }, [showIntro, replayTrigger]);

  // Debounced background pre-fetching of full-text G2P phonemes (120ms debounce + on initial ready)
  useEffect(() => {
    if (status !== "ready" || !inputText.trim()) return;

    const timer = setTimeout(() => {
      worker.current?.postMessage({
        type: "prefetch",
        text: inputText.trim(),
      });
    }, 120);

    return () => clearTimeout(timer);
  }, [inputText, status]);

  const handleReplayIntro = () => {
    setDisplayProgress(0);
    setShowIntro(true);
    setReplayTrigger((n) => n + 1);
  };

  const handleStop = (e) => {
    e?.preventDefault?.();
    e?.stopPropagation?.();
    isStoppedRef.current = true;
    activeGenIdRef.current = -1;
    worker.current?.postMessage({ type: "stop" });
    if (streamQueue.current) {
      const partialPcm = streamQueue.current.finalizePartialMaster();
      if (partialPcm && partialPcm.length > 0 && !currentAudio) {
        const wavBlob = writeWavHeader(partialPcm, 24000);
        const url = URL.createObjectURL(wavBlob);
        setCurrentAudio({
          url,
          rawAudio: partialPcm,
          durationSec: partialPcm.length / 24000,
          ttfaMs: 0,
          rtfx: 1.0,
        });
      }
    }
    setIsPlayingMaster(false);
    setStatus("ready");
    setInfoMessage("Stopped");
    clearTimeout(infoTimerRef.current);
    infoTimerRef.current = setTimeout(() => setInfoMessage(null), 2500);
  };

  const submitAudioForCloning = async (arrayBuffer) => {
    try {
      setIsCloning(true);
      setCloneStatus("Decoding 16 kHz audio...");
      const pcm16k = await decodeTo16kMono(arrayBuffer);
      if (pcm16k.length < 4800) {
        throw new Error("Audio is too short — please provide at least 1.5 seconds.");
      }
      setCloneStatus("Cloning voice...");
      worker.current?.postMessage(
        {
          type: "clone",
          pcm16k,
          name: CLONED_VOICE_ID,
          modelId: "chotu_tts_v0_6",
        },
        [pcm16k.buffer]
      );
    } catch (err) {
      setIsCloning(false);
      setCloneStatus("");
      setInfoMessage(`Clone error: ${err?.message || String(err)}`);
      clearTimeout(infoTimerRef.current);
      infoTimerRef.current = setTimeout(() => setInfoMessage(null), 5000);
    }
  };

  const handleUploadAudio = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    const buf = await file.arrayBuffer();
    await submitAudioForCloning(buf);
  };

  const stopRecording = () => {
    clearInterval(recordTimerRef.current);
    recordTimerRef.current = null;
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
    setIsRecording(false);
  };

  const toggleRecording = async () => {
    if (isRecording) {
      stopRecording();
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setInfoMessage("Microphone access is not available in this browser.");
      clearTimeout(infoTimerRef.current);
      infoTimerRef.current = setTimeout(() => setInfoMessage(null), 4000);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaStreamRef.current = stream;
      const chunks = [];
      const recorder = new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunks.push(ev.data);
      };
      recorder.onstop = async () => {
        clearInterval(recordTimerRef.current);
        recordTimerRef.current = null;
        stream.getTracks().forEach((t) => t.stop());
        mediaStreamRef.current = null;
        setIsRecording(false);
        const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
        if (blob.size > 0) {
          const buf = await blob.arrayBuffer();
          await submitAudioForCloning(buf);
        }
      };

      recordStartRef.current = performance.now();
      setRecordSec(0);
      setIsRecording(true);
      recorder.start();

      recordTimerRef.current = setInterval(() => {
        const elapsed = (performance.now() - recordStartRef.current) / 1000;
        setRecordSec(elapsed);
        if (elapsed >= 10.0) {
          stopRecording();
        }
      }, 100);
    } catch (err) {
      setIsRecording(false);
      setInfoMessage(`Mic error: ${err?.message || "Permission denied"}`);
      clearTimeout(infoTimerRef.current);
      infoTimerRef.current = setTimeout(() => setInfoMessage(null), 4000);
    }
  };

  const handleModelChange = (nextId) => {
    if (nextId === modelId || !MODELS[nextId]) return;
    clearTimeout(infoTimerRef.current);
    setInfoMessage(null);
    expectedModelIdRef.current = nextId;
    isStoppedRef.current = true;
    activeGenIdRef.current = -1;
    worker.current?.postMessage({ type: "stop" });
    streamQueue.current?.stop();
    setIsPlayingMaster(false);
    resetAudio();
    setModelId(nextId);
    const nextModel = MODELS[nextId];
    if (nextModel.dynamicVoices) {
      const cachedVoices = dynamicVoicesByModel[nextId];
      if (cachedVoices && cachedVoices.length > 0) {
        setVoice((prev) => (cachedVoices.some((v) => v.id === prev) ? prev : cachedVoices[0].id));
      }
    } else if (nextModel.hasVoices) {
      setVoice((prev) => (VOICES.some((v) => v.id === prev) ? prev : VOICES[0].id));
    }
    setIsSwitchingModel(true);
    setStatus("loading");
    setDownloadProgress(0);
    worker.current?.postMessage({
      type: "load",
      modelId: nextId,
    });
  };

  const triggerGeneration = () => {
    if (!inputText.trim() || status === "loading" || isSwitchingModel) return;
    if (status === "generating") {
      handleStop();
      return;
    }
    clearTimeout(infoTimerRef.current);
    setInfoMessage(null);

    setStatus("generating");

    isStoppedRef.current = false;
    resetAudio();
    streamQueue.current.init();
    worker.current.postMessage({
      type: "generate",
      text: inputText.trim(),
      modelId,
      voice,
      speed,
      numDecLoops,
    });
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    triggerGeneration();
  };

  const handleEditorKeyDown = (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      triggerGeneration();
    }
  };

  const togglePlay = () => {
    const q = streamQueue.current;
    if (!q) return;
    if (q.isPlaying) q.pause();
    else if (q.isStreaming) q.resume();
    else if (currentAudio && playbackTime >= currentAudio.durationSec - 0.05) q.playMaster(0);
    else if (currentAudio) q.playMaster();
    else q.resume();
  };

  const progressPct = totalDuration > 0 ? Math.min(100, (playbackTime / totalDuration) * 100) : 0;

  const wordCount = useMemo(() => {
    const trimmed = inputText.trim();
    if (!trimmed) return 0;
    return trimmed.split(/\s+/).length;
  }, [inputText]);

  const formatTime = (secs) => {
    const s = Math.max(0, Math.floor(secs || 0));
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  };

  const remainingTime = Math.max(0, (totalDuration || 0) - playbackTime);

  const activeModel = MODELS[modelId] || MODELS.chotu_tts_v0_6;
  const baseVoices = activeModel.dynamicVoices
    ? dynamicVoicesByModel[activeModel.id] || []
    : VOICES;
  const activeVoices =
    activeModel.supportsCloning && clonedVoice
      ? [
          {
            id: clonedVoice.id,
            label: clonedVoice.label,
            accent: `${Math.round(clonedVoice.ms)} ms`,
            isCloned: true,
          },
          ...baseVoices,
        ]
      : baseVoices;
  const loading = status === "loading";
  const generating = status === "generating";
  const stageMeta = getStageMeta(displayProgress, loadText, activeModel.sizeLabel);

  const statusBadge = isSwitchingModel
    ? { label: `Loading ${activeModel.version}...`, dot: "bg-teal-400 animate-pulse", text: "text-teal-300" }
    : showIntro || loading
      ? { label: "Loading voice...", dot: "bg-teal-400 animate-pulse", text: "text-teal-300" }
      : generating
        ? { label: "Speaking...", dot: "bg-amber-400 animate-pulse", text: "text-amber-300" }
        : status === "error"
          ? { label: "Error", dot: "bg-red-400", text: "text-red-300" }
          : { label: "Ready", dot: "bg-teal-400", text: "text-teal-300" };

  return (
    <div className="relative min-h-screen bg-[#07090b] text-[#f3f1ec] flex flex-col justify-between overflow-x-hidden">
      <LoadingScreen />

      {/* Floating Info / Fallback Toast */}
      {infoMessage && (
        <div className="fixed top-16 left-1/2 -translate-x-1/2 z-50 bg-[#0c1015] border border-[#242d35] rounded-lg text-[#f3f1ec] px-4 py-2.5 text-xs font-sans flex items-center gap-2.5 transition-all duration-200">
          <AlertCircle className={`w-3.5 h-3.5 shrink-0 ${status === "error" ? "text-red-400" : "text-amber-400"}`} />
          <span>{infoMessage}</span>
        </div>
      )}

      {/* Top Navigation Header */}
      <header className="relative z-20 w-full max-w-[1400px] mx-auto px-5 sm:px-10 pt-5 pb-3.5 flex flex-wrap items-center justify-between gap-4 border-b border-[#1c2329]">
        <div className="flex items-center gap-3.5">
          <span className="font-sans font-semibold tracking-tight text-sm sm:text-base text-[#f3f1ec]">
            Chotu
          </span>

          <a
            href={activeModel.hfUrl}
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#0c1015] hover:bg-[#131920] border border-[#242d35] text-[#b8b4ac] hover:text-[#f3f1ec] active:scale-[0.98] transition-all duration-100 group"
            title={`View ${activeModel.label} on Hugging Face`}
          >
            <img
              src="/hf-logo.svg"
              alt="Hugging Face"
              className="w-3.5 h-3.5 object-contain opacity-85 group-hover:opacity-100 transition-opacity"
            />
            <span className="font-sans text-xs font-medium text-[#b8b4ac] group-hover:text-[#f3f1ec]">
              Hugging Face
            </span>
          </a>
        </div>

        <div className="flex flex-wrap items-center gap-2 sm:gap-2.5">
          {/* Status Indicator */}
          <div className="flex items-center gap-2 px-2.5 py-1 rounded-md bg-[#0c1015] border border-[#242d35]">
            <span className={`w-2 h-2 rounded-full ${statusBadge.dot}`} />
            <span className={`font-sans text-xs font-medium ${statusBadge.text}`}>
              {statusBadge.label}
            </span>
          </div>

          {/* Model Selector */}
          <div
            role="group"
            aria-label="Select TTS model"
            className="inline-flex items-center p-0.5 rounded-md bg-[#0c1015] border border-[#242d35]"
          >
            {MODEL_LIST.map((m) => {
              const isSelected = m.id === modelId;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => handleModelChange(m.id)}
                  disabled={isSwitchingModel && isSelected}
                  title={`Switch to ${m.label}`}
                  className={`flex items-center gap-1.5 px-2.5 py-1 rounded-[5px] font-sans text-xs font-medium transition-all duration-100 ${
                    isSelected
                      ? "bg-[#f3f1ec] text-[#07090b]"
                      : "text-[#b8b4ac] hover:text-[#f3f1ec] hover:bg-[#131920]"
                  }`}
                >
                  {isSelected && isSwitchingModel && (
                    <Loader2 className="w-3 h-3 animate-spin shrink-0" />
                  )}
                  <span>{m.shortLabel}</span>
                </button>
              );
            })}
          </div>

          {/* Replay Intro Button */}
          {!showIntro && (
            <button
              type="button"
              onClick={handleReplayIntro}
              title="Replay Loading Intro"
              className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#0c1015] hover:bg-[#131920] border border-[#242d35] font-sans text-xs font-medium text-[#b8b4ac] hover:text-[#f3f1ec] active:scale-[0.98] transition-all duration-100"
            >
              <RotateCcw className="w-3 h-3" />
              <span className="hidden md:inline">Intro</span>
            </button>
          )}
        </div>
      </header>

      {/* Main Split 2-Column Grid */}
      <main className="relative z-10 flex-1 w-full max-w-[1400px] mx-auto px-5 sm:px-10 py-6 lg:py-10 grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-12 items-center">
        {/* LEFT COLUMN: Editorial Brand Lockup */}
        <div className="lg:col-span-5 flex flex-col justify-center space-y-5">
          <div className="space-y-4">
            <div className="space-y-2">
              <h1 className="font-serif text-6xl sm:text-7xl lg:text-[82px] leading-[0.92] tracking-[-0.02em] text-[#f3f1ec]">
                Chotu
              </h1>
              <p className="font-serif italic text-2xl sm:text-3xl text-[#2dd4bf] leading-tight">
                Natural voice, right in your browser.
              </p>
            </div>

            <div className="pt-3 border-t border-[#1e262d] font-sans text-xs text-[#96a3ad] flex flex-wrap items-center gap-x-2.5 gap-y-1.5">
              <span className="inline-flex items-center gap-1.5 text-[#d5d1c8] font-medium">
                <span className="w-1.5 h-1.5 rounded-full bg-[#2dd4bf]" />
                <span>Works offline</span>
              </span>
              <span>·</span>
              <span>{activeModel.sizeLabel} download</span>
              <span>·</span>
              <span className="text-[#d5d1c8]">24 kHz audio</span>
              <span>·</span>
              <a
                href={activeModel.hfUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-[#2dd4bf] hover:text-[#5eead4] hover:underline underline-offset-4 transition-colors font-medium"
                title={`Open ${activeModel.label} on Hugging Face`}
              >
                <img src="/hf-logo.svg" alt="Hugging Face" className="w-3.5 h-3.5 object-contain" />
                <span>Model on Hugging Face</span>
                <ArrowUpRight className="w-3.5 h-3.5" />
              </a>
            </div>

            <p className="font-sans text-sm text-[#b8b4ac] leading-relaxed max-w-[44ch]">
              Type anything and hear it spoken aloud instantly. Runs 100% on your device with no servers and complete privacy.
            </p>
          </div>
        </div>

        {/* RIGHT COLUMN: In-Place Morph Between Loading Screen & TTS Console */}
        <div className="lg:col-span-7 w-full">
          {showIntro ? (
            <div
              key="loading-hud"
              className="bg-[#0c1015] border border-[#1e262d] rounded-xl p-6 sm:p-10 space-y-8 transition-opacity duration-200"
            >
              <div className="flex items-center justify-between border-b border-[#1e262d] pb-4">
                <span className="font-sans text-xs font-medium text-[#96a3ad]">
                  Getting voice ready
                </span>
                <span className="font-mono text-xs text-[#2dd4bf] tabular-nums">
                  Step {Math.min(4, stageMeta.step + 1)} of 4
                </span>
              </div>

              <div className="space-y-4">
                <div className="flex items-baseline justify-between gap-4">
                  <div className="font-mono font-light tabular-nums text-6xl sm:text-7xl lg:text-8xl tracking-tight text-[#f3f1ec]">
                    {displayProgress.toFixed(1).padStart(4, "0")}
                    <span className="text-3xl sm:text-4xl text-[#2dd4bf] ml-1">%</span>
                  </div>
                  <div className="text-right font-sans text-xs text-[#96a3ad] space-y-1">
                    <div className="text-[#f3f1ec] font-medium">Chotu TTS {activeModel.version}</div>
                    <div>{activeModel.sizeLabel} · Private & Local</div>
                  </div>
                </div>

                <div className="space-y-2">
                  <div className="relative h-1.5 w-full rounded-full bg-[#1a2228] overflow-hidden">
                    <div
                      className="absolute inset-y-0 left-0 rounded-full bg-[#2dd4bf] transition-all duration-75"
                      style={{ width: `${Math.min(100, displayProgress)}%` }}
                    />
                  </div>

                  <div
                    className="grid gap-1 pt-1"
                    style={{ gridTemplateColumns: "repeat(22, minmax(0, 1fr))" }}
                  >
                    {Array.from({ length: 22 }).map((_, idx) => {
                      const lit = (displayProgress / 100) * 22 > idx;
                      return (
                        <div
                          key={idx}
                          className={`h-1.5 rounded-sm transition-colors duration-100 ${
                            lit ? "bg-[#2dd4bf]" : "bg-[#161d23]"
                          }`}
                        />
                      );
                    })}
                  </div>
                </div>

                <div className="pt-2 space-y-1 font-sans">
                  <div className="text-sm font-medium text-[#f3f1ec] flex items-center gap-2">
                    <span className="w-2 h-2 rounded-full bg-[#2dd4bf] animate-ping" />
                    <span>{stageMeta.phase}</span>
                  </div>
                  <div className="text-xs text-[#96a3ad] pl-4">
                    {stageMeta.sub}
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 pt-4 border-t border-[#1e262d]">
                {[
                  { id: "01", name: "Setup" },
                  { id: "02", name: "Download" },
                  { id: "03", name: "Prepare" },
                  { id: "04", name: "Ready" },
                ].map((item, idx) => {
                  const done = stageMeta.step > idx;
                  const active = stageMeta.step === idx;
                  return (
                    <div
                      key={item.id}
                      className={`p-2.5 rounded-lg border font-sans text-xs transition-colors ${
                        active
                          ? "border-[#2dd4bf] bg-[#2dd4bf]/[0.08] text-[#f3f1ec]"
                          : done
                            ? "border-[#242d35] bg-[#080b0e] text-[#b8b4ac]"
                            : "border-[#161c22] bg-[#080b0e] text-[#8895a0]"
                      }`}
                    >
                      <div className="flex items-center justify-between mb-1">
                        <span className="font-mono text-[11px] text-[#96a3ad] tabular-nums">{item.id}</span>
                        <span className={done ? "text-[#2dd4bf]" : active ? "text-amber-400" : "text-[#8895a0]"}>
                          {done ? "✓" : active ? "●" : "·"}
                        </span>
                      </div>
                      <div className="font-medium truncate">{item.name}</div>
                    </div>
                  );
                })}
              </div>
            </div>
          ) : (
            <div
              key="tts-workspace"
              className="bg-[#0c1015] border border-[#1e262d] rounded-xl p-5 sm:p-7 space-y-5 transition-opacity duration-200"
            >
              {/* Main Console Header */}
              <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2 border-b border-[#1e262d] pb-4">
                <h2 className="font-serif text-3xl sm:text-4xl tracking-tight text-[#f3f1ec]">
                  What should <span className="italic text-[#2dd4bf] pr-1">Chotu say?</span>
                </h2>
                <div className="flex flex-wrap items-center gap-2 font-sans text-xs text-[#96a3ad] tabular-nums">
                  <span>
                    {wordCount} {wordCount === 1 ? "word" : "words"} · {inputText.length} chars
                  </span>
                </div>
              </div>

              {/* Starter Preset Grid */}
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                {PRESETS.map((chip) => {
                  const isSelected = inputText === chip.text;
                  return (
                    <button
                      key={chip.id}
                      type="button"
                      onClick={() => {
                        setInputText(chip.text);
                        resetAudio();
                        worker.current?.postMessage({
                          type: "prefetch",
                          text: chip.text,
                        });
                      }}
                      className={`group text-left p-2.5 rounded-lg border active:scale-[0.98] transition-all duration-100 ${
                        isSelected
                          ? "border-[#2dd4bf] bg-[#2dd4bf]/[0.08]"
                          : "border-[#1e262d] bg-[#080b0e] hover:border-[#2c3740] hover:bg-[#10161d]"
                      }`}
                    >
                      <div className="flex items-center justify-between font-sans text-[11px] text-[#96a3ad] group-hover:text-[#b8b4ac] mb-0.5">
                        <span>{chip.tag}</span>
                        <span className={isSelected ? "text-[#2dd4bf]" : "opacity-0 group-hover:opacity-100"}>↗</span>
                      </div>
                      <div className="font-sans text-xs font-medium text-[#e4e0d8] group-hover:text-[#f3f1ec] truncate">
                        {chip.label}
                      </div>
                    </button>
                  );
                })}
              </div>

              {/* In-Browser Zero-Shot Voice Cloning Bar (v0.6) */}
              {activeModel.supportsCloning && (
                <div className="rounded-lg border border-[#1e262d] bg-[#080b0e] px-3 py-2.5 flex flex-wrap items-center justify-between gap-2.5">
                  <div className="flex items-center gap-2 min-w-0">
                    <Sparkles className="w-3.5 h-3.5 text-[#2dd4bf] shrink-0" />
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-1.5 font-sans text-xs">
                        <span className="font-medium text-[#f3f1ec]">Clone Your Voice</span>
                        <span className="text-[11px] text-[#96a3ad]">In-Browser</span>
                        {isCloning ? (
                          <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-[#2dd4bf]/15 text-[#2dd4bf] text-[11px] font-mono">
                            <Loader2 className="w-2.5 h-2.5 animate-spin" />
                            <span>{cloneStatus || "Cloning..."}</span>
                          </span>
                        ) : clonedVoice ? (
                          <span className="px-1.5 py-0.5 rounded bg-[#2dd4bf]/15 text-[#2dd4bf] text-[11px] font-mono tabular-nums">
                            Cloned in {Math.round(clonedVoice.ms)} ms · {(clonedVoice.bytes / 1024).toFixed(1)} KB
                          </span>
                        ) : (
                          <span className="text-[11px] text-[#8895a0]">3–10s audio</span>
                        )}
                      </div>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept="audio/*,.wav,.mp3,.ogg,.m4a"
                      onChange={handleUploadAudio}
                      className="hidden"
                    />
                    <button
                      type="button"
                      disabled={isCloning}
                      onClick={toggleRecording}
                      className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border font-sans text-xs font-medium active:scale-[0.98] transition-all duration-100 disabled:opacity-40 ${
                        isRecording
                          ? "border-red-500/80 bg-red-500 text-[#07090b]"
                          : "border-[#242d35] bg-[#0c1015] hover:bg-[#131920] text-[#e4e0d8] hover:border-[#2dd4bf]/50"
                      }`}
                    >
                      {isRecording ? (
                        <>
                          <Square className="w-3 h-3 fill-current" />
                          <span className="font-mono tabular-nums">Stop ({recordSec.toFixed(1)}s)</span>
                        </>
                      ) : (
                        <>
                          <Mic className="w-3.5 h-3.5 text-[#2dd4bf]" />
                          <span>Record Mic</span>
                        </>
                      )}
                    </button>

                    <button
                      type="button"
                      disabled={isCloning || isRecording}
                      onClick={() => fileInputRef.current?.click()}
                      className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border border-[#242d35] bg-[#0c1015] hover:bg-[#131920] hover:border-[#2dd4bf]/50 font-sans text-xs font-medium text-[#e4e0d8] active:scale-[0.98] transition-all duration-100 disabled:opacity-40"
                    >
                      <Upload className="w-3.5 h-3.5 text-[#2dd4bf]" />
                      <span>Upload Audio</span>
                    </button>

                    {clonedVoice && (
                      <a
                        href={clonedVoice.blobUrl}
                        download="my-voice.chotuvp"
                        title="Download 9.1 KB .chotuvp VoicePack"
                        className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border border-[#2dd4bf]/40 bg-[#2dd4bf]/10 hover:bg-[#2dd4bf]/20 font-sans text-xs font-medium text-[#2dd4bf] active:scale-[0.98] transition-all duration-100"
                      >
                        <Download className="w-3.5 h-3.5" />
                        <span>Save .chotuvp</span>
                      </a>
                    )}
                  </div>
                </div>
              )}

              {/* Voice Pill Picker */}
              {activeModel.hasVoices && (
                <div className="space-y-2">
                  <div className="flex items-center justify-between font-sans text-xs">
                    <span className="font-medium text-[#b8b4ac]">Voice</span>
                    <span className="text-[11px] text-[#96a3ad] tabular-nums">
                      {activeModel.dynamicVoices
                        ? activeVoices.length > 0
                          ? `${activeVoices.length} voices · ${activeModel.voiceUnitLabel || "1 KB each"}`
                          : "Loading voices..."
                        : "8 voices · 896 B each"}
                    </span>
                  </div>
                  <div
                    role="radiogroup"
                    aria-label="Select voice"
                    className={`grid grid-cols-2 sm:grid-cols-4 gap-1.5 ${
                      activeModel.dynamicVoices ? "max-h-36 overflow-y-auto pr-1" : ""
                    }`}
                  >
                    {activeVoices.map((v) => {
                      const isSelected = voice === v.id;
                      return (
                        <button
                          key={v.id}
                          type="button"
                          role="radio"
                          aria-checked={isSelected}
                          title={`${v.id} · ${v.accent}`}
                          onClick={() => setVoice(v.id)}
                          className={`flex items-center justify-between px-2.5 py-2 rounded-lg border font-sans text-xs active:scale-[0.98] transition-all duration-100 ${
                            isSelected
                              ? "border-[#2dd4bf] bg-[#2dd4bf] text-[#07090b] font-semibold"
                              : "border-[#1e262d] bg-[#080b0e] text-[#e4e0d8] hover:border-[#2dd4bf]/50 hover:bg-[#10161d]"
                          }`}
                        >
                          <span className="truncate">{v.label}</span>
                          <span
                            className={`text-[10px] font-mono shrink-0 ml-1.5 ${
                              isSelected ? "text-[#07090b]/75" : "text-[#96a3ad]"
                            }`}
                          >
                            {v.accent.replace(" · ", " ")}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Mirror-Layered Live Word & Sentence Highlighting Editor */}
              <form onSubmit={handleSubmit} className="space-y-3.5">
                <div
                  ref={wrapRef}
                  className="relative w-full rounded-xl bg-[#080b0e] border border-[#242d35] focus-within:border-[#2dd4bf] transition-colors overflow-hidden"
                >
                  <div className="absolute inset-0 overflow-hidden pointer-events-none select-none">
                    <div ref={backdropRef} aria-hidden="true" className={`w-full text-transparent ${TEXT_CLS}`}>
                      {inputText}
                    </div>
                  </div>
                  {/* Crisp Instant Active Word Highlight */}
                  {highlightRects.map((r, i) => (
                    <div
                      key={`w-${i}`}
                      aria-hidden="true"
                      className="absolute pointer-events-none rounded-md bg-[#2dd4bf]/30 border-b border-[#2dd4bf]"
                      style={{ left: r.left, top: r.top, width: r.width, height: r.height }}
                    />
                  ))}
                  <textarea
                    ref={textareaRef}
                    placeholder="Type or paste anything you'd like to hear spoken aloud..."
                    value={inputText}
                    onScroll={measureHighlight}
                    onKeyDown={handleEditorKeyDown}
                    onChange={(e) => {
                      setInputText(e.target.value);
                      setIsEditedSinceGen(true);
                    }}
                    className={`relative z-10 block w-full min-h-[168px] max-h-[250px] overflow-y-auto bg-transparent text-[#f3f1ec] placeholder-[#8895a0] focus:outline-none resize-none ${TEXT_CLS}`}
                    rows={5}
                  />
                </div>

                {/* Live Pronunciation & Spoken Word Readout Strip */}
                <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 rounded-lg bg-[#080b0e] border border-[#1e262d] text-xs">
                  <div className="flex items-center gap-2 min-w-0 flex-1">
                    {!isEditedSinceGen && (isPlayingMaster || generating) ? (
                      <>
                        <span className="px-2 py-0.5 rounded-md bg-[#2dd4bf] text-[#07090b] text-[11px] font-semibold shrink-0">
                          Speaking
                        </span>
                        <span className="text-[#2dd4bf] font-medium truncate">
                          {activeSpan ? `“${activeSpan.text}”` : "..."}
                        </span>
                      </>
                    ) : (
                      <>
                        <span className="px-2 py-0.5 rounded-md bg-[#121820] text-[#96a3ad] text-[11px] font-medium shrink-0">
                          Pronunciation
                        </span>
                        <span className="font-mono text-[#b8b4ac] truncate" title={phonemePreview}>
                          {phonemePreview || "Type above to preview pronunciation"}
                        </span>
                      </>
                    )}
                  </div>
                  <div className="hidden sm:flex items-center gap-1.5 text-xs text-[#96a3ad] shrink-0">
                    <span>Ctrl + Enter to speak</span>
                  </div>
                </div>

                {/* Controls Bar: Speed & Quality (v0.1) + Primary Speak Button */}
                <div className={`flex flex-col sm:flex-row items-stretch sm:items-center gap-3 pt-0.5 ${activeModel.hasSpeedLoops ? "justify-between" : "justify-end"}`}>
                  {activeModel.hasSpeedLoops && (
                    <div className="flex flex-wrap items-center gap-2.5">
                      <label className="flex items-center gap-2.5 rounded-lg bg-[#080b0e] border border-[#1e262d] px-3 py-2">
                        <span className="font-sans text-xs font-medium text-[#96a3ad]">
                          Speed
                        </span>
                        <input
                          type="range"
                          min={0.65}
                          max={1.5}
                          step={0.05}
                          value={speed}
                          onChange={(e) => setSpeed(parseFloat(e.target.value))}
                          aria-label="Reading speed"
                          className="w-24 studio-slider"
                        />
                        <span className="font-mono text-xs tabular-nums text-[#2dd4bf] min-w-[2.8rem] text-right">
                          {speed.toFixed(2)}×
                        </span>
                      </label>

                      <label className="flex items-center gap-2.5 rounded-lg bg-[#080b0e] border border-[#1e262d] px-3 py-2">
                        <span className="font-sans text-xs font-medium text-[#96a3ad]">
                          Quality
                        </span>
                        <input
                          type="range"
                          min={1}
                          max={10}
                          step={1}
                          value={numDecLoops}
                          onChange={(e) => setNumDecLoops(parseInt(e.target.value, 10))}
                          aria-label="Voice quality"
                          className="w-24 studio-slider"
                          title="Adjust voice clarity and smoothness (1 to 10)"
                        />
                        <span className="font-sans text-xs font-medium tabular-nums text-[#2dd4bf] min-w-[5.5rem] text-right">
                          {getLoopBadge(numDecLoops)}
                        </span>
                      </label>
                    </div>
                  )}

                  <button
                    type="button"
                    disabled={!generating && !isPlayingMaster && (loading || isSwitchingModel || !inputText.trim())}
                    onClick={generating || isPlayingMaster ? handleStop : triggerGeneration}
                    className={
                      generating || isPlayingMaster
                        ? "px-6 py-2.5 rounded-lg font-sans text-sm font-semibold bg-red-500 hover:bg-red-400 text-[#07090b] active:scale-[0.98] transition-all duration-100 flex items-center justify-center gap-2"
                        : "px-6 py-2.5 rounded-lg font-sans text-sm font-semibold bg-[#f3f1ec] hover:bg-[#2dd4bf] text-[#07090b] active:scale-[0.98] transition-all duration-100 disabled:opacity-40 flex items-center justify-center gap-2"
                    }
                  >
                    {generating || isPlayingMaster ? (
                      <>
                        <Square className="w-3.5 h-3.5 fill-current" />
                        <span>Stop</span>
                      </>
                    ) : isSwitchingModel ? (
                      <>
                        <Loader2 className="w-4 h-4 animate-spin" />
                        <span>Loading...</span>
                      </>
                    ) : (
                      <>
                        <Volume2 className="w-4 h-4" />
                        <span>Speak</span>
                      </>
                    )}
                  </button>
                </div>
              </form>

              {/* Audio Player Bar with Time Remaining */}
              {(currentAudio || (generating && streamDuration > 0)) && (
                <div className="pt-4 border-t border-[#1e262d] flex flex-col sm:flex-row items-center gap-3.5 transition-opacity duration-200">
                  <button
                    type="button"
                    onClick={togglePlay}
                    aria-label={isPlayingMaster ? "Pause playback" : "Play audio"}
                    className="w-10 h-10 rounded-lg shrink-0 flex items-center justify-center bg-[#2dd4bf] hover:bg-[#5eead4] text-[#07090b] active:scale-[0.98] transition-all duration-100"
                  >
                    {isPlayingMaster ? (
                      <Pause className="w-4 h-4 fill-current" />
                    ) : (
                      <Play className="w-4 h-4 fill-current ml-0.5" />
                    )}
                  </button>

                  <div className="flex-1 w-full space-y-1.5">
                    <div className="relative h-2 rounded-full bg-[#080b0e] border border-[#1e262d] overflow-hidden">
                      <div
                        className="absolute inset-y-0 left-0 rounded-full bg-[#2dd4bf] transition-[width] duration-75 ease-linear"
                        style={{ width: `${progressPct}%` }}
                      />
                      <input
                        type="range"
                        min={0}
                        max={totalDuration || 1}
                        step={0.02}
                        value={playbackTime}
                        disabled={!currentAudio || generating}
                        onChange={(e) => {
                          const time = parseFloat(e.target.value);
                          setPlaybackTime(time);
                          streamQueue.current.seekMaster(time);
                        }}
                        aria-label="Seek audio timeline"
                        className="absolute inset-0 w-full h-full opacity-0 cursor-pointer disabled:cursor-default"
                      />
                    </div>

                    <div className="flex justify-between font-sans text-xs text-[#96a3ad] tabular-nums">
                      <span className="font-mono">{formatTime(playbackTime)}</span>
                      <span className="text-[#2dd4bf] font-medium">
                        {currentAudio
                          ? `Ready in ${Math.round(currentAudio.ttfaMs || 0)} ms · ${currentAudio.rtfx.toFixed(1)}× faster than real time`
                          : streamStats
                            ? `Ready in ${Math.round(streamStats.ttfaMs || 0)} ms · ${streamStats.rtf}× faster than real time`
                            : "Generating audio..."}
                      </span>
                      <span className="font-mono">-{formatTime(remainingTime)}</span>
                    </div>
                  </div>

                  {currentAudio && (
                    <a
                      href={currentAudio.url}
                      download="chotu-voice.wav"
                      className="p-2.5 rounded-lg bg-[#080b0e] hover:bg-[#131920] border border-[#242d35] text-[#b8b4ac] hover:text-[#f3f1ec] active:scale-[0.98] transition-all duration-100 shrink-0"
                      title="Save audio as WAV file"
                    >
                      <Download className="w-4 h-4" />
                    </a>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
