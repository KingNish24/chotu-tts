// Unified Web Audio player & streamer with precise scheduling and timeline tracking
export class AudioStreamQueue {
  constructor(sampleRate = 24000) {
    this.sampleRate = sampleRate;
    this.ctx = null;
    this.nextStartTime = 0;
    this.activeNodes = [];
    this.isPlaying = false;

    // Master audio state
    this.masterBuffer = null;
    this.masterSource = null;
    this.playStartTime = 0;
    this.pauseOffset = 0;

    // Live streaming timeline
    this.streamZeroTime = 0;
    this.isStreaming = false;
    this.gapTotal = 0;
    this.lastReportedTime = 0;
    this.userPaused = false;

    // Callbacks & chunk recording for partial master fallback
    this.onTimeUpdate = null;
    this.onPlayStateChange = null;
    this.streamChunks = [];
    this._rafId = null;
  }

  _createCtx() {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtx({ sampleRate: this.sampleRate });
    this.analyser = ctx.createAnalyser();
    this.analyser.fftSize = 128;
    this.analyser.smoothingTimeConstant = 0.78;
    this.analyser.connect(ctx.destination);
    this._freqData = new Uint8Array(this.analyser.frequencyBinCount);
    return ctx;
  }

  init() {
    this.stop();
    if (!this.ctx || this.ctx.state === "closed") this.ctx = this._createCtx();
    if (this.ctx.state === "suspended") this.ctx.resume();
    this.streamZeroTime = this.ctx.currentTime;
    this.nextStartTime = this.ctx.currentTime;
    this.gapTotal = 0;
    this.lastReportedTime = 0;
    this.userPaused = false;
    this.isPlaying = true;
    this.isStreaming = true;
    this.streamChunks = [];
    this.masterBuffer = null;
    this._startTicker();
    this.onPlayStateChange?.(true);
  }

  enqueue(float32Array) {
    if (!this.ctx || !this.isStreaming) return;
    if (this.ctx.state === "suspended" && !this.userPaused) this.ctx.resume();

    this.streamChunks.push(float32Array);

    const buffer = this.ctx.createBuffer(1, float32Array.length, this.sampleRate);
    buffer.getChannelData(0).set(float32Array);

    const source = this.ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(this.analyser || this.ctx.destination);

    const startTime = Math.max(this.ctx.currentTime + 0.05, this.nextStartTime);
    if (startTime > this.nextStartTime) this.gapTotal += startTime - this.nextStartTime;
    source.start(startTime);
    this.nextStartTime = startTime + buffer.duration;
    
    if (!this.userPaused) {
      if (this.ctx.state === "suspended") {
        this.ctx.resume();
      }
      const wasPlaying = this.isPlaying;
      this.isPlaying = true;
      this._startTicker();
      if (!wasPlaying) this.onPlayStateChange?.(true);
    }

    this.activeNodes.push(source);
    source.onended = () => {
      const idx = this.activeNodes.indexOf(source);
      if (idx !== -1) this.activeNodes.splice(idx, 1);
      if (this.activeNodes.length === 0 && this.isStreaming) {
        this.pauseOffset = this.getCurrentTime();
        this.isPlaying = false;
        this._stopTicker();
        this.onPlayStateChange?.(false);
      }
    };
  }

  setMasterAudio(float32Array) {
    if (!this.ctx) this.ctx = this._createCtx();
    this.masterBuffer = this.ctx.createBuffer(1, float32Array.length, this.sampleRate);
    this.masterBuffer.getChannelData(0).set(float32Array);
  }

  finalizePartialMaster() {
    this.stopNodesOnly();
    if (this.ctx && this.ctx.state === "running") {
      this.ctx.suspend().catch(() => {});
    }
    this.pauseOffset = 0;
    this.isStreaming = false;
    this.isPlaying = false;
    this.userPaused = false;
    this.lastReportedTime = 0;
    this._stopTicker();
    this.onPlayStateChange?.(false);
    this.onTimeUpdate?.(0);

    if (this.masterBuffer) {
      const totalLen = this.masterBuffer.length;
      return this.masterBuffer.getChannelData(0).slice(0, totalLen);
    }
    if (this.streamChunks.length === 0 || !this.ctx) return null;
    const totalLen = this.streamChunks.reduce((acc, c) => acc + c.length, 0);
    const full = new Float32Array(totalLen);
    let offset = 0;
    for (const c of this.streamChunks) {
      full.set(c, offset);
      offset += c.length;
    }
    this.setMasterAudio(full);
    return full;
  }

  handoffToMaster(fullFloat32Array) {
    if (!this.ctx) this.ctx = this._createCtx();
    this.setMasterAudio(fullFloat32Array);

    if (!this.isStreaming) {
      this.stopNodesOnly();
      this.isPlaying = false;
      return;
    }

    if (this.userPaused) {
      this.pauseOffset = this.getCurrentTime();
      this.stopNodesOnly();
      this.isStreaming = false;
      this.isPlaying = false;
      return;
    }

    if (this.activeNodes.length === 0) {
      this.stopNodesOnly();
      this.isStreaming = false;
      this.isPlaying = false;
      this.pauseOffset = 0;
      this._stopTicker();
      this.onPlayStateChange?.(false);
      this.onTimeUpdate?.(0);
      return;
    }

    const curTime = Math.max(0, this.getCurrentTime());
    if (curTime >= this.masterBuffer.duration - 0.05) {
      this.stopNodesOnly();
      this.isStreaming = false;
      this.isPlaying = false;
      this.pauseOffset = 0;
      this._stopTicker();
      this.onPlayStateChange?.(false);
      this.onTimeUpdate?.(0);
      return;
    }

    this.stopNodesOnly();
    this.isStreaming = false;
    this.playMaster(curTime, false);
  }

  handoff() {
    if (!this.ctx || !this.masterBuffer || !this.isStreaming) return;
    const wasPlaying = this.isPlaying;
    const offset = this.getCurrentTime();
    this.stopNodesOnly();
    this.pauseOffset = offset;
    this.isStreaming = false;
    if (wasPlaying) this.playMaster(offset);
    else if (this.onTimeUpdate) this.onTimeUpdate(offset);
  }

  playMaster(offset = null, allowEndReset = true) {
    if (!this.masterBuffer && this.streamChunks.length > 0) this.finalizePartialMaster();
    if (!this.masterBuffer || !this.ctx) return;
    this.stopNodesOnly();
    this.userPaused = false;
    if (this.ctx.state === "suspended") {
      this.ctx.resume();
    }

    if (offset !== null) {
      this.pauseOffset = Math.max(0, Math.min(offset, this.masterBuffer.duration));
      if (allowEndReset && this.pauseOffset >= this.masterBuffer.duration - 0.05) {
        this.pauseOffset = 0;
      }
    } else if (allowEndReset && this.pauseOffset >= this.masterBuffer.duration - 0.05) {
      this.pauseOffset = 0;
    }

    this.masterSource = this.ctx.createBufferSource();
    this.masterSource.buffer = this.masterBuffer;
    this.masterSource.connect(this.analyser || this.ctx.destination);

    this.playStartTime = this.ctx.currentTime - this.pauseOffset;
    this.masterSource.start(0, this.pauseOffset);
    this.isPlaying = true;
    this.isStreaming = false;
    this.userPaused = false;
    this.lastReportedTime = this.pauseOffset;

    this.masterSource.onended = () => {
      if (this.getCurrentTime() >= this.getDuration() - 0.05) {
        this.isPlaying = false;
        this.pauseOffset = 0;
        this._stopTicker();
        this.onPlayStateChange?.(false);
        if (this.onTimeUpdate) this.onTimeUpdate(0);
      }
    };

    this._startTicker();
    this.onPlayStateChange?.(true);
  }

  async pause() {
    if (!this.ctx) return;
    if (this.isStreaming) {
      this.userPaused = true;
      this.isPlaying = false;
      this._stopTicker();
      this.onPlayStateChange?.(false);
      if (this.ctx.state === "running") {
        await this.ctx.suspend();
      }
    } else if (this.isPlaying) {
      this.pauseOffset = this.getCurrentTime();
      this.stopNodesOnly();
      this.userPaused = true;
      this.isPlaying = false;
      this._stopTicker();
      this.onPlayStateChange?.(false);
    }
  }

  async resume() {
    if (!this.ctx) return;
    if (this.isStreaming) {
      if (!this.userPaused) return;
      this.userPaused = false;
      this.isPlaying = true;
      try { await this.ctx.resume(); } catch {}
      this._startTicker();
      this.onPlayStateChange?.(true);
    } else {
      if (this.masterBuffer) {
        this.playMaster(this.pauseOffset);
      }
    }
  }

  seekMaster(targetSeconds) {
    if (!this.masterBuffer && this.streamChunks.length > 0) this.finalizePartialMaster();
    const wasPlaying = this.isPlaying && !this.userPaused;
    this.stopNodesOnly();
    this.pauseOffset = Math.max(0, Math.min(targetSeconds, this.masterBuffer ? this.masterBuffer.duration : 0));
    this.lastReportedTime = this.pauseOffset;
    this.onTimeUpdate?.(this.pauseOffset);
    if (wasPlaying) {
      this.playMaster(this.pauseOffset);
    } else {
      this.isPlaying = false;
      this._stopTicker();
      this.onPlayStateChange?.(false);
    }
  }

  getCurrentTime() {
    if (!this.ctx) return 0;
    if (this.isStreaming) {
      const scheduled = this.nextStartTime - this.streamZeroTime - this.gapTotal;
      const rawTime = Math.max(0, Math.min(this.ctx.currentTime - this.streamZeroTime - this.gapTotal, scheduled));
      this.lastReportedTime = Math.max(this.lastReportedTime, rawTime);
      return this.lastReportedTime;
    }
    if (this.masterBuffer && this.masterSource && this.isPlaying) {
      return Math.min(this.ctx.currentTime - this.playStartTime, this.masterBuffer.duration);
    }
    return this.pauseOffset || 0;
  }

  getDuration() {
    if (this.masterBuffer) return this.masterBuffer.duration;
    if (this.streamChunks.length > 0) {
      const totalLen = this.streamChunks.reduce((acc, c) => acc + c.length, 0);
      return totalLen / this.sampleRate;
    }
    return 0;
  }

  stopNodesOnly() {
    for (const node of this.activeNodes) {
      if (!node) continue;
      node.onended = null;
      try { node.disconnect(); } catch {}
      try { node.stop(0); } catch {}
    }
    this.activeNodes = [];
    if (this.masterSource) {
      this.masterSource.onended = null;
      try { this.masterSource.disconnect(); } catch {}
      try { this.masterSource.stop(0); } catch {}
      this.masterSource = null;
    }
  }

  stop() {
    this.stopNodesOnly();
    if (this.ctx && this.ctx.state === "running") {
      this.ctx.suspend().catch(() => {});
    }
    this.nextStartTime = 0;
    this.pauseOffset = 0;
    this.gapTotal = 0;
    this.userPaused = false;
    this.isPlaying = false;
    this.isStreaming = false;
    this.streamChunks = [];
    this.masterBuffer = null;
    this.lastReportedTime = 0;
    this._stopTicker();
    this.onTimeUpdate?.(0);
    this.onPlayStateChange?.(false);
  }

  _startTicker() {
    this._stopTicker();
    const tick = () => {
      if (this.isPlaying && this.onTimeUpdate) this.onTimeUpdate(this.getCurrentTime());
      this._rafId = requestAnimationFrame(tick);
    };
    this._rafId = requestAnimationFrame(tick);
  }

  _stopTicker() {
    if (this._rafId) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
  }
}
