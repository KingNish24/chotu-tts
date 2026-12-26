export const VOICES: readonly string[];
export const HF_REPO_ID: string;
export const SAMPLE_RATE: number;

export function isBritishVoice(voice: string): boolean;
export function fetchFile(filename: string, opts?: HubOptions): Promise<Uint8Array>;
export function loadVocab(opts?: HubOptions & { vocab?: unknown }): Promise<Record<string, number>>;
export function ipaToPhonemeIds(ipa: string, vocab: Record<string, number>): number[];
export function phonemize(text: string, opts?: { voice?: string; lang?: string }): Promise<string>;
export function textToPhonemeIds(text: string, opts?: TextOptions): Promise<number[]>;

export interface HubOptions {
  repoId?: string;
  revision?: string;
  cacheDir?: string;
  fetchImpl?: typeof fetch;
}

export interface TextOptions extends HubOptions {
  voice?: string;
  lang?: string;
  vocab?: Record<string, number> | Uint8Array | ArrayBuffer | string;
}

export interface CreateOptions extends TextOptions {
  voice?: string;
  /** "int8" | "fp32" | filename ending in .ctts (default "int8", fetched from HF). */
  model?: string;
  encWindow?: number;
  decWindow?: number;
  modelBytes?: Uint8Array | ArrayBuffer;
  voiceBytes?: Uint8Array | ArrayBuffer;
  wasmUrl?: string;
  /** Set false to skip the relaxed-SIMD build and use base SIMD128 (default true). */
  relaxedSimd?: boolean;
  moduleFactory?: (opts?: Record<string, unknown>) => Promise<unknown>;
}

export interface StreamOptions {
  voice?: string;
  voiceBytes?: Uint8Array | ArrayBuffer;
  lang?: string;
  chunkSize?: number;
  lookahead?: number;
  chunkGrowth?: number;
}

export class ChotuTTS {
  readonly sampleRate: number;
  voice: string;
  static create(opts?: CreateOptions): Promise<ChotuTTS>;
  loadVoice(voice: string, voiceBytes?: Uint8Array | ArrayBuffer): Promise<void>;
  synthesizeIds(ids: Iterable<number>): Float32Array;
  synthesizePhonemes(ipa: string): Float32Array;
  synthesize(text: string, opts?: StreamOptions): Promise<Float32Array>;
  streamIds(ids: Iterable<number>, opts?: StreamOptions): AsyncGenerator<Float32Array>;
  streamPhonemes(ipa: string, opts?: StreamOptions): AsyncGenerator<Float32Array>;
  stream(text: string, opts?: StreamOptions): AsyncGenerator<Float32Array>;
}

export default ChotuTTS;
