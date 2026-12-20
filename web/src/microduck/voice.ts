/**
 * On-headset, fully offline wake-word style voice commands for the Microduck MR scene.
 *
 * Engine: monosklet (Vosk + Kaldi compiled to WebAssembly) running in a dedicated Web Worker, so
 * recognition never blocks the 3D render loop and needs no SharedArrayBuffer / COOP / COEP.
 * Model: vosk-model-small-cn-0.22 (~68 MB USTAR tar -> packed in public/models/microduck/asr/),
 * downloaded once and kept in the browser Cache Storage by monosklet.
 *
 * Command set (kept tiny on purpose, matched strictly so random chatter is ignored):
 *   "你好"      -> polite bow
 *   "金鸡独立"  -> stand on one foot (flamingo-cycle, holds 2 s)
 *   "跳两下"    -> happy hop x2 (two single hops)
 *   "转两圈"    -> spin in place two full counter-clockwise turns
 *   "小鸭小鸭"  -> nod + open beak + quack, "我在" floating above its head
 */
import {
  createVoskletMonoWorker,
  type WorkerVoskletMono,
  type WorkerModelSession,
  type WorkerStreamingRecognizer
} from "monosklet/worker";

export type VoiceCommand = "hello" | "flamingo" | "hop" | "spin" | "summon" | "unknown";
export type VoiceState = "idle" | "loading" | "listening" | "error" | "denied" | "unsupported";

export interface VoiceStatus {
  state: VoiceState;
  detail: string;
  lastText: string;
  lastCommand: VoiceCommand | "";
  lastAt: number;
  heard: string[];
  micReady: boolean;
}

export interface VoiceOptions {
  modelUrl?: string;
  modelId?: string;
  storagePath?: string;
  onCommand?: (cmd: VoiceCommand, text: string) => void;
  onText?: (text: string) => void;
  onStatus?: (status: VoiceStatus) => void;
}

const DEFAULT_MODEL_URL = "/models/microduck/asr/cn-small.tar";
const DEFAULT_MODEL_ID = "vosk-model-small-cn-0.22";
const DEFAULT_STORAGE_PATH = "MicroduckCn";
const RUNTIME_BASE = "/monosklet/";
/**
 * Closed-vocabulary Vosk grammar: the small CN model ships without a multi-character phrase
 * lexicon (only 你好 is a single word), but it DOES contain the individual words below. Listing
 * them as space-separated phrases constrains the decoder to just these commands — this is what
 * makes real headset-mic speech reliable instead of free-decoding to random sentences.
 * Verified on the bundled model: all 5 commands decode exactly, other speech → [unk].
 */
const COMMAND_GRAMMAR = JSON.stringify([
  "你好",
  "您好",
  "金 鸡 独 立",
  "经 济 独 立",
  "跳 两 下",
  "跳 两",
  "转 两 圈",
  "转 圈",
  "小 鸭 小 鸭",
  "小 鸭",
  "[unk]"
]);
/** 16 kHz matches the Vosk model; 1024 samples = 64 ms per block */
const TARGET_SAMPLE_RATE = 16000;
const BLOCK_SAMPLES = 1024;

/** Collapse spaces/punctuation Vosk sometimes inserts between Chinese tokens; drop [unk] markers. */
export function normalizeSpeech(text: string): string {
  return (text || "")
    .replace(/\[unk\]/gi, "")
    .replace(/[\s，。！？、,.!?:：;；"“”'‘’~～\-_]/g, "")
    .toLowerCase();
}

/** Strict keyword matcher so background chatter / partial words do not trigger motions. */
export function matchCommand(text: string): VoiceCommand {
  const t = normalizeSpeech(text);
  if (!t) return "unknown";
  if (/你好|您好/.test(t) && t.length <= 10) return "hello";
  // grammar usually yields the exact word 金鸡独立; free decoding (old model behaviour) may give 经济独立
  if (/金鸡独立|金鸡|金独立|经济独立|单脚独立|独立单脚/.test(t)) return "flamingo";
  if (/跳两下|跳2下|跳两|跳一下|跳下|条两下|挑两下|调两下|跳跳/.test(t)) return "hop";
  if (/转两圈|转2圈|转两|赚两圈|专两圈|砖两圈|转两全|转两拳|转圈/.test(t)) return "spin";
  if (
    /小鸭.{0,2}小鸭|小鸭鸭|^小鸭$|小丫.{0,2}小丫|^小丫$|小亚.{0,2}小亚|^小亚$|小雅.{0,2}小雅|^小雅$|小压.{0,2}小压|^小压$/.test(
      t
    )
  )
    return "summon";
  return "unknown";
}

export class VoiceRecognizer {
  readonly status: VoiceStatus = {
    state: "idle",
    detail: "语音未启动",
    lastText: "",
    lastCommand: "",
    lastAt: 0,
    heard: [],
    micReady: false
  };

  private readonly opts: VoiceOptions;
  private engine: WorkerVoskletMono | null = null;
  private model: WorkerModelSession | null = null;
  private enginePromise: Promise<void> | null = null;
  private rec: WorkerStreamingRecognizer | null = null;
  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private transferer: AudioWorkletNode | null = null;
  private chain: Promise<void> = Promise.resolve();
  private generation = 0;
  private listening = false;
  private micDenied = false;
  private micPromise: Promise<boolean> | null = null;
  // diagnostics exposed via debug.voiceInfo() (mic level, recognizer config)
  private usingGrammar = false;
  private ctxSampleRate = 0;
  private inputBlocks = 0;
  private inputPeak = 0;
  private inputRms = 0;

  constructor(opts: VoiceOptions = {}) {
    this.opts = opts;
  }

  get isListening(): boolean {
    return this.listening;
  }

  get audioInfo(): { grammar: boolean; sampleRate: number; blocks: number; peak: number; rms: number } {
    return {
      grammar: this.usingGrammar,
      sampleRate: this.ctxSampleRate,
      blocks: this.inputBlocks,
      peak: +this.inputPeak.toFixed(4),
      rms: +this.inputRms.toFixed(4)
    };
  }

  private setStatus(state: VoiceState, detail: string): void {
    this.status.state = state;
    this.status.detail = detail;
    this.opts.onStatus?.({ ...this.status, heard: [...this.status.heard] });
  }

  /** Kick off loading the WASM runtime + model (cached after the first launch). Safe to call early. */
  async warmup(): Promise<boolean> {
    try {
      if (!this.enginePromise) this.enginePromise = this.initEngine();
      await this.enginePromise;
      return true;
    } catch (err) {
      this.enginePromise = null;
      this.setStatus("error", `语音模型加载失败：${err instanceof Error ? err.message : String(err)}`);
      return false;
    }
  }

  private async initEngine(): Promise<void> {
    if (typeof Worker === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      throw new Error("当前浏览器不支持 Web Worker / 麦克风");
    }
    this.setStatus("loading", "启动离线语音引擎…");
    const engine = await createVoskletMonoWorker({
      logLevel: -1,
      workerUrl: `${RUNTIME_BASE}worker.js`,
      glueUrl: `${RUNTIME_BASE}Vosklet.single.js`,
      wasmUrl: `${RUNTIME_BASE}Vosklet.single.wasm`
    });
    this.engine = engine;
    this.setStatus("loading", "加载中文语音模型（首次约 68MB，之后走缓存）…");
    const model = await engine.loadModel({
      url: this.opts.modelUrl ?? DEFAULT_MODEL_URL,
      id: this.opts.modelId ?? DEFAULT_MODEL_ID,
      storagePath: this.opts.storagePath ?? DEFAULT_STORAGE_PATH
    });
    this.model = model;
    this.setStatus("idle", "语音模型已就绪");
  }

  /**
   * Ask for the microphone (must be called from a user gesture the first time; the browser
   * remembers the grant afterwards). The stream is kept so XR can start listening immediately.
   */
  async ensureMic(): Promise<boolean> {
    if (this.stream && this.stream.getAudioTracks().some((t) => t.readyState === "live")) {
      this.status.micReady = true;
      return true;
    }
    if (this.micPromise) return this.micPromise;
    const pending = this.requestMic().finally(() => {
      if (this.micPromise === pending) this.micPromise = null;
    });
    this.micPromise = pending;
    return pending;
  }

  private async requestMic(): Promise<boolean> {
    if (!navigator.mediaDevices?.getUserMedia) {
      this.setStatus("unsupported", "当前浏览器没有麦克风接口");
      throw new Error("getUserMedia unavailable");
    }
    try {
      this.setStatus("loading", "请求麦克风权限…");
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        video: false
      });
      this.stream = stream;
      this.status.micReady = true;
      this.micDenied = false;
      if (!this.listening) this.setStatus("idle", "麦克风已就绪，进入 MR 后开始听");
      return true;
    } catch (err) {
      const name = err instanceof DOMException ? err.name : "";
      const denied = name === "NotAllowedError" || name === "SecurityError" || name === "PermissionDeniedError";
      this.micDenied = denied;
      this.setStatus(denied ? "denied" : "error", denied ? "麦克风权限被拒绝，请在浏览器设置里允许" : `无法打开麦克风：${String(err)}`);
      throw err;
    }
  }

  /** Start continuous listening. Requires the model + a live mic stream. */
  async start(): Promise<boolean> {
    if (this.listening) return true;
    const ok = await this.warmup();
    if (!ok) return false;
    if (this.micDenied && !this.status.micReady) {
      this.setStatus("denied", "麦克风未授权：请回到页面点「启用语音」允许麦克风");
      return false;
    }
    try {
      await this.ensureMic();
    } catch {
      return false;
    }
    if (!this.model || !this.stream) return false;
    this.stopPipeline(); // clear any stale audio nodes from a previous session
    const gen = ++this.generation;

    let ctx: AudioContext;
    try {
      ctx = new AudioContext({ sampleRate: TARGET_SAMPLE_RATE });
    } catch {
      ctx = new AudioContext();
    }
    this.audioCtx = ctx;
    this.ctxSampleRate = ctx.sampleRate;
    this.inputBlocks = 0;
    this.inputPeak = 0;
    this.inputRms = 0;
    try {
      await ctx.resume();
      const sampleRate = ctx.sampleRate;
      const rec = await this.createRecognizer(gen, sampleRate);
      this.rec = rec;
      const source = ctx.createMediaStreamSource(this.stream);
      const transferer = await this.engine!.createTransferer(ctx, BLOCK_SAMPLES);
      this.source = source;
      this.transferer = transferer;
      transferer.port.onmessage = (ev: MessageEvent) => {
        const block = ev.data as Float32Array;
        if (!(block instanceof Float32Array) || gen !== this.generation) return;
        // mic level telemetry (so debug.voiceInfo() shows whether real audio is reaching the ASR)
        let peak = 0;
        let sum = 0;
        for (let i = 0; i < block.length; i++) {
          const v = block[i];
          const a = v < 0 ? -v : v;
          if (a > peak) peak = a;
          sum += v * v;
        }
        this.inputBlocks++;
        const rms = Math.sqrt(sum / Math.max(1, block.length));
        // rolling peak/rms so debug.voiceInfo() stays informative between utterances
        this.inputPeak = Math.max(peak, this.inputPeak * 0.995);
        this.inputRms = Math.max(rms, this.inputRms * 0.97);
        this.chain = this.chain
          .then(async () => {
            if (gen !== this.generation) return;
            const active = this.rec;
            if (!active) return;
            const seg = await active.accept(block);
            if (seg) this.handleSegment(seg);
          })
          .catch((err) => {
            console.warn("vosk accept failed", err);
          });
      };
      source.connect(transferer);
      this.listening = true;
      this.setStatus("listening", "正在听：你好 / 金鸡独立 / 跳两下 / 转两圈 / 小鸭小鸭");
      return true;
    } catch (err) {
      this.stopPipeline();
      this.setStatus("error", `语音启动失败：${err instanceof Error ? err.message : String(err)}`);
      return false;
    }
  }

  private async createRecognizer(gen: number, sampleRate: number): Promise<WorkerStreamingRecognizer> {
    void gen;
    const model = this.model!;
    // Closed-vocabulary grammar is the key to real-mic reliability: it stops the small model from
    // free-associating noisy speech into unrelated sentences. Fall back to free decoding only if
    // the model rejects the grammar for some reason.
    try {
      const rec = await model.createRecognizer({ sampleRate, grammar: COMMAND_GRAMMAR });
      this.usingGrammar = true;
      return rec;
    } catch (err) {
      console.warn("grammar recognizer failed; falling back to free decoding", err);
      this.usingGrammar = false;
      return model.createRecognizer({ sampleRate });
    }
  }

  private handleSegment(raw: string): void {
    if (!this.listening) return;
    const normalized = normalizeSpeech(raw);
    if (!normalized) return;
    const cmd = matchCommand(normalized);
    const now = performance.now() / 1000;
    this.status.lastText = normalized;
    this.status.lastAt = now;
    if (cmd !== "unknown") {
      this.status.lastCommand = cmd;
      this.status.heard.push(normalized);
      if (this.status.heard.length > 12) this.status.heard.shift();
    }
    this.opts.onText?.(normalized);
    this.opts.onStatus?.({ ...this.status, heard: [...this.status.heard] });
    if (cmd !== "unknown") this.opts.onCommand?.(cmd, normalized);
  }

  private stopPipeline(): void {
    this.listening = false;
    try {
      if (this.transferer) this.transferer.port.onmessage = null;
      this.source?.disconnect();
      this.transferer?.disconnect();
    } catch {
      // ignore
    }
    this.source = null;
    this.transferer = null;
    const rec = this.rec;
    this.rec = null;
    if (rec) void rec.cancel().catch(() => {});
    const ctx = this.audioCtx;
    this.audioCtx = null;
    if (ctx) void ctx.close().catch(() => {});
  }

  /** Stop listening and release the microphone (the loaded model stays cached for the next start). */
  stop(): void {
    this.generation++;
    this.stopPipeline();
    if (this.stream) {
      for (const track of this.stream.getTracks()) track.stop();
      this.stream = null;
    }
    this.status.micReady = false;
    this.setStatus("idle", "语音已暂停");
  }

  /** Release every resource including the worker (page teardown / hot reload). */
  async dispose(): Promise<void> {
    this.stop();
    try {
      await this.engine?.dispose();
    } catch {
      // ignore
    }
    this.engine = null;
    this.model = null;
    this.enginePromise = null;
  }

  /** Debug helper: try loading an arbitrary tar as a separate one-off worker (does not touch main state). */
  async probeModel(url: string, id: string): Promise<{ ok: boolean; err?: string }> {
    let engine: WorkerVoskletMono | null = null;
    try {
      engine = await createVoskletMonoWorker({
        logLevel: 0,
        workerUrl: `${RUNTIME_BASE}worker.js`,
        glueUrl: `${RUNTIME_BASE}Vosklet.single.js`,
        wasmUrl: `${RUNTIME_BASE}Vosklet.single.wasm`
      });
      await engine.loadModel({ url, id, storagePath: `Probe${Date.now()}` });
      return { ok: true };
    } catch (err) {
      return { ok: false, err: err instanceof Error ? err.message : String(err) };
    } finally {
      try {
        await engine?.dispose();
      } catch {
        // ignore
      }
    }
  }

  /** Feed a recorded 16-bit WAV through the same model (desktop / headless verification). */
  async transcribeWav(url: string, useGrammar = true): Promise<{ text: string; command: VoiceCommand; ms: number; grammar: boolean }> {
    return this.transcribeWavWithGrammar(url, useGrammar ? COMMAND_GRAMMAR : undefined);
  }

  /** Feed a WAV through the model with an explicit Vosk JSON grammar (or none) — for probing vocab. */
  async transcribeWavWithGrammar(
    url: string,
    grammarJson?: string
  ): Promise<{ text: string; command: VoiceCommand; ms: number; grammar: boolean }> {
    if (!(await this.warmup())) throw new Error(this.status.detail);
    const t0 = performance.now();
    const ab = await (await fetch(url)).arrayBuffer();
    const oc = new OfflineAudioContext(1, 1, TARGET_SAMPLE_RATE);
    const audio = await oc.decodeAudioData(ab);
    const pcm = audio.getChannelData(0);
    const blocks: Float32Array[] = [];
    for (let i = 0; i < pcm.length; i += BLOCK_SAMPLES) {
      blocks.push(pcm.slice(i, i + BLOCK_SAMPLES));
    }
    const model = this.model!;
    const res = await model.transcribe(blocks.map((b) => b.slice()), {
      sampleRate: audio.sampleRate,
      grammar: grammarJson || undefined
    });
    const text = normalizeSpeech(res.text);
    return { text, command: matchCommand(text), ms: Math.round(performance.now() - t0), grammar: !!grammarJson };
  }
}