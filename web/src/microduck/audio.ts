/**
 * Tiny WebAudio synthesizer for the Microduck: a synthesized "quack" (petted reaction).
 * No audio assets — everything is generated with oscillators / filters. The AudioContext is
 * created lazily and resumed on the first user gesture (browser autoplay policy).
 */
export class QuackAudio {
  private ctx: AudioContext | null = null;
  private master: GainNode | null = null;
  private lastQuackAt = 0;
  private clipCache = new Map<string, Promise<AudioBuffer>>();
  private currentClip: AudioBufferSourceNode | null = null;
  private clipGain: GainNode | null = null;

  /** must be called from a user gesture (click / pinch / XR enter) to unlock audio */
  resume(): void {
    try {
      if (!this.ctx) {
        const Ctor: typeof AudioContext | undefined =
          window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
        if (!Ctor) return;
        this.ctx = new Ctor();
        this.master = this.ctx.createGain();
        this.master.gain.value = 0.55;
        this.master.connect(this.ctx.destination);
      }
      if (this.ctx.state === "suspended") void this.ctx.resume();
    } catch {
      // audio unavailable — ignore
    }
  }

  /** double "quack-quack"; pitch varies slightly each time so it doesn't sound robotic */
  quack(pitch = 1): void {
    const ctx = this.ctx;
    const master = this.master;
    if (!ctx || !master) return;
    if (ctx.state === "suspended") void ctx.resume();
    const now = ctx.currentTime;
    const p = pitch * (0.94 + Math.random() * 0.12);
    this.emit(now + 0.01, 0.15, p);
    this.emit(now + 0.185, 0.125, p * 1.08);
    this.lastQuackAt = performance.now();
  }

  get lastAt(): number {
    return this.lastQuackAt;
  }

  /** Play a real recorded clip (official microduck emotion wav). Cached after the first decode. */
  playClip(url: string, volume = 0.95): void {
    this.resume();
    const ctx = this.ctx;
    const master = this.master;
    if (!ctx || !master) return;
    if (ctx.state === "suspended") void ctx.resume();
    let pending = this.clipCache.get(url);
    if (!pending) {
      pending = fetch(url)
        .then((r) => {
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          return r.arrayBuffer();
        })
        .then((ab) => ctx.decodeAudioData(ab));
      this.clipCache.set(url, pending);
      pending.catch(() => this.clipCache.delete(url));
    }
    void pending
      .then((buffer) => {
        if (this.ctx !== ctx) return;
        this.stopClip();
        const src = ctx.createBufferSource();
        src.buffer = buffer;
        const g = ctx.createGain();
        g.gain.value = volume;
        src.connect(g).connect(master);
        this.currentClip = src;
        this.clipGain = g;
        src.onended = () => {
          if (this.currentClip === src) {
            this.currentClip = null;
            this.clipGain = null;
          }
        };
        src.start();
      })
      .catch((err) => console.warn("clip playback failed:", url, err));
  }

  /** Stop any clip that is currently playing. */
  stopClip(): void {
    const src = this.currentClip;
    if (!src) return;
    this.currentClip = null;
    this.clipGain = null;
    try {
      src.onended = null;
      src.stop();
      src.disconnect();
    } catch {
      // already stopped
    }
  }

  get clipPlaying(): boolean {
    return this.currentClip !== null;
  }

  private emit(t0: number, dur: number, pitch: number): void {
    const ctx = this.ctx!;
    const master = this.master!;
    // duck-like buzzy source: sawtooth with a fast downward pitch glide + nasal formants
    const osc = ctx.createOscillator();
    osc.type = "sawtooth";
    osc.frequency.setValueAtTime(330 * pitch, t0);
    osc.frequency.exponentialRampToValueAtTime(245 * pitch, t0 + dur * 0.55);
    osc.frequency.exponentialRampToValueAtTime(205 * pitch, t0 + dur);
    // nasal quack roughness: 38 Hz vibrato on the pitch
    const lfo = ctx.createOscillator();
    lfo.frequency.value = 38;
    const lfoGain = ctx.createGain();
    lfoGain.gain.value = 16;
    lfo.connect(lfoGain).connect(osc.frequency);

    // two parallel band-pass "vowel" formants
    const f1 = ctx.createBiquadFilter();
    f1.type = "bandpass";
    f1.frequency.setValueAtTime(980 * pitch, t0);
    f1.frequency.exponentialRampToValueAtTime(760 * pitch, t0 + dur);
    f1.Q.value = 2.4;
    const f2 = ctx.createBiquadFilter();
    f2.type = "bandpass";
    f2.frequency.value = 1950 * pitch;
    f2.Q.value = 3.2;
    const g1 = ctx.createGain();
    g1.gain.value = 1.0;
    const g2 = ctx.createGain();
    g2.gain.value = 0.45;
    const mix = ctx.createGain();
    osc.connect(f1);
    osc.connect(f2);
    f1.connect(g1).connect(mix);
    f2.connect(g2).connect(mix);

    // snappy attack, short decay: "quack"
    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, t0);
    env.gain.exponentialRampToValueAtTime(0.9, t0 + 0.012);
    env.gain.exponentialRampToValueAtTime(0.42, t0 + dur * 0.62);
    env.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    mix.connect(env).connect(master);

    osc.start(t0);
    lfo.start(t0);
    osc.stop(t0 + dur + 0.03);
    lfo.stop(t0 + dur + 0.03);
  }
}