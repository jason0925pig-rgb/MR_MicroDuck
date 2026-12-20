/**
 * Tiny MLP runner for the official Microduck ONNX policies.
 *
 * The exported ONNX graphs are exactly:
 *   obs_norm -> Gemm(61,512) -> ELU -> Gemm(512,256) -> ELU -> Gemm(256,128) -> ELU -> Gemm(128,14)
 * and `tools/microduck_sim/export_onnx_to_bin.py` dumps those weights into a raw Float32 blob:
 *   mean[obsLen] | std[obsLen] | (b[out] | W[out*in]) x layers
 *
 * Source policies: https://huggingface.co/pollen-robotics/microduck-policies
 */
export interface PolicyManifestEntry {
  file: string;
  source: string;
  obs_len: number;
  layer_shapes: [number, number][];
  activation: string;
  elu_alpha: number;
  default_joint_pos: number[];
  joint_names: string[];
  action_scale: number;
  command_names: string[];
  observation_names: string[];
  bytes: number;
}

export interface PolicyManifest {
  note: string;
  policies: Record<string, PolicyManifestEntry>;
}

interface Layer {
  in: number;
  out: number;
  w: Float32Array;
  b: Float32Array;
}

export class PolicyNet {
  readonly name: string;
  readonly obsLen: number;
  readonly layers: Layer[] = [];
  readonly eluAlpha: number;
  readonly actionLen: number;
  private readonly mean: Float32Array;
  private readonly std: Float32Array;
  private readonly buf0: Float32Array;
  private readonly buf1: Float32Array;
  private readonly out: Float32Array;

  constructor(name: string, entry: PolicyManifestEntry, buffer: ArrayBuffer) {
    this.name = name;
    this.obsLen = entry.obs_len;
    this.eluAlpha = entry.elu_alpha ?? 1.0;
    let off = 0;
    const f32 = new Float32Array(buffer);
    this.mean = f32.slice(off, off + this.obsLen);
    off += this.obsLen;
    this.std = f32.slice(off, off + this.obsLen);
    off += this.obsLen;
    for (let l = 0; l < entry.layer_shapes.length; l++) {
      const [out, inp] = entry.layer_shapes[l];
      const b = f32.slice(off, off + out);
      off += out;
      const w = f32.slice(off, off + out * inp);
      off += out * inp;
      this.layers.push({ in: inp, out, w, b });
    }
    this.actionLen = this.layers[this.layers.length - 1].out;
    const maxHidden = Math.max(...this.layers.slice(0, -1).map((l) => l.out));
    this.buf0 = new Float32Array(Math.max(maxHidden, 16));
    this.buf1 = new Float32Array(Math.max(maxHidden, 16));
    this.out = new Float32Array(this.actionLen);
  }

  /** obs must have length obsLen; returns the internal 14-dim action buffer (do not mutate / keep references). */
  forward(obs: Float32Array): Float32Array {
    const n0 = this.obsLen;
    let cur = this.buf0;
    for (let i = 0; i < n0; i++) cur[i] = (obs[i] - this.mean[i]) / this.std[i];

    const a = this.eluAlpha;
    for (let l = 0; l < this.layers.length; l++) {
      const layer = this.layers[l];
      const { w, b, in: nin, out: nout } = layer;
      const isLast = l === this.layers.length - 1;
      const dst: Float32Array = isLast ? this.out : cur === this.buf0 ? this.buf1 : this.buf0;
      for (let o = 0; o < nout; o++) {
        let s = b[o];
        const row = o * nin;
        for (let i = 0; i < nin; i++) s += w[row + i] * cur[i];
        dst[o] = isLast ? s : s > 0 ? s : a * (Math.exp(s) - 1);
      }
      if (!isLast) cur = dst;
    }
    return this.out;
  }
}