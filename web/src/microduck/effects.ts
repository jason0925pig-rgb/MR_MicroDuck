import * as THREE from "three";
import type { Microduck } from "./duck";

function roundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
): void {
  const rr = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

export interface LabelOptions {
  /** world height of the sprite in metres */
  worldHeight?: number;
  bg?: string;
  border?: string;
  fg?: string;
  subFg?: string;
}

/** Canvas-backed billboard sprite with an optional second (smaller) line. */
export function makeTextSprite(
  main: string,
  sub: string | null,
  opts: LabelOptions = {}
): { sprite: THREE.Sprite; setOpacity: (o: number) => void } {
  const mainPx = 46;
  const subPx = 26;
  const padX = 26;
  const padY = 14;
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d")!;

  ctx.font = `700 ${mainPx}px "PingFang SC", "Microsoft YaHei", "Noto Sans SC", sans-serif`;
  const wMain = ctx.measureText(main).width;
  ctx.font = `500 ${subPx}px ui-monospace, "SF Mono", Menlo, Consolas, monospace`;
  const wSub = sub ? ctx.measureText(sub).width : 0;
  const textW = Math.ceil(Math.max(wMain, wSub));
  const lineGap = sub ? 8 : 0;
  const contentH = mainPx + (sub ? subPx + lineGap : 0);
  const W = Math.ceil(textW + padX * 2);
  const H = Math.ceil(contentH + padY * 2);
  canvas.width = W;
  canvas.height = H;

  ctx.clearRect(0, 0, W, H);
  const radius = 22;
  roundedRect(ctx, 2, 2, W - 4, H - 4, radius);
  ctx.fillStyle = opts.bg ?? "rgba(10, 16, 30, 0.88)";
  ctx.fill();
  ctx.lineWidth = 3;
  ctx.strokeStyle = opts.border ?? "rgba(125, 211, 252, 0.75)";
  ctx.stroke();

  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = `700 ${mainPx}px "PingFang SC", "Microsoft YaHei", "Noto Sans SC", sans-serif`;
  ctx.fillStyle = opts.fg ?? "#f8fafc";
  const mainY = padY + mainPx / 2 + 2;
  ctx.fillText(main, W / 2, mainY);
  if (sub) {
    ctx.font = `500 ${subPx}px ui-monospace, "SF Mono", Menlo, Consolas, monospace`;
    ctx.fillStyle = opts.subFg ?? "#7dd3fc";
    ctx.fillText(sub, W / 2, padY + mainPx + lineGap + subPx / 2 + 2);
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.generateMipmaps = false;

  const material = new THREE.SpriteMaterial({
    map: texture,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    sizeAttenuation: true,
    toneMapped: false
  });
  const sprite = new THREE.Sprite(material);
  const worldH = opts.worldHeight ?? 0.04;
  sprite.scale.set((worldH * W) / H, worldH, 1);
  sprite.renderOrder = 900;
  return { sprite, setOpacity: (o: number) => (material.opacity = o) };
}

const _worldPos = new THREE.Vector3();

/** label anchor nudges so the 15 call-outs fan out instead of stacking on one line */
const LABEL_NUDGE: Record<string, [number, number]> = {
  left_hip_yaw: [0.01, 0.012],
  left_hip_roll: [0.075, 0.076],
  left_hip_pitch: [0.01, 0.012],
  left_knee: [0.03, 0.076],
  left_ankle: [0.0, 0.012],
  right_hip_yaw: [-0.01, 0.012],
  right_hip_roll: [-0.075, 0.076],
  right_hip_pitch: [-0.01, 0.012],
  right_knee: [-0.03, 0.076],
  right_ankle: [0.0, 0.012],
  neck_pitch: [0.06, 0.01],
  head_pitch: [-0.06, 0.01],
  head_yaw: [0.06, 0.01],
  head_roll: [-0.06, 0.01],
  mouth: [0.05, 0.012]
};

/** The 15 servo call-outs shown in the exploded view. */
export class ServoLabels {
  readonly group = new THREE.Group();
  private items: { anchor: THREE.Object3D; sprite: THREE.Sprite; setOpacity: (o: number) => void; nudge: [number, number] }[] = [];

  constructor(duck: Microduck) {
    this.group.name = "servo-labels";
    this.group.visible = false;
    for (const joint of duck.meta.joints) {
      const state = duck.joints.get(joint.name);
      if (!state) continue;
      const anchor = new THREE.Object3D();
      anchor.name = `anchor_${joint.name}`;
      state.body.node.add(anchor);
      const { sprite, setOpacity } = makeTextSprite(joint.label, joint.name, {
        worldHeight: 0.055
      });
      this.group.add(sprite);
      this.items.push({
        anchor,
        sprite,
        setOpacity,
        nudge: LABEL_NUDGE[joint.name] ?? [0, 0.014]
      });
    }
  }

  update(explodeFactor: number, yaw = 0): void {
    const vis = explodeFactor > 0.25;
    this.group.visible = vis;
    if (!vis) return;
    const k = THREE.MathUtils.smoothstep(explodeFactor, 0.25, 0.7);
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    for (const it of this.items) {
      it.anchor.getWorldPosition(_worldPos);
      // nudge is expressed along the duck's own left/right axis so the fan-out stays tidy at any yaw
      const nx = it.nudge[0];
      it.sprite.position.set(
        _worldPos.x + nx * cy,
        _worldPos.y + it.nudge[1],
        _worldPos.z - nx * sy
      );
      it.setOpacity(k);
    }
  }
}

/** A pulsing flat ring on the floor (reticle / walk target). */
export class FloorRing {
  readonly mesh: THREE.Mesh;
  readonly material: THREE.MeshBasicMaterial;
  private baseScale = 1;

  constructor(scene: THREE.Scene, color: number, inner = 0.062, outer = 0.08) {
    const geo = new THREE.RingGeometry(inner, outer, 56);
    this.material = new THREE.MeshBasicMaterial({
      color,
      transparent: true,
      opacity: 0.92,
      side: THREE.DoubleSide,
      depthWrite: false,
      toneMapped: false
    });
    this.mesh = new THREE.Mesh(geo, this.material);
    this.mesh.rotation.x = -Math.PI / 2;
    this.mesh.renderOrder = 8;
    this.mesh.visible = false;
    scene.add(this.mesh);
  }

  setColor(hex: number): void {
    this.material.color.setHex(hex);
  }
  setPosition(p: THREE.Vector3 | null, surfaceY = 0): void {
    if (!p) {
      this.mesh.visible = false;
      return;
    }
    this.mesh.visible = true;
    this.mesh.position.set(p.x, surfaceY + 0.004, p.z);
  }
  setScale(s: number): void {
    this.baseScale = s;
  }
  setOpacity(o: number): void {
    this.material.opacity = o;
  }
  pulse(t: number): void {
    const s = this.baseScale * (1 + 0.07 * Math.sin(t * 5.2));
    this.mesh.scale.setScalar(s);
  }
}

function makeRadialAlphaTexture(size = 256): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const ctx = c.getContext("2d")!;
  const g = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  g.addColorStop(0, "rgba(0,0,0,0.95)");
  g.addColorStop(0.45, "rgba(0,0,0,0.55)");
  g.addColorStop(0.78, "rgba(0,0,0,0.16)");
  g.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** Cheap ground contact shadow (blob) so the duck feels anchored in passthrough. */
export class ContactShadow {
  readonly mesh: THREE.Mesh;
  readonly material: THREE.MeshBasicMaterial;

  constructor(scene: THREE.Scene) {
    const tex = makeRadialAlphaTexture();
    this.material = new THREE.MeshBasicMaterial({
      map: tex,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
      toneMapped: false,
      color: 0x000000
    });
    this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), this.material);
    this.mesh.rotation.x = -Math.PI / 2;
    this.mesh.renderOrder = 4;
    this.mesh.visible = false;
    scene.add(this.mesh);
  }

  set(x: number, z: number, heightAboveFloor: number, baseRadius = 0.36, baseY = 0): void {
    this.mesh.visible = true;
    this.mesh.position.set(x, baseY + 0.002, z);
    const h = Math.max(0, heightAboveFloor);
    const s = baseRadius * (1 + h * 1.6);
    this.mesh.scale.set(s, s, 1);
    this.material.opacity = THREE.MathUtils.clamp(0.42 - h * 0.9, 0.1, 0.42);
  }

  hide(): void {
    this.mesh.visible = false;
  }
}

/** Thin pointing beam from hand / controller to its hit point. */
export class Beam {
  readonly line: THREE.Line;
  readonly dot: THREE.Mesh;
  private positions = new Float32Array(6);

  constructor(scene: THREE.Scene, color = 0x93c5fd) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(this.positions, 3));
    const mat = new THREE.LineBasicMaterial({
      color,
      transparent: true,
      opacity: 0.5,
      depthWrite: false,
      toneMapped: false
    });
    this.line = new THREE.Line(geo, mat);
    this.line.frustumCulled = false;
    this.line.visible = false;
    this.line.renderOrder = 7;
    scene.add(this.line);

    this.dot = new THREE.Mesh(
      new THREE.CircleGeometry(0.011, 20),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.85, depthWrite: false, toneMapped: false })
    );
    this.dot.visible = false;
    this.dot.renderOrder = 9;
    scene.add(this.dot);
  }

  update(origin: THREE.Vector3, end: THREE.Vector3, visible: boolean): void {
    this.line.visible = visible;
    this.dot.visible = visible;
    if (!visible) return;
    this.positions[0] = origin.x;
    this.positions[1] = origin.y;
    this.positions[2] = origin.z;
    this.positions[3] = end.x;
    this.positions[4] = end.y;
    this.positions[5] = end.z;
    (this.line.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    this.dot.position.copy(end);
    this.dot.lookAt(origin.x, origin.y + 0.5, origin.z);
  }
}

/** Short-lived status bubble above the duck (visible in MR where the DOM HUD is hidden). */
export class Toast {
  readonly sprite: THREE.Sprite;
  readonly material: THREE.SpriteMaterial;
  // Fixed-size canvas on purpose: resizing a canvas after its texture has been uploaded to
  // WebGL2 immutable storage (texStorage2D) silently fails to refresh on some GPUs/browsers.
  private readonly W = 768;
  private readonly H = 128;
  private canvas = document.createElement("canvas");
  private texture: THREE.CanvasTexture;
  private timer = 0;
  private total = 1.9;
  private text = "";

  get activeText(): string {
    return this.sprite.visible && this.timer > 0 ? this.text : "";
  }

  get visible(): boolean {
    return this.sprite.visible && this.timer > 0;
  }

  constructor(scene: THREE.Scene) {
    this.canvas.width = this.W;
    this.canvas.height = this.H;
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.minFilter = THREE.LinearFilter;
    this.texture.magFilter = THREE.LinearFilter;
    this.texture.generateMipmaps = false;
    this.material = new THREE.SpriteMaterial({
      map: this.texture,
      transparent: true,
      depthTest: false,
      depthWrite: false,
      toneMapped: false
    });
    this.sprite = new THREE.Sprite(this.material);
    this.sprite.visible = false;
    this.sprite.renderOrder = 950;
    const h = 0.066;
    this.sprite.scale.set((h * this.W) / this.H, h, 1);
    scene.add(this.sprite);
  }

  show(text: string, seconds = 1.9): void {
    const W = this.W;
    const H = this.H;
    const ctx = this.canvas.getContext("2d")!;
    ctx.clearRect(0, 0, W, H);

    let px = 54;
    let font = `700 ${px}px "PingFang SC", "Microsoft YaHei", "Noto Sans SC", sans-serif`;
    ctx.font = font;
    let tw = ctx.measureText(text).width;
    const maxBubble = W - 14;
    if (tw + 80 > maxBubble) {
      px = Math.floor((px * maxBubble) / (tw + 80));
      font = `700 ${px}px "PingFang SC", "Microsoft YaHei", "Noto Sans SC", sans-serif`;
      ctx.font = font;
      tw = ctx.measureText(text).width;
    }
    const bw = Math.min(maxBubble, Math.max(250, tw + 76));
    const bh = H - 6;
    const x0 = (W - bw) / 2;

    roundedRect(ctx, x0, 3, bw, bh, 34);
    ctx.fillStyle = "rgba(8, 13, 26, 0.9)";
    ctx.fill();
    ctx.lineWidth = 4;
    ctx.strokeStyle = "rgba(253, 186, 116, 0.9)";
    ctx.stroke();
    ctx.font = font;
    ctx.fillStyle = "#fff7ed";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, W / 2, H / 2 + 3);
    this.texture.needsUpdate = true;

    this.sprite.visible = true;
    this.timer = seconds;
    this.total = Math.max(0.05, seconds);
    this.text = text;
  }

  update(dt: number, anchor: THREE.Vector3): void {
    if (!this.sprite.visible) return;
    this.timer -= dt;
    const appear = THREE.MathUtils.clamp((this.total - this.timer) * 6 + 0.2, 0, 1);
    this.material.opacity = Math.min(appear, THREE.MathUtils.clamp(this.timer * 3, 0, 1));
    this.sprite.position.set(anchor.x, anchor.y + 0.36, anchor.z);
    if (this.timer <= 0) this.sprite.visible = false;
  }
}