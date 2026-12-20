import * as THREE from "three";
import type { MicroduckJoint, MicroduckMeta } from "./types";

/**
 * Microduck rig + behavioural state machine for the WebXR demo.
 *
 * The GLB keeps the MJCF link hierarchy (16 links, 15 hinge joints all with axis [0,0,1]
 * in their link frame). Every frame we write joint angles as restQuat * R(axis, angle).
 *
 * World convention: duckGroup faces +Z at yaw = 0, floor is y = 0.
 */
export type DuckMode = "idle" | "walk" | "held" | "falling" | "fallen" | "getup";

const WALK_SPEED = 0.26; // m/s (Microduck is ~26 cm tall)
const TURN_SPEED = 3.4; // rad/s
const WALK_FREQ = 15.5; // gait angular frequency (rad/s) -> ~2.5 steps/s
const EXPLODE_BASE = 0.06;
const EXPLODE_PER_DEPTH = 0.03;
/** leg links explode a bit further than the neck/head chain so the 5+5 servo labels stay apart */
const LEG_BODIES = new Set([
  "yaw2roll",
  "hip_l",
  "upper_leg_left",
  "leg_left",
  "ankle_left",
  "yaw2roll_2",
  "hip_l_2",
  "upper_leg_right",
  "leg_right",
  "ankle_right"
]);
const LEG_EXPLODE_SCALE = 1.45;

interface JointState {
  meta: MicroduckJoint;
  body: BodyState;
  axis: THREE.Vector3;
  lo: number;
  hi: number;
  angle: number;
}

interface BodyState {
  name: string;
  node: THREE.Object3D;
  restPos: THREE.Vector3;
  restQuat: THREE.Quaternion;
  depth: number;
  explodeDirLocal: THREE.Vector3;
  explodeAmount: number;
  joint?: JointState;
}

const _q = new THREE.Quaternion();
const _v1 = new THREE.Vector3();
const _v2 = new THREE.Vector3();
const _v3 = new THREE.Vector3();

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}
function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}
function smooth(t: number): number {
  const x = clamp(t, 0, 1);
  return x * x * (3 - 2 * x);
}
function wrapAngle(a: number): number {
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

export class Microduck {
  readonly group = new THREE.Group();
  readonly tilt = new THREE.Group();
  readonly model: THREE.Object3D;
  readonly meta: MicroduckMeta;
  readonly joints = new Map<string, JointState>();
  readonly servoMaterial: THREE.MeshStandardMaterial | null = null;
  readonly groundY: number;

  mode: DuckMode = "idle";
  modeTime = 0;
  yaw = 0;
  walkPhase = 0;
  target: THREE.Vector3 | null = null;
  explodeTarget = 0;
  explodeFactor = 0;
  /** optional toast callback wired by main.ts */
  onModeChange: ((mode: DuckMode, prev: DuckMode) => void) | null = null;

  private bodies: BodyState[] = [];
  private curPose: Record<string, number> = {};
  private prevPose: Record<string, number> = {};
  private poseBlend = 1;
  private heldVel = new THREE.Vector3();
  private lastHeldPos = new THREE.Vector3();
  private hasLastHeld = false;
  private heldSwing = new THREE.Vector2();
  private fallDir = new THREE.Vector3(0, 0, 1);
  private fallTilt = 0; // 0..1
  private fallBounceT = -1;
  private getupLift = 0;
  private vy = 0;
  private squash = 0;
  private time = 0;
  private debugFreezePhase: number | null = null;
  private debugFrozen = false;

  constructor(model: THREE.Object3D, meta: MicroduckMeta) {
    this.model = model;
    this.meta = meta;
    this.groundY = -meta.bboxMin[1]; // lift so the soles rest exactly on y = 0

    this.group.add(this.tilt);
    this.tilt.add(model);
    model.updateMatrixWorld(true);

    const trunk = model.getObjectByName("trunk_base");
    if (!trunk) throw new Error("Microduck model is missing trunk_base");
    const trunkWorld = new THREE.Vector3();
    trunk.getWorldPosition(trunkWorld);

    // ---- collect links & joints
    let servoMat: THREE.MeshStandardMaterial | null = null;
    model.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (mesh.isMesh) {
        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const m of mats) {
          if (m && (m as THREE.MeshStandardMaterial).name === "microduck_servo") {
            servoMat = m as THREE.MeshStandardMaterial;
          }
        }
      }
    });
    this.servoMaterial = servoMat;

    const jointByBody = new Map<string, MicroduckJoint>();
    for (const j of meta.joints) jointByBody.set(j.body, j);

    const depthCache = new Map<string, number>();
    const depthOf = (o: THREE.Object3D): number => {
      if (depthCache.has(o.name)) return depthCache.get(o.name)!;
      let d = 0;
      let p: THREE.Object3D | null = o;
      while (p && p.name !== "trunk_base" && p !== model) {
        if (p.children.length >= 0 && jointByBody.has(p.name)) d++;
        p = p.parent;
      }
      depthCache.set(o.name, d);
      return d;
    };

    // world (model-local) rest info captured before any transform is touched
    const worldPos = new Map<string, THREE.Vector3>();
    const worldQuat = new Map<string, THREE.Quaternion>();
    for (const j of meta.joints) {
      const node = model.getObjectByName(j.body);
      if (!node) {
        console.warn(`Microduck: link ${j.body} not found in GLB`);
        continue;
      }
      const wp = new THREE.Vector3();
      node.getWorldPosition(wp);
      worldPos.set(j.body, wp);
      const wq = new THREE.Quaternion();
      node.getWorldQuaternion(wq);
      worldQuat.set(j.body, wq);
    }

    for (const j of meta.joints) {
      const node = model.getObjectByName(j.body);
      if (!node) continue;
      const range = j.range ?? [-Math.PI, Math.PI];
      const bs: BodyState = {
        name: j.body,
        node,
        restPos: node.position.clone(),
        restQuat: node.quaternion.clone(),
        depth: depthOf(node),
        explodeDirLocal: new THREE.Vector3(),
        explodeAmount: 0
      };
      const js: JointState = {
        meta: j,
        body: bs,
        axis: new THREE.Vector3(...j.axis).normalize(),
        lo: range[0],
        hi: range[1],
        angle: 0
      };
      bs.joint = js;
      // explode direction: away from the trunk centre, expressed in the parent's local frame
      const wp = worldPos.get(j.body)!;
      const dirWorld = wp.clone().sub(trunkWorld);
      dirWorld.y = Math.max(dirWorld.y, 0); // never explode into the floor
      if (dirWorld.lengthSq() < 1e-8) dirWorld.set(0, 1, 0);
      dirWorld.normalize();
      const parentQuat = node.parent ? worldQuat.get(node.parent.name) ?? new THREE.Quaternion() : new THREE.Quaternion();
      bs.explodeDirLocal.copy(dirWorld).applyQuaternion(parentQuat.clone().invert()).normalize();
      bs.explodeAmount =
        (EXPLODE_BASE + EXPLODE_PER_DEPTH * bs.depth) * (LEG_BODIES.has(j.body) ? LEG_EXPLODE_SCALE : 1);
      this.bodies.push(bs);
      this.joints.set(j.name, js);
    }

    // rest pose: all joint angles zero
    for (const js of this.joints.values()) this.writeJoint(js, 0);

    this.group.position.set(0, this.groundY, 0);
  }

  // ------------------------------------------------------------------ pose
  private writeJoint(js: JointState, angle: number): void {
    const a = clamp(angle, js.lo, js.hi);
    js.angle = a;
    js.body.node.quaternion.copy(js.body.restQuat).multiply(_q.setFromAxisAngle(js.axis, a));
  }

  private idlePose(t: number): Record<string, number> {
    const look = Math.sin(t * 0.55) * 0.5 + Math.sin(t * 0.23 + 1.3) * 0.28;
    const chirp = Math.max(0, Math.sin(t * 0.37 + 0.4)) ** 3;
    return {
      head_yaw: look,
      head_pitch: 0.06 + Math.sin(t * 0.9) * 0.05 - chirp * 0.1,
      neck_pitch: Math.sin(t * 0.7 + 0.5) * 0.04,
      head_roll: Math.sin(t * 0.45) * 0.08,
      mouth: 0.04 + chirp * 0.16
    };
  }

  private walkPose(phase: number): Record<string, number> {
    const s = Math.sin(phase);
    const c = Math.cos(phase);
    const liftL = Math.max(0, c);
    const liftR = Math.max(0, -c);
    return {
      left_hip_pitch: -0.4 * s,
      right_hip_pitch: -0.4 * s,
      left_knee: -0.62 * liftL,
      right_knee: 0.62 * liftR,
      left_ankle: 0.38 * liftL + 0.14 * s,
      right_ankle: -0.38 * liftR - 0.14 * s,
      left_hip_roll: 0.03,
      right_hip_roll: -0.03,
      left_hip_yaw: 0.07 * s,
      right_hip_yaw: 0.07 * s,
      neck_pitch: -0.045 * s,
      head_pitch: 0.04 + 0.055 * Math.sin(phase * 2),
      head_yaw: -0.12 * s,
      head_roll: 0.07 * s,
      mouth: 0.05
    };
  }

  private heldPose(t: number): Record<string, number> {
    const sway = Math.sin(t * 5.5);
    return {
      left_hip_pitch: -0.28 + 0.1 * sway,
      right_hip_pitch: 0.2 - 0.1 * sway,
      left_knee: -0.35,
      right_knee: 0.3,
      left_ankle: 0.2,
      right_ankle: -0.15,
      left_hip_roll: 0.08,
      right_hip_roll: -0.08,
      neck_pitch: 0.1,
      head_pitch: -0.15 + 0.05 * sway,
      head_roll: 0.06 * sway,
      mouth: 0.3
    };
  }

  private fallenPose(t: number): Record<string, number> {
    const twitch = Math.max(0, 1 - t / 0.9) * Math.sin(t * 26) * 0.12;
    return {
      left_hip_pitch: -0.2 + twitch,
      right_hip_pitch: 0.22 - twitch,
      left_hip_roll: 0.36,
      right_hip_roll: -0.3,
      left_knee: -0.5,
      right_knee: 0.46,
      left_ankle: 0.28,
      right_ankle: -0.22,
      neck_pitch: 0.25,
      head_pitch: 0.32,
      head_yaw: 0.35,
      head_roll: 0.15,
      mouth: 0.42
    };
  }

  private blendPose(a: Record<string, number>, b: Record<string, number>, k: number): Record<string, number> {
    const out: Record<string, number> = { ...b };
    for (const key of Object.keys(a)) out[key] = lerp(a[key], b[key] ?? 0, k);
    return out;
  }

  private desiredPose(): Record<string, number> {
    switch (this.mode) {
      case "walk":
        return this.walkPose(this.walkPhase);
      case "held":
        return this.heldPose(this.time);
      case "falling":
        return { ...this.heldPose(this.time), left_hip_pitch: -0.5, right_hip_pitch: 0.4, left_knee: -0.5, right_knee: 0.5, mouth: 0.45 };
      case "fallen":
        return this.fallenPose(this.modeTime);
      case "getup": {
        const k = smooth(this.modeTime / 0.85);
        return this.blendPose(this.fallenPose(0.9), this.idlePose(this.time), k);
      }
      case "idle":
      default:
        return this.idlePose(this.time);
    }
  }

  private setMode(mode: DuckMode): void {
    if (this.mode === mode) return;
    const prev = this.mode;
    this.prevPose = { ...this.curPose };
    this.poseBlend = 0;
    this.mode = mode;
    this.modeTime = 0;
    if (mode !== "walk") this.target = null;
    if (mode !== "held") this.hasLastHeld = false;
    this.onModeChange?.(mode, prev);
  }

  // ------------------------------------------------------------------ commands
  walkTo(x: number, z: number): void {
    if (this.mode === "held" || this.mode === "falling" || this.mode === "getup") return;
    if (this.mode === "fallen") return;
    this.target = new THREE.Vector3(x, 0, z);
    this.setMode("walk");
  }

  pickUp(): void {
    if (this.mode === "fallen" || this.mode === "falling" || this.mode === "getup") return;
    this.setMode("held");
    this.hasLastHeld = false;
    this.heldSwing.set(0, 0);
    this.tilt.rotation.set(0, 0, 0);
    this.tilt.position.y = 0;
  }

  setHeldPosition(pos: THREE.Vector3): void {
    if (this.mode !== "held") return;
    if (this.hasLastHeld) {
      _v1.copy(pos).sub(this.lastHeldPos);
    } else {
      _v1.set(0, 0, 0);
    }
    this.lastHeldPos.copy(pos);
    this.hasLastHeld = true;
    this.group.position.copy(pos);
    this.heldVel.lerp(_v1, 0.35);
  }

  drop(): void {
    if (this.mode !== "held") return;
    this.vy = 0;
    this.setMode("falling");
  }

  push(dirX: number, dirZ: number): void {
    if (this.mode !== "idle" && this.mode !== "walk") return;
    const len = Math.hypot(dirX, dirZ) || 1;
    this.fallDir.set(dirX / len, 0, dirZ / len);
    this.fallTilt = 0;
    this.fallBounceT = -1;
    this.setMode("fallen");
  }

  standUp(): void {
    if (this.mode !== "fallen") return;
    this.setMode("getup");
  }

  setExplode(on: boolean): void {
    this.explodeTarget = on ? 1 : 0;
  }
  get exploding(): boolean {
    return this.explodeTarget > 0.5;
  }

  /** stop walking and return to standing */
  stop(): void {
    if (this.mode === "walk") {
      this.target = null;
      this.setMode("idle");
    }
  }

  /** hard reset to a standing idle pose on the floor (used by R / reset) */
  forceIdle(): void {
    this.target = null;
    this.mode = "idle";
    this.modeTime = 0;
    this.group.position.y = this.groundY;
    this.tilt.quaternion.identity();
    this.tilt.scale.set(1, 1, 1);
    this.tilt.position.y = 0;
    this.squash = 0;
    this.vy = 0;
    this.fallTilt = 0;
    this.fallBounceT = -1;
    this.walkPhase = 0;
    this.poseBlend = 0;
    this.prevPose = { ...this.curPose };
  }

  /** leave the frozen debug pose (screenshot hooks) and return to live simulation */
  unfreeze(): void {
    this.debugFrozen = false;
  }

  /** debug hook for screenshots: force a pose with no blending */
  debugSetMode(mode: DuckMode, phase?: number): void {
    this.debugFrozen = true;
    this.mode = mode;
    this.modeTime = mode === "getup" ? 0.4 : 0.02;
    if (phase !== undefined) {
      this.walkPhase = phase;
      this.debugFreezePhase = phase;
    } else {
      this.debugFreezePhase = null;
    }
    if (mode === "fallen") {
      this.fallTilt = 1;
      this.fallBounceT = 1;
      this.fallDir.set(0, 0, 1);
      _v2.set(this.fallDir.z, 0, -this.fallDir.x).normalize();
      this.tilt.quaternion.setFromAxisAngle(_v2, 1.46);
      this.group.position.y = this.groundY + 0.052;
    } else if (mode === "getup") {
      this.fallDir.set(0, 0, 1);
      this.tilt.quaternion.identity();
      this.group.position.y = this.groundY;
    } else {
      this.tilt.quaternion.identity();
      this.tilt.position.y = 0;
      this.group.position.y = this.groundY;
    }
    this.poseBlend = 1;
    const pose = this.desiredPose();
    for (const [name, js] of this.joints) this.writeJoint(js, pose[name] ?? 0);
    this.curPose = pose;
  }

  debugSetExplode(f: number): void {
    this.explodeFactor = f;
    this.explodeTarget = f > 0.5 ? 1 : 0;
    this.applyExplode();
  }

  private applyExplode(): void {
    const f = this.explodeFactor;
    for (const b of this.bodies) {
      if (f <= 0.0001) {
        b.node.position.copy(b.restPos);
      } else {
        b.node.position.copy(b.restPos).addScaledVector(b.explodeDirLocal, b.explodeAmount * f);
      }
    }
    if (this.servoMaterial) {
      const glow = f;
      this.servoMaterial.emissive.setRGB(0.95 * glow, 0.45 * glow, 0.05 * glow);
      this.servoMaterial.emissiveIntensity = 0.9 * glow;
    }
  }

  // ------------------------------------------------------------------ frame update
  update(dt: number, cameraPos?: THREE.Vector3): void {
    dt = Math.min(dt, 0.05);
    this.time += dt;
    if (this.debugFrozen) return;
    this.modeTime += dt;

    // ---- explode transition
    if (Math.abs(this.explodeFactor - this.explodeTarget) > 0.0005) {
      this.explodeFactor = lerp(this.explodeFactor, this.explodeTarget, 1 - Math.exp(-8 * dt));
      this.applyExplode();
    } else if (this.explodeFactor !== this.explodeTarget) {
      this.explodeFactor = this.explodeTarget;
      this.applyExplode();
    }

    // ---- per-mode kinematics
    let tiltX = 0;
    let tiltZ = 0;
    let bobY = 0;

    switch (this.mode) {
      case "walk": {
        if (this.target) {
          const dx = this.target.x - this.group.position.x;
          const dz = this.target.z - this.group.position.z;
          const dist = Math.hypot(dx, dz);
          if (dist < 0.022) {
            this.setMode("idle");
          } else {
            const desired = Math.atan2(dx, dz);
            const delta = wrapAngle(desired - this.yaw);
            const maxTurn = TURN_SPEED * dt;
            this.yaw += clamp(delta, -maxTurn, maxTurn);
            const facing = Math.cos(delta);
            const moveScale = facing > 0.15 ? 0.25 + 0.75 * facing : 0;
            const speed = WALK_SPEED * moveScale;
            this.group.position.x += Math.sin(this.yaw) * speed * dt;
            this.group.position.z += Math.cos(this.yaw) * speed * dt;
            this.walkPhase += dt * WALK_FREQ * (0.35 + 0.65 * moveScale);
            const s = Math.sin(this.walkPhase);
            tiltZ = 0.1 * s;
            tiltX = 0.035 * Math.sin(this.walkPhase * 2);
            bobY = 0.005 * Math.abs(s);
          }
        } else {
          this.setMode("idle");
        }
        break;
      }
      case "held": {
        // pendulum swing driven by hand motion
        const targetRoll = clamp(-this.heldVel.x * 26, -0.55, 0.55);
        const targetPitch = clamp(this.heldVel.z * 26, -0.45, 0.45);
        this.heldSwing.x += (targetRoll - this.heldSwing.x) * Math.min(1, dt * 9);
        this.heldSwing.y += (targetPitch - this.heldSwing.y) * Math.min(1, dt * 9);
        tiltZ = this.heldSwing.x;
        tiltX = this.heldSwing.y;
        bobY = 0;
        break;
      }
      case "falling": {
        this.vy -= 9.8 * dt;
        this.group.position.y += this.vy * dt;
        if (this.group.position.y <= this.groundY) {
          this.group.position.y = this.groundY;
          this.vy = 0;
          this.squash = 1;
          this.setMode("idle");
        }
        tiltZ = clamp(-this.heldVel.x * 10, -0.25, 0.25);
        break;
      }
      case "fallen": {
        const p = clamp(this.modeTime / 0.42, 0, 1);
        this.fallTilt = 1 - Math.pow(1 - p, 3); // easeOutCubic
        if (p >= 1) {
          if (this.fallBounceT < 0) this.fallBounceT = 0;
          this.fallBounceT += dt;
        }
        const baseAngle = 1.46 * this.fallTilt;
        const bounce = this.fallBounceT >= 0 ? 0.07 * Math.exp(-this.fallBounceT * 7) * Math.sin(this.fallBounceT * 26) : 0;
        const angle = baseAngle + bounce;
        // tilt around the horizontal axis perpendicular to the fall direction
        _v1.copy(this.fallDir); // world xz dir
        _v2.set(_v1.z, 0, -_v1.x).normalize(); // tilt axis = cross(up, dir) ... sign chosen to fall along dir
        // we want top of duck moving toward dir: rotate around axis = dir × up? check: axis a = dir × up -> (dz,0,-dx)
        this.tilt.quaternion.setFromAxisAngle(_v2, angle);
        // keep the lying body above the floor
        const lift = 0.052 * smooth(p);
        this.group.position.y = this.groundY + lift;
        break;
      }
      case "getup": {
        const p = clamp(this.modeTime / 0.85, 0, 1);
        const e = smooth(p);
        const wobble = Math.sin(p * Math.PI * 3) * 0.08 * (1 - p);
        const angle = 1.46 * (1 - e) + wobble;
        _v1.copy(this.fallDir);
        _v2.set(_v1.z, 0, -_v1.x).normalize();
        this.tilt.quaternion.setFromAxisAngle(_v2, angle);
        this.group.position.y = this.groundY + 0.052 * (1 - e);
        if (p >= 1) {
          this.tilt.quaternion.identity();
          this.group.position.y = this.groundY;
          this.setMode("idle");
        }
        break;
      }
      case "idle":
      default:
        break;
    }

    if (this.mode === "idle" || this.mode === "walk") {
      this.tilt.quaternion.setFromEuler(new THREE.Euler(tiltX, 0, tiltZ, "YXZ"));
      this.tilt.position.y = bobY;
      if (this.mode === "idle" || !this.target) this.group.position.y = this.groundY;
    } else if (this.mode === "held") {
      this.tilt.quaternion.setFromEuler(new THREE.Euler(tiltX, 0, tiltZ, "YXZ"));
    }

    // landing squash & stretch
    if (this.squash > 0.001) {
      this.squash = Math.max(0, this.squash - dt * 4.5);
      const s = Math.sin(this.squash * Math.PI) * 0.14;
      this.tilt.scale.set(1 + s * 0.6, 1 - s, 1 + s * 0.6);
    } else if (this.tilt.scale.y !== 1) {
      this.tilt.scale.set(1, 1, 1);
    }

    this.group.rotation.y = this.yaw;

    // ---- debug frozen walk phase (screenshots) keeps pose static
    if (this.debugFreezePhase !== null && this.mode === "walk") this.walkPhase = this.debugFreezePhase;

    // ---- pose blending
    const desired = this.desiredPose();
    if (this.poseBlend < 1) {
      this.poseBlend = Math.min(1, this.poseBlend + dt / 0.2);
      const k = smooth(this.poseBlend);
      for (const [name, js] of this.joints) {
        const a = lerp(this.prevPose[name] ?? 0, desired[name] ?? 0, k);
        this.writeJoint(js, a);
        this.curPose[name] = a;
      }
    } else {
      for (const [name, js] of this.joints) {
        const a = desired[name] ?? 0;
        this.writeJoint(js, a);
        this.curPose[name] = a;
      }
      // joints that exist in curPose but not in desired default to 0
      for (const name of Object.keys(this.curPose)) {
        if (!(name in desired)) {
          const js = this.joints.get(name);
          if (js) {
            this.writeJoint(js, 0);
            this.curPose[name] = 0;
          }
        }
      }
    }
  }

  /** approximate centre of the trunk in world space (for hit tests / shadows / push) */
  getCenter(target = new THREE.Vector3()): THREE.Vector3 {
    target.set(this.group.position.x, this.group.position.y + 0.11, this.group.position.z);
    return target;
  }

  /** horizontal distance from a world point to the duck's trunk axis */
  distanceXZ(p: THREE.Vector3): number {
    return Math.hypot(p.x - this.group.position.x, p.z - this.group.position.z);
  }

  get isPresentable(): boolean {
    return this.mode !== "falling";
  }
}

export { WALK_SPEED };