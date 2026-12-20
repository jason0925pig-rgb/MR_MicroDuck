/**
 * MuJoCo-WASM incarnation of the official Microduck model + controller.
 *
 * Model: pollen-robotics/microduck_rl `scene.xml` (robot_groundcontact.xml variant, 39 STL meshes)
 *        + pollen-robotics/microduck-policies (velstand / alpha_sitstand / alpha_ground_pick / roulade)
 * Physics runs in the official @mujoco/mujoco WASM build (MuJoCo 4.2.0): dt 5 ms substeps,
 * 4 substeps per 50 Hz policy tick — identical to the daemon's loop.
 */
import type { DuckController, DuckNets } from "./controller";
import { CTRL_DT, MOUTH_CLOSED } from "./controller";
import type { PolicyManifest } from "./policyNet";
import { PolicyNet as PolicyNetClass } from "./policyNet";

/** MuJoCo 4.2 mjtObj constants (verified against the npm WASM build) */
const OBJ_BODY = 1;
const OBJ_GEOM = 5;
const OBJ_SENSOR = 20;
const OBJ_KEY = 24;

const SIM_DT = 0.005;
const DECIM = 4;

export interface SimAssetSource {
  /** returns file bytes for a path relative to the mjcf dir, e.g. "scene.xml", "assets/trunk_base.stl" */
  fetchFile(path: string): Promise<Uint8Array>;
  /** list of all files relative to the mjcf dir */
  listFiles(): Promise<string[]>;
}

/** Local (jaw body frame) coordinate of the beak's lowest mesh vertex — measured from the ground_pick rollout. */
export const BEAK_TIP_LOCAL: [number, number, number] = [-0.0597, -0.0115, -0.0833];

export interface DuckSimState {
  time: number;
  label: string;
  actionScale: number;
  /** trunk_base position in sim world (x forward-ish, y left, z up) */
  trunkPos: [number, number, number];
  /** trunk_base orientation quaternion [w, x, y, z] in sim world */
  trunkQuat: [number, number, number, number];
  /** yaw (rad) of the trunk's +X axis in the sim XY plane */
  yaw: number;
  /** world -Z expressed in trunk frame (0,0,-1 when perfectly upright) */
  upDot: number;
  /** 15 joint angles in qpos order (incl. mouth at index 9) */
  joints: Float32Array;
  mouth: number;
  beakTip: [number, number, number];
  floorZ: number;
  height: number; // trunk height above the floor plane
}

type MujocoModule = any;

async function loadMujocoFn() {
  const mod = await import("@mujoco/mujoco");
  const m = mod as unknown as { default?: (options?: unknown) => Promise<MujocoModule> };
  const load: (options?: unknown) => Promise<MujocoModule> =
    typeof m.default === "function" ? m.default : (mod as unknown as (options?: unknown) => Promise<MujocoModule>);
  const isBrowser = typeof window !== "undefined" && typeof document !== "undefined";
  // In the browser the Emscripten glue is bundled by Vite, so point it at the .wasm we serve from /mujoco/.
  return isBrowser ? load({ locateFile: (p: string) => `/mujoco/${p}` }) : load();
}

export class MicroduckSim {
  readonly mj: MujocoModule;
  readonly model: any;
  readonly data: any;
  readonly controller: DuckController;

  private readonly trunkId: number;
  private readonly jawId: number;
  private readonly floorId: number;
  private readonly gyroAdr: number;
  private readonly qposIdx: number[] = [];
  private readonly qvelIdx: number[] = [];
  /** indices into the 15-joint arrays that the 14-dim policy uses (skips mouth at 9) */
  private readonly policyJointIdx: number[] = [];
  private readonly keyStand: number;
  private readonly standQpos: Float64Array;
  private readonly baseZ: number;
  private readonly ctrlBuf: Float64Array;
  private readonly gyro = new Float32Array(3);
  private readonly grav = new Float32Array(3);
  private readonly qpos14 = new Float32Array(14);
  private readonly qvel14 = new Float32Array(14);

  private acc = 0;
  private ticks = 0;
  private jointsCache = new Float32Array(15);

  mouthTarget = MOUTH_CLOSED;
  floorZ = 0;
  /** active raised platform (mocap box, top surface at z, half-extents hx/hy in sim metres) */
  platform: { x: number; y: number; z: number; hx: number; hy: number } | null = null;
  private readonly platformBodyId: number;
  private readonly platformMocapId: number;
  /** half size of the mocap box in scene.xml (fixed collider size) */
  static readonly PLATFORM_HALF = 0.55;
  /** kinematic carry: when set, trunk is pinned to this sim-space position each tick */
  held: { x: number; y: number; z: number } | null = null;
  /** one-shot wrench applied to the trunk for N physics substeps: [fx,fy,fz,tx,ty,tz], sim world frame */
  private wrench: Float64Array | null = null;
  private wrenchSteps = 0;
  private heldWrenchClearPending = false;

  private constructor(mj: MujocoModule, model: any, data: any, controller: DuckController) {
    this.mj = mj;
    this.model = model;
    this.data = data;
    this.controller = controller;

    this.trunkId = mj.mj_name2id(model, OBJ_BODY, "trunk_base");
    this.jawId = mj.mj_name2id(model, OBJ_BODY, "jaw");
    this.floorId = mj.mj_name2id(model, OBJ_GEOM, "floor");
    const gyroId = mj.mj_name2id(model, OBJ_SENSOR, "imu_ang_vel");
    if (this.trunkId < 0 || this.jawId < 0 || this.floorId < 0 || gyroId < 0) {
      throw new Error(`microduck model ids missing (trunk=${this.trunkId}, jaw=${this.jawId}, floor=${this.floorId}, gyro=${gyroId})`);
    }
    this.gyroAdr = model.sensor_adr[gyroId];
    this.platformBodyId = mj.mj_name2id(model, OBJ_BODY, "platform");
    this.platformMocapId = this.platformBodyId >= 0 ? model.body_mocapid[this.platformBodyId] : -1;
    this.keyStand = mj.mj_name2id(model, OBJ_KEY, "STAND");
    if (this.keyStand < 0) throw new Error("STAND keyframe not found");

    for (let j = 0; j < 15; j++) {
      this.qposIdx.push(7 + j);
      this.qvelIdx.push(6 + j);
      if (j !== 9) this.policyJointIdx.push(j);
    }
    this.standQpos = Float64Array.from(model.key_qpos.slice(this.keyStand * model.nq, this.keyStand * model.nq + model.nq));
    this.baseZ = this.standQpos[2];
    this.ctrlBuf = new Float64Array(model.nu);
    this.reset();
  }

  /** Loads MuJoCo WASM, mounts scene.xml + meshes into the emscripten FS, compiles the model. */
  static async create(assets: SimAssetSource, controller: DuckController): Promise<MicroduckSim> {
    const [mj, files] = await Promise.all([loadMujocoFn(), assets.listFiles()]);
    for (const dir of ["/robot", "/robot/mjcf", "/robot/mjcf/assets", "/robot/policies"]) {
      try {
        mj.FS.mkdir(dir);
      } catch {
        // already exists
      }
    }
    const order = [
      ...files.filter((f) => !f.startsWith("assets/")),
      ...files.filter((f) => f.startsWith("assets/"))
    ];
    // fetch in batches so we do not open 40 sockets at once on the headset
    const BATCH = 6;
    for (let i = 0; i < order.length; i += BATCH) {
      const batch = order.slice(i, i + BATCH);
      const datas = await Promise.all(batch.map((f) => assets.fetchFile(f)));
      for (let k = 0; k < batch.length; k++) {
        mj.FS.writeFile(`/robot/${batch[k]}`, datas[k]);
      }
    }
    const model = mj.MjModel.from_xml_path("/robot/mjcf/scene.xml");
    model.opt.timestep = SIM_DT;
    const data = new mj.MjData(model);
    const sim = new MicroduckSim(mj, model, data, controller);
    return sim;
  }

  /** Loads the policy binaries + manifest through the same asset source (files live at policies/…). */
  static async loadPolicies(assets: SimAssetSource): Promise<DuckNets> {
    const dec = new TextDecoder();
    const manifest = JSON.parse(dec.decode(await assets.fetchFile("policies/manifest.json"))) as PolicyManifest;
    const names = ["velstand", "sitstand", "ground_pick", "roulade", "happy_hop", "flamingo", "polite_bow"] as const;
    const blobs = await Promise.all(
      names.map(async (n) => {
        const entry = manifest.policies[n];
        if (!entry) throw new Error(`policy ${n} missing from manifest.json`);
        const bytes = await assets.fetchFile(`policies/${entry.file}`);
        const copy = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
        return new PolicyNetClass(n, entry, copy);
      })
    );
    return {
      velstand: blobs[0],
      sitstand: blobs[1],
      ground_pick: blobs[2],
      roulade: blobs[3],
      happy_hop: blobs[4],
      flamingo: blobs[5],
      polite_bow: blobs[6]
    };
  }

  // ------------------------------------------------------------------ control
  /**
   * Full reset to the STAND keyframe at (x, y) in sim coordinates, facing +X rotated by yaw about Z.
   * If platformZ > 0.02 the mocap platform is placed underneath (top surface at platformZ) and the
   * duck starts standing on it; otherwise it stands on the world floor (z = 0).
   */
  reset(x = 0, y = 0, yaw = 0, platformZ = 0, hx = MicroduckSim.PLATFORM_HALF, hy = MicroduckSim.PLATFORM_HALF): void {
    const d = this.data;
    this.mj.mj_resetDataKeyframe(this.model, d, this.keyStand);
    if (platformZ > 0.02) this.setPlatform(x, y, platformZ, hx, hy);
    else this.clearPlatform();
    const q = d.qpos;
    q[0] = x;
    q[1] = y;
    q[2] = this.baseZ + this.floorZ;
    q[3] = Math.cos(yaw / 2);
    q[4] = 0;
    q[5] = 0;
    q[6] = Math.sin(yaw / 2);
    d.qvel.fill(0);
    d.xfrc_applied.fill(0);
    d.ctrl.set(Array.from(this.standCtrl()));
    this.mj.mj_forward(this.model, d);
    this.controller.resetState();
    this.controller.setWalkTwist(0, 0, 0);
    this.held = null;
    this.wrench = null;
    this.wrenchSteps = 0;
    this.acc = 0;
    this.ticks = 0;
    this.mouthTarget = MOUTH_CLOSED;
  }

  private standCtrl(): Float64Array {
    // key_ctrl has 15 actuators in the same order as qpos joints
    return Float64Array.from(this.model.key_ctrl.slice(this.keyStand * this.model.nu, this.keyStand * this.model.nu + this.model.nu));
  }

  /** Put the mocap platform box under (x, y) with its top surface at height z. */
  setPlatform(x: number, y: number, z: number, hx = MicroduckSim.PLATFORM_HALF, hy = MicroduckSim.PLATFORM_HALF): void {
    if (this.platformMocapId < 0) return;
    this.platform = { x, y, z, hx: Math.min(hx, MicroduckSim.PLATFORM_HALF), hy: Math.min(hy, MicroduckSim.PLATFORM_HALF) };
    this.floorZ = z;
    this.data.mocap_pos.set([x, y, z], this.platformMocapId * 3);
    this.mj.mj_forward(this.model, this.data);
  }

  /** Remove the platform; the duck (and its floor reference) drops back to the world floor z = 0. */
  clearPlatform(): void {
    this.platform = null;
    this.floorZ = 0;
    if (this.platformMocapId >= 0) {
      this.data.mocap_pos.set([0, 0, -10], this.platformMocapId * 3);
    }
    this.mj.mj_forward(this.model, this.data);
  }

  /** Hard-hold the trunk at a horizontal position (used to keep pushes from clipping through room geometry). */
  setTrunkXZ(x: number, y: number): void {
    const d = this.data;
    d.qpos[0] = x;
    d.qpos[1] = y;
    d.qvel[0] = 0;
    d.qvel[1] = 0;
    this.mj.mj_forward(this.model, d);
  }

  /** Apply a horizontal push to the trunk: force (N) along (dx,dy) for ~0.12 s */
  pushImpulse(dx: number, dy: number, strength = 1.1): void {
    const len = Math.hypot(dx, dy) || 1;
    const fx = (dx / len) * strength;
    const fy = (dy / len) * strength;
    // a little torque so the body reacts like a palm hitting the torso
    const torque = (dx * 0.0 + dy * 0.0) + 0.02;
    this.applyWrench([fx, fy, 0.05, -fy * torque, fx * torque, 0], 24);
  }

  applyWrench(w: [number, number, number, number, number, number], substeps: number): void {
    if (!this.wrench) this.wrench = new Float64Array(6);
    for (let i = 0; i < 6; i++) this.wrench[i] = w[i];
    this.wrenchSteps = Math.max(this.wrenchSteps, substeps);
  }

  private setWrenchToData(): void {
    const arr = this.data.xfrc_applied;
    const base = this.trunkId * 6;
    if (this.wrench && this.wrenchSteps > 0) {
      for (let i = 0; i < 6; i++) arr[base + i] = this.wrench[i];
    } else {
      for (let i = 0; i < 6; i++) arr[base + i] = 0;
    }
  }

  /** advance wall-clock dt seconds; runs as many 50 Hz control ticks as fit (capped to avoid spiral of death) */
  advance(dt: number): void {
    this.acc += Math.min(dt, 0.1);
    let n = 0;
    while (this.acc >= CTRL_DT && n < 5) {
      this.tick();
      this.acc -= CTRL_DT;
      n++;
    }
    if (n === 5) this.acc = 0;
  }

  private tick(): void {
    const d = this.data;
    // kinematic carry: pin the trunk while it is held in a hand
    if (this.held) {
      d.qpos[0] = this.held.x;
      d.qpos[1] = this.held.y;
      d.qpos[2] = this.held.z;
      d.qvel[0] = 0;
      d.qvel[1] = 0;
      d.qvel[2] = 0;
      for (let i = 0; i < 3; i++) d.qvel[3 + i] *= 0.6;
      this.mj.mj_forward(this.model, d);
    }
    const sd = d.sensordata;
    this.gyro[0] = sd[this.gyroAdr];
    this.gyro[1] = sd[this.gyroAdr + 1];
    this.gyro[2] = sd[this.gyroAdr + 2];
    // projected gravity: R^T * (0,0,-1), quat = xquat[trunk]
    const qw = d.xquat[this.trunkId * 4];
    const qx = d.xquat[this.trunkId * 4 + 1];
    const qy = d.xquat[this.trunkId * 4 + 2];
    const qz = d.xquat[this.trunkId * 4 + 3];
    // projected gravity = R^T * (0,0,-1): c = qv x v ; v' = v + 2 w c + 2 qv x c
    {
      const vx = 0, vy = 0, vz = -1;
      const cx = qy * vz - qz * vy;
      const cy = qz * vx - qx * vz;
      const cz = qx * vy - qy * vx;
      this.grav[0] = vx - 2 * qw * cx + 2 * (qy * cz - qz * cy);
      this.grav[1] = vy - 2 * qw * cy + 2 * (qz * cx - qx * cz);
      this.grav[2] = vz - 2 * qw * cz + 2 * (qx * cy - qy * cx);
    }
    const qp = d.qpos;
    const qv = d.qvel;
    for (let k = 0; k < 14; k++) {
      const j = this.policyJointIdx[k];
      this.qpos14[k] = qp[this.qposIdx[j]];
      this.qvel14[k] = qv[this.qvelIdx[j]];
    }
    const targets = this.controller.tick(this.gyro, this.grav, this.qpos14, this.qvel14);
    // scatter 14 targets into the 15 actuators, mouth at slot 9 (emotions can override the beak)
    const ctrl = this.ctrlBuf;
    for (let k = 0; k < 9; k++) ctrl[k] = targets[k];
    ctrl[9] = this.controller.mouthOverride ?? this.mouthTarget;
    for (let k = 9; k < 14; k++) ctrl[k + 1] = targets[k];
    d.ctrl.set(Array.from(ctrl));

    for (let s = 0; s < DECIM; s++) {
      if (this.wrenchSteps > 0) {
        this.setWrenchToData();
        this.wrenchSteps--;
        if (this.wrenchSteps === 0) this.heldWrenchClearPending = true;
      } else if (this.heldWrenchClearPending) {
        this.setWrenchToData(); // zero it out once
        this.heldWrenchClearPending = false;
      }
      this.mj.mj_step(this.model, d);
    }
    this.ticks++;
  }

  // ------------------------------------------------------------------ readout
  getState(): DuckSimState {
    const d = this.data;
    const tp: [number, number, number] = [d.xpos[this.trunkId * 3], d.xpos[this.trunkId * 3 + 1], d.xpos[this.trunkId * 3 + 2]];
    const qw = d.xquat[this.trunkId * 4], qx = d.xquat[this.trunkId * 4 + 1], qy = d.xquat[this.trunkId * 4 + 2], qz = d.xquat[this.trunkId * 4 + 3];
    // yaw of body +X axis projected on world XY
    const fx = 1 - 2 * (qy * qy + qz * qz);
    const fy = 2 * (qx * qy + qw * qz);
    const yaw = Math.atan2(fy, fx);
    // world -Z in trunk frame (z component of projected gravity = upDot)
    const upDot = -this.projectGravityZ(qw, qx, qy, qz);
    for (let j = 0; j < 15; j++) this.jointsCache[j] = d.qpos[this.qposIdx[j]];
    // beak tip: jaw body xpos + R_jaw * BEAK_TIP_LOCAL
    const jp = [d.xpos[this.jawId * 3], d.xpos[this.jawId * 3 + 1], d.xpos[this.jawId * 3 + 2]];
    const m = d.xmat;
    const jb = this.jawId * 9;
    const lx = BEAK_TIP_LOCAL[0], ly = BEAK_TIP_LOCAL[1], lz = BEAK_TIP_LOCAL[2];
    const tip: [number, number, number] = [
      jp[0] + m[jb] * lx + m[jb + 1] * ly + m[jb + 2] * lz,
      jp[1] + m[jb + 3] * lx + m[jb + 4] * ly + m[jb + 5] * lz,
      jp[2] + m[jb + 6] * lx + m[jb + 7] * ly + m[jb + 8] * lz
    ];
    return {
      time: d.time,
      label: this.controller.label,
      actionScale: this.controller.actionScale,
      trunkPos: tp,
      trunkQuat: [qw, qx, qy, qz],
      yaw,
      upDot,
      joints: this.jointsCache,
      mouth: this.jointsCache[9],
      beakTip: tip,
      floorZ: this.floorZ,
      height: tp[2] - this.floorZ
    };
  }

  private projectGravityZ(qw: number, qx: number, qy: number, qz: number): number {
    // z component of R^T * (0,0,-1)
    const vx = 0, vy = 0, vz = -1;
    const cx = qy * vz - qz * vy;
    const cy = qz * vx - qx * vz;
    const cz = qx * vy - qy * vx;
    return vz - 2 * qw * cz + 2 * (qx * cy - qy * cx);
  }
}



