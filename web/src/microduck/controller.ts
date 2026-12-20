/**
 * Port of the official robotd controller (pollen-robotics/microduck `robotd/src/control.rs`
 * + `duck-control/src/obs.rs`) for running the released policies inside MuJoCo WASM.
 *
 * Behaviour mirrored from the daemon:
 *  - gait slot: `velstand` handles standing, walking, steering AND fall recovery
 *    (action_scale 0.9 while walking, 1.0 while standing still at |twist| <= 0.05)
 *  - sit/stand: `alpha_sitstand`; twist.x = 1.0 while sitting (2.0 s glide), 0.0 while rising
 *    (1.0 s), afterwards back to the gait policy
 *  - ground pick: `alpha_ground_pick`; twist = [cos(2πφ), sin(2πφ), 0], φ advances dt/4.0 s
 *    from 0 to end_phase 0.7 (2.8 s window)
 *  - roulade: forward roll, 1.0 s window at standing tuning
 *  - polite bow: `polite_bow` one-shot episodic policy (4.0 s, zero command block)
 *  - happy hop: `happy_hop` one-shot episodic policy (3.0 s per hop, zero command block), with
 *    the required 1 control-step action delay and pass-through (no) action low-pass
 *  - flamingo: `flamingo` perpetual policy, twist = [flag, side, 0] (flag 1 = one foot up,
 *    side +1 = right foot down / left leg lifted), 1.5 s unwind with [0, 0, 0]
 *  - emotions: official `pollen-robotics/microduck-emotions` keyframes override head(4) +
 *    body(6) commands and the mouth while the clip plays (zero twist, velstand policy)
 *  - head/legs first-order low-pass on joint targets (head 0.5, legs 0.7)
 *  - observation layout (61D): base_ang_vel(3) + projected_gravity(3) + joint_pos-rel(14)
 *    + joint_vel(14) + last_action(14) + twist(3) + head_cmd(4) + body_cmd(6)
 */
import type { PolicyNet } from "./policyNet";

export const CTRL_DT = 0.02; // 50 Hz policy rate
export type GaitLabel =
  | "stand"
  | "walk"
  | "sit"
  | "rise"
  | "roulade"
  | "ground_pick"
  | "polite_bow"
  | "happy_hop"
  | "flamingo";

export const DEFAULT_JOINT_POS = new Float64Array([
  0.0, -0.0872664626, -0.457924, -0.0049403, 0.452984, // left leg
  0.34906585, 0.34906585, 0.0, 0.0, // neck pitch, head pitch, head yaw, head roll
  0.0, 0.0872664626, 0.457924, 0.0049403, -0.452984 // right leg
]);

export const MOUTH_CLOSED = -0.0872664626;
export const MOUTH_OPEN = 0.48;

const ACTION_SCALE = 0.9;
const STANDING_ACTION_SCALE = 1.0;
const PICK_ACTION_SCALE = 1.0;
const HEAD_LOWPASS = 0.5;
const LEGS_LOWPASS = 0.7;
const SITSTAND_RAMP_S = 2.0;
const SITSTAND_RISE_S = 1.0;
const PICK_PERIOD_S = 4.0;
const PICK_END_PHASE = 0.7;
const ROULADE_DURATION_S = 1.0;
const BOW_DURATION_S = 4.0;
/**
 * happy_hop is a 3 s episodic policy that bounces ~5 times. To make "跳两下" literally two hops we
 * run only the first 0.55 s of the episode (crouch + one takeoff + landing + settle, the next
 * crouch starts around 0.68 s), then hand back to velstand for a short 0.25 s standing gap before
 * the next burst.
 */
const HOP_BURST_S = 0.55;
const HOP_GAP_S = 0.25;
const FLAMINGO_HOLD_S = 2.0;
const FLAMINGO_UNWIND_S = 1.5;
/** official emotions put the beak 0.1 s ahead of the keyframes to match the servo lag */
const EMOTION_MOUTH_LEAD_S = 0.1;
/** below this projected-gravity "up" component the duck is considered tipped over */
const FALLEN_UPDOT = 0.35;
/** twist command smoothing (daemon feeds a smoothed twist; we do it here) */
const TWIST_TAU_S = 0.12;

/** One keyframe of an official microduck emotion JSON (`pollen-robotics/microduck-emotions`). */
export interface EmotionKeyframe {
  t: number;
  neck?: number;
  head_pitch?: number;
  head_yaw?: number;
  head_roll?: number;
  body_pitch?: number;
  body_z?: number;
  mouth?: number;
}

export interface EmotionClip {
  name: string;
  keyframes: EmotionKeyframe[];
}

export interface DuckNets {
  velstand: PolicyNet;
  sitstand: PolicyNet;
  ground_pick: PolicyNet;
  roulade: PolicyNet;
  happy_hop: PolicyNet;
  flamingo: PolicyNet;
  polite_bow: PolicyNet;
}

export interface ControllerEvents {
  onLabelChange?: (label: GaitLabel, prev: GaitLabel) => void;
  onPickPhase?: (phase: number | null) => void;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

export class DuckController {
  readonly nets: DuckNets;
  readonly events: ControllerEvents;

  readonly lastAction = new Float32Array(14);
  readonly twist = new Float32Array(3); // actual twist fed to the policy this tick
  private previous: Float64Array | null = null;

  label: GaitLabel = "stand";
  actionScale = 1.0;

  /** raw walk command requested by the navigator (vx, vy, vyaw) */
  private walkTwist = new Float32Array(3);
  /** smoothed twist actually sent to the gait policy */
  private walkTwistSmooth = new Float32Array(3);

  sit: "up" | "sitting" | "rising" = "up";
  sitSettle = 0; // time left in the sit glide window
  riseLeft = 0;
  pickPhase: number | null = null;
  skillLeft: number | null = null; // roulade remaining seconds
  bowLeft: number | null = null; // polite-bow remaining seconds
  hopLeft: number | null = null; // current happy-hop burst remaining seconds
  hopGapLeft = 0; // standing gap (velstand) between two single-hop bursts
  hopQueue = 0; // extra single-hop bursts queued after the current one
  flamingo: { phase: "none" | "hold" | "unwind"; side: 1 | -1; timeLeft: number } = {
    phase: "none",
    side: 1,
    timeLeft: 0
  };
  /** mouth angle override while an emotion drives the beak (null = normal mouth control) */
  mouthOverride: number | null = null;

  private readonly hopPrevAction = new Float32Array(14); // 1-step delayed action buffer (happy hop)
  private emotion: { name: string; keys: EmotionKeyframe[]; t: number; duration: number } | null = null;
  private readonly headCmd = new Float32Array(4); // obs[51..54]: neck_pitch, head_pitch, head_yaw, head_roll
  private readonly bodyCmd = new Float32Array(6); // obs[55..60]: x, y, z, roll, pitch, yaw
  private readonly obs = new Float32Array(61);

  constructor(nets: DuckNets, events: ControllerEvents = {}) {
    this.nets = nets;
    this.events = events;
  }

  get emotionName(): string | null {
    return this.emotion?.name ?? null;
  }

  get emotionTime(): number {
    return this.emotion?.t ?? 0;
  }

  get emotionActive(): boolean {
    return this.emotion !== null;
  }

  // ------------------------------------------------------------------ requests
  resetState(): void {
    this.lastAction.fill(0);
    this.previous = null;
    this.walkTwist.fill(0);
    this.walkTwistSmooth.fill(0);
    this.twist.fill(0);
    this.sit = "up";
    this.sitSettle = 0;
    this.riseLeft = 0;
    this.pickPhase = null;
    this.skillLeft = null;
    this.bowLeft = null;
    this.hopLeft = null;
    this.hopGapLeft = 0;
    this.hopQueue = 0;
    this.hopPrevAction.fill(0);
    this.flamingo = { phase: "none", side: 1, timeLeft: 0 };
    this.emotion = null;
    this.mouthOverride = null;
    this.headCmd.fill(0);
    this.bodyCmd.fill(0);
    this.setLabel("stand");
  }

  /** sets the requested walk velocity (body frame m/s, rad/s); call every tick while navigating */
  setWalkTwist(vx: number, vy: number, vyaw: number): void {
    this.walkTwist[0] = vx;
    this.walkTwist[1] = vy;
    this.walkTwist[2] = vyaw;
  }

  /** any motion skill that owns the body (gait overlay / one-shots) */
  private get busyWithSkill(): boolean {
    return (
      this.pickPhase !== null ||
      this.skillLeft !== null ||
      this.bowLeft !== null ||
      this.hopLeft !== null ||
      this.hopGapLeft > 0 ||
      this.flamingo.phase !== "none" ||
      this.emotion !== null
    );
  }

  get isBusy(): boolean {
    return this.sit !== "up" || this.busyWithSkill;
  }

  /** left single pinch: sit <-> stand toggle. Returns true if accepted. */
  requestSitToggle(): boolean {
    if (this.busyWithSkill) return false;
    if (this.sit === "up") {
      this.sit = "sitting";
      this.sitSettle = SITSTAND_RAMP_S;
      return true;
    }
    if (this.sit === "sitting") {
      this.sit = "rising";
      this.riseLeft = SITSTAND_RISE_S;
      return true;
    }
    return false; // already rising
  }

  /** left double pinch: forward roll (roulade). Returns true if accepted. */
  requestRoulade(): boolean {
    if (this.sit !== "up" || this.busyWithSkill) return false;
    this.skillLeft = ROULADE_DURATION_S;
    return true;
  }

  /** begin a ground-pick cycle (crouch, beak to floor, stand up). Returns true if accepted. */
  requestPick(): boolean {
    if (this.sit !== "up" || this.busyWithSkill) return false;
    this.pickPhase = 0;
    return true;
  }

  /** voice "你好": polite bow one-shot (4.0 s, zero command, returns to stand). */
  requestBow(): boolean {
    if (this.sit !== "up" || this.busyWithSkill) return false;
    this.bowLeft = BOW_DURATION_S;
    return true;
  }

  /** voice "跳两下": queue `count` single-hop bursts (each ~0.55 s happy_hop + 0.25 s settle). */
  requestHappyHop(count = 1): boolean {
    if (this.sit !== "up" || this.busyWithSkill) return false;
    const n = Math.max(1, Math.floor(count));
    this.hopLeft = HOP_BURST_S;
    this.hopGapLeft = 0;
    this.hopQueue = n - 1;
    this.hopPrevAction.fill(0);
    return true;
  }

  /**
   * voice "金鸡独立": start standing on one foot (left leg lifted); calling again while lifted
   * puts the foot down (unwind). Auto-lowers after FLAMINGO_HOLD_S.
   */
  requestFlamingo(): boolean {
    if (this.sit !== "up") return false;
    if (this.flamingo.phase === "hold") {
      this.flamingo.phase = "unwind";
      this.flamingo.timeLeft = FLAMINGO_UNWIND_S;
      return true;
    }
    if (this.busyWithSkill) return false;
    this.flamingo = { phase: "hold", side: 1, timeLeft: FLAMINGO_HOLD_S };
    return true;
  }

  /** play an official emotion (head + body command timeline + beak) on top of standing. */
  startEmotion(name: string, keyframes: EmotionKeyframe[]): boolean {
    if (this.sit !== "up" || this.busyWithSkill || !keyframes.length) return false;
    const keys = [...keyframes].sort((a, b) => a.t - b.t);
    this.emotion = { name, keys, t: 0, duration: keys[keys.length - 1].t };
    return true;
  }

  private setLabel(next: GaitLabel): void {
    if (next === this.label) return;
    const prev = this.label;
    this.label = next;
    this.events.onLabelChange?.(next, prev);
  }

  /** linear interpolation between the keyframes around `t`; returns the mouth value 0..1 at t+lead */
  private evalEmotion(t: number, head: Float32Array, body: Float32Array): number {
    const em = this.emotion!;
    const keys = em.keys;
    const sample = (tt: number, pick: (k: EmotionKeyframe) => number | undefined): number => {
      const first = keys[0];
      if (tt <= first.t) return pick(first) ?? 0;
      const last = keys[keys.length - 1];
      if (tt >= last.t) return pick(last) ?? 0;
      let i = 0;
      while (i + 1 < keys.length && keys[i + 1].t < tt) i++;
      const a = keys[i];
      const b = keys[Math.min(i + 1, keys.length - 1)];
      const span = b.t - a.t;
      const w = span > 1e-9 ? (tt - a.t) / span : 0;
      const av = pick(a) ?? 0;
      const bv = pick(b) ?? 0;
      return av + (bv - av) * w;
    };
    head[0] = sample(t, (k) => k.neck);
    head[1] = sample(t, (k) => k.head_pitch);
    head[2] = sample(t, (k) => k.head_yaw);
    head[3] = sample(t, (k) => k.head_roll);
    body[0] = 0;
    body[1] = 0;
    body[2] = sample(t, (k) => k.body_z);
    body[3] = 0;
    body[4] = sample(t, (k) => k.body_pitch);
    body[5] = 0;
    return sample(t + EMOTION_MOUTH_LEAD_S, (k) => k.mouth);
  }

  // ------------------------------------------------------------------ one 50 Hz tick
  /**
   * @param gyro   base angular velocity in body frame (rad/s) — from IMU gyro sensor
   * @param grav   projected gravity in body frame (unit, world -Z rotated into body)
   * @param qpos14 14 policy joints (mouth excluded), radians
   * @param qvel14 14 policy joint velocities
   * @returns absolute joint targets for the 14 policy joints (mouth handled separately)
   */
  tick(gyro: Float32Array, grav: Float32Array, qpos14: Float32Array, qvel14: Float32Array): Float64Array {
    const dt = CTRL_DT;

    // ---- advance / expire windows
    if (this.emotion && this.emotion.t > this.emotion.duration + 1e-6) this.emotion = null;
    if (this.skillLeft !== null && this.skillLeft <= 0) this.skillLeft = null;
    if (this.bowLeft !== null && this.bowLeft <= 0) this.bowLeft = null;
    if (this.hopLeft !== null && this.hopLeft <= 0) {
      this.hopLeft = null;
      if (this.hopQueue > 0) this.hopGapLeft = HOP_GAP_S;
    }
    if (this.hopGapLeft > 0) {
      this.hopGapLeft -= dt;
      if (this.hopGapLeft <= 0) {
        this.hopGapLeft = 0;
        if (this.hopQueue > 0) {
          this.hopQueue--;
          this.hopLeft = HOP_BURST_S;
          this.hopPrevAction.fill(0);
        }
      }
    }
    if (this.sit === "rising" && this.riseLeft <= 0) this.sit = "up";

    // ---- a real fall ends one-shot / overlay skills so velstand takes over fall recovery
    const upright = -grav[2];
    if (upright < FALLEN_UPDOT) {
      if (this.emotion) this.emotion = null;
      if (this.hopLeft !== null) {
        this.hopLeft = null;
        this.hopGapLeft = 0;
        this.hopQueue = 0;
      }
      if (this.bowLeft !== null) this.bowLeft = null;
      if (this.flamingo.phase !== "none") this.flamingo = { phase: "none", side: 1, timeLeft: 0 };
    }

    // ---- twist smoothing (only used by the gait policy)
    const k = 1 - Math.exp(-dt / TWIST_TAU_S);
    for (let i = 0; i < 3; i++) this.walkTwistSmooth[i] += (this.walkTwist[i] - this.walkTwistSmooth[i]) * k;

    // ---- route
    let net: PolicyNet;
    let scale = 1.0;
    let hopDelay = false;
    let hopPassThrough = false;
    this.headCmd.fill(0);
    this.bodyCmd.fill(0);
    this.mouthOverride = null;

    if (this.emotion) {
      net = this.nets.velstand;
      this.twist[0] = this.twist[1] = this.twist[2] = 0;
      scale = STANDING_ACTION_SCALE;
      this.setLabel("stand");
      const mouth01 = clamp01(this.evalEmotion(this.emotion.t, this.headCmd, this.bodyCmd));
      this.mouthOverride = MOUTH_CLOSED + mouth01 * (MOUTH_OPEN - MOUTH_CLOSED);
    } else if (this.hopLeft !== null) {
      net = this.nets.happy_hop;
      this.twist[0] = this.twist[1] = this.twist[2] = 0;
      scale = STANDING_ACTION_SCALE;
      hopDelay = true;
      hopPassThrough = true;
      this.setLabel("happy_hop");
    } else if (this.hopGapLeft > 0) {
      // settle upright on velstand between two single-hop bursts (keeps the label so the toast shows once)
      net = this.nets.velstand;
      this.twist[0] = this.twist[1] = this.twist[2] = 0;
      scale = STANDING_ACTION_SCALE;
      this.setLabel("happy_hop");
    } else if (this.bowLeft !== null) {
      net = this.nets.polite_bow;
      this.twist[0] = this.twist[1] = this.twist[2] = 0;
      scale = STANDING_ACTION_SCALE;
      this.setLabel("polite_bow");
    } else if (this.flamingo.phase !== "none") {
      net = this.nets.flamingo;
      if (this.flamingo.phase === "hold") {
        this.twist[0] = 1;
        this.twist[1] = this.flamingo.side;
      } else {
        this.twist[0] = 0;
        this.twist[1] = 0;
      }
      this.twist[2] = 0;
      scale = STANDING_ACTION_SCALE;
      this.setLabel("flamingo");
    } else if (this.skillLeft !== null) {
      net = this.nets.roulade;
      this.twist[0] = this.twist[1] = this.twist[2] = 0;
      scale = STANDING_ACTION_SCALE;
      this.setLabel("roulade");
    } else if (this.pickPhase !== null) {
      net = this.nets.ground_pick;
      const ang = Math.PI * 2 * this.pickPhase;
      this.twist[0] = Math.cos(ang);
      this.twist[1] = Math.sin(ang);
      this.twist[2] = 0;
      scale = PICK_ACTION_SCALE;
      this.setLabel("ground_pick");
    } else if (this.sit === "sitting") {
      net = this.nets.sitstand;
      this.twist[0] = 1;
      this.twist[1] = 0;
      this.twist[2] = 0;
      scale = 1.0;
      this.setLabel("sit");
    } else if (this.sit === "rising") {
      net = this.nets.sitstand;
      this.twist[0] = this.twist[1] = this.twist[2] = 0;
      scale = 1.0;
      this.setLabel("rise");
    } else {
      net = this.nets.velstand;
      this.twist[0] = this.walkTwistSmooth[0];
      this.twist[1] = this.walkTwistSmooth[1];
      this.twist[2] = this.walkTwistSmooth[2];
      const mag = Math.hypot(this.twist[0], this.twist[1], this.twist[2]);
      const standing = mag <= 0.05;
      scale = standing ? STANDING_ACTION_SCALE : ACTION_SCALE;
      this.setLabel(standing ? "stand" : "walk");
    }
    this.actionScale = scale;

    // ---- observation (61D)
    const obs = this.obs;
    obs[0] = gyro[0];
    obs[1] = gyro[1];
    obs[2] = gyro[2];
    obs[3] = grav[0];
    obs[4] = grav[1];
    obs[5] = grav[2];
    for (let i = 0; i < 14; i++) {
      obs[6 + i] = qpos14[i] - DEFAULT_JOINT_POS[i];
      obs[20 + i] = qvel14[i];
      obs[34 + i] = this.lastAction[i];
    }
    obs[48] = this.twist[0];
    obs[49] = this.twist[1];
    obs[50] = this.twist[2];
    for (let i = 0; i < 4; i++) obs[51 + i] = this.headCmd[i]; // head_command(4)
    for (let i = 0; i < 6; i++) obs[55 + i] = this.bodyCmd[i]; // body_command(6)

    const action = net.forward(obs);
    for (let i = 0; i < 14; i++) this.lastAction[i] = action[i];

    // ---- joint targets (+ happy-hop one-step action delay; observed in infer_policy.py --delay 1)
    const targets = new Float64Array(14);
    if (hopDelay) {
      for (let j = 0; j < 14; j++) targets[j] = DEFAULT_JOINT_POS[j] + scale * this.hopPrevAction[j];
      for (let j = 0; j < 14; j++) this.hopPrevAction[j] = action[j];
    } else {
      for (let j = 0; j < 14; j++) targets[j] = DEFAULT_JOINT_POS[j] + scale * action[j];
    }

    // ---- low-pass filter (first tick bypasses; happy-hop contract requires pass-through)
    if (hopPassThrough) {
      this.previous = targets;
    } else if (this.previous !== null) {
      for (let j = 5; j < 9; j++) targets[j] = HEAD_LOWPASS * targets[j] + (1 - HEAD_LOWPASS) * this.previous[j];
      for (let j = 0; j < 5; j++) targets[j] = LEGS_LOWPASS * targets[j] + (1 - LEGS_LOWPASS) * this.previous[j];
      for (let j = 9; j < 14; j++) targets[j] = LEGS_LOWPASS * targets[j] + (1 - LEGS_LOWPASS) * this.previous[j];
      this.previous = targets;
    } else {
      this.previous = targets;
    }

    // ---- advance windows
    if (this.pickPhase !== null) {
      const p = this.pickPhase + dt / PICK_PERIOD_S;
      if (p >= PICK_END_PHASE) {
        this.pickPhase = null;
        this.events.onPickPhase?.(null);
      } else {
        this.pickPhase = p;
        this.events.onPickPhase?.(p);
      }
    }
    if (this.skillLeft !== null) this.skillLeft -= dt;
    if (this.bowLeft !== null) this.bowLeft -= dt;
    if (this.hopLeft !== null) this.hopLeft -= dt;
    if (this.flamingo.phase !== "none") {
      this.flamingo.timeLeft -= dt;
      if (this.flamingo.timeLeft <= 0) {
        if (this.flamingo.phase === "hold") {
          this.flamingo.phase = "unwind";
          this.flamingo.timeLeft = FLAMINGO_UNWIND_S;
        } else {
          this.flamingo = { phase: "none", side: 1, timeLeft: 0 };
        }
      }
    }
    if (this.emotion) this.emotion.t += dt;
    if (this.sit === "rising") this.riseLeft -= dt;
    if (this.sitSettle > 0) this.sitSettle = Math.max(0, this.sitSettle - dt);

    return targets;
  }
}