/**
 * High-level "brain" for the Microduck: navigation steering (velocity commands for the
 * velstand policy), rag placement + beak pick-up choreography, grab/carry and pushes.
 * Runs entirely in MuJoCo sim coordinates (x forward-ish, y left, z up; metres).
 */
import { MOUTH_CLOSED, MOUTH_OPEN } from "./controller";
import type { DuckController } from "./controller";
import { BEAK_TIP_LOCAL, type DuckSimState, type MicroduckSim } from "./mujocoDuck";

export interface RagState {
  active: boolean;
  x: number;
  y: number;
  z: number;
  state: "onFloor" | "carried";
  rot: number; // yaw of the cloth on the floor
  autoPick: boolean;
}

export interface BrainEvents {
  onToast?: (text: string) => void;
  onRagChange?: (rag: RagState) => void;
  onArrive?: () => void;
  onBlocked?: (kind: "wall" | "furniture") => void;
  /** the duck gently put the carried rag down (by the user's hand) */
  onRagDrop?: () => void;
}

const MAX_FWD = 0.30; // m/s (velstand was trained up to 0.4)
const MAX_TURN = 2.0; // commanded yaw rate (v7 tracks ~0.9 rad/s at this value)
const ARRIVE_EPS = 0.05;
/** where the beak touches the floor relative to the trunk when ground_pick reaches its lowest point */
const BEAK_OFFSET_FWD = 0.085;
const BEAK_OFFSET_LEFT = -0.03;
/** cloth is 13.5 x 10.5 cm: anywhere on the cloth (plus beak tip width) counts as a grab */
const GRAB_RADIUS = 0.105;
const GRAB_MAX_DZ = 0.08;
const GRAB_MAX_H = 0.065;
const RAG_MAX_RETRIES = 3;
/** max commanded yaw rate for the voice spin (velstand tracks ~45% of the command) */
const SPIN_MAX_CMD = 2.8;
const SPIN_DONE_EPS = 0.05; // rad (~3°)
const SPIN_POS_GAIN = 0.9; // gentle translation hold so the spin stays in place
const SPIN_POS_MAX = 0.055; // m/s

function clamp(v: number, a: number, b: number): number {
  return v < a ? a : v > b ? b : v;
}

function wrapPi(a: number): number {
  return Math.atan2(Math.sin(a), Math.cos(a));
}

export class DuckBrain {
  readonly sim: MicroduckSim;
  readonly controller: DuckController;
  readonly events: BrainEvents;

  private target: { x: number; y: number; kind: "walk" | "rag" | "drop" } | null = null;
  rag: RagState = { active: false, x: 0, y: 0, z: 0, state: "onFloor", rot: 0, autoPick: false };
  private pickStage: "none" | "approach" | "crouch" = "none";
  private pickRetries = 0;
  /** lowest beak position of the current ground_pick window (for grab test + retry correction) */
  private pickBest: { d: number; dz: number; h: number; tip: [number, number, number] } | null = null;
  /** receiving hand: where the duck should put the carried rag back (sim coords on a walkable surface) */
  private handDrop: { x: number; y: number; z: number } | null = null;
  private dropAim: { x: number; y: number } | null = null;
  private dropStage: "none" | "crouch" = "none";
  private dropRetries = 0;
  private dropCooldown = 0;
  private lastState: DuckSimState;
  // ---- voice "转两圈": closed-loop in-place spin tracked against the real integrated yaw
  private spinActive = false;
  private spinDir = 1; // +1 = counter-clockwise / left
  private spinRemain = 0; // radians of yaw still to accumulate (along spinDir)
  private spinLastYaw = 0;
  private spinElapsed = 0;
  private spinStartX = 0;
  private spinStartY = 0;

  /**
   * Optional room-model hooks (set by main from the WebXR plane-detection room).
   *  - supportTest(sx, sy): is the duck still over the raised surface it stands on? (sim x/y)
   *  - blockedTest(sx, sy, feetZ): "wall" | "furniture" when that spot is occupied by room geometry
   */
  supportTest: ((x: number, y: number) => boolean) | null = null;
  blockedTest: ((x: number, y: number, feetZ: number) => "wall" | "furniture" | null) | null = null;

  constructor(sim: MicroduckSim, controller: DuckController, events: BrainEvents = {}) {
    this.sim = sim;
    this.controller = controller;
    this.events = events;
    this.lastState = sim.getState();
  }

  get state(): DuckSimState {
    return this.lastState;
  }

  get navTarget(): { x: number; y: number; kind: string } | null {
    return this.target;
  }

  get isSpinning(): boolean {
    return this.spinActive;
  }

  get spinRemainingRad(): number {
    return this.spinActive ? this.spinRemain : 0;
  }

  private cancelSpin(): void {
    this.spinActive = false;
    this.spinRemain = 0;
  }

  reset(): void {
    this.target = null;
    this.cancelSpin();
    this.rag.active = false;
    this.rag.state = "onFloor";
    this.rag.autoPick = false;
    this.pickStage = "none";
    this.pickRetries = 0;
    this.pickBest = null;
    this.handDrop = null;
    this.dropAim = null;
    this.dropStage = "none";
    this.dropRetries = 0;
    this.dropCooldown = 0;
    this.events.onRagChange?.(this.rag);
    this.lastState = this.sim.getState();
  }

  /** receiving hand: a reachable point on the duck's walking level where it should set the rag down */
  setHandDrop(x: number, y: number, z: number): void {
    this.handDrop = { x, y, z };
  }

  clearHandDrop(): void {
    this.handDrop = null;
  }

  // ------------------------------------------------------------------ commands
  /** single right pinch on the floor: walk to a point (cancels rag auto-pick routing) */
  walkTo(x: number, y: number): void {
    this.cancelSpin();
    if (this.controller.sit !== "up") {
      // while sitting, a move request stands the duck up first
      this.controller.requestSitToggle();
    }
    this.pickStage = "none";
    if (this.rag.active && this.rag.state === "onFloor") this.rag.autoPick = false;
    this.target = { x, y, kind: "walk" };
  }

  /** double right pinch on a surface: drop a rag there; the duck will walk over and pick it up with its beak */
  placeRag(x: number, y: number, z: number): void {
    this.cancelSpin();
    this.rag.active = true;
    this.rag.x = x;
    this.rag.y = y;
    this.rag.z = z;
    this.rag.state = "onFloor";
    this.rag.rot = (x * 7.3 + y * 3.1) % Math.PI;
    this.rag.autoPick = true;
    this.pickStage = "approach";
    this.pickRetries = 0;
    this.pickBest = null;
    this.dropStage = "none";
    this.dropAim = null;
    this.dropRetries = 0;
    this.dropCooldown = 0;
    this.events.onRagChange?.(this.rag);
    this.events.onToast?.("放下一块抹布！小鸭子去叼回来～");
    if (this.controller.isBusy) {
      // wait until sit/roll/pick finishes; update() will pick the rag up afterwards
      this.target = null;
    } else {
      this.routeToRag();
    }
  }

  sitToggle(): boolean {
    if (this.sim.held) return false;
    this.cancelSpin();
    const ok = this.controller.requestSitToggle();
    if (ok) {
      this.target = null;
      this.pickStage = this.rag.active && this.rag.state === "onFloor" ? "approach" : "none";
    }
    return ok;
  }

  roulade(): boolean {
    if (this.sim.held) return false;
    this.cancelSpin();
    const ok = this.controller.requestRoulade();
    if (ok) this.target = null;
    return ok;
  }

  /** voice "你好": polite bow one-shot (returns to stand). */
  bow(): boolean {
    if (this.sim.held) return false;
    this.cancelSpin();
    const ok = this.controller.requestBow();
    if (ok) this.target = null;
    return ok;
  }

  /** voice "跳两下": queue happy-hop cycles (3 s each). */
  happyHop(count = 1): boolean {
    if (this.sim.held) return false;
    this.cancelSpin();
    const ok = this.controller.requestHappyHop(count);
    if (ok) this.target = null;
    return ok;
  }

  /** voice "金鸡独立": stand on one foot (second call puts the foot down). */
  flamingo(): boolean {
    if (this.sim.held) return false;
    this.cancelSpin();
    const ok = this.controller.requestFlamingo();
    if (ok) this.target = null;
    return ok;
  }

  /**
   * voice "转两圈": spin in place `turns` full turns (dir=+1 counter-clockwise, -1 clockwise).
   * Uses closed-loop feedback on the real integrated yaw so it always lands back on the
   * original heading, regardless of how the policy tracks the commanded twist.
   */
  spin(turns = 2, dir = 1): boolean {
    if (this.sim.held) return false;
    if (this.controller.isBusy) return false;
    const s = this.lastState;
    if (s.upDot < 0.55) return false;
    if (this.rag.active && this.rag.state === "carried") return false;
    this.target = null;
    if (this.rag.active && this.rag.state === "onFloor" && this.pickStage === "approach") this.pickStage = "none";
    this.spinActive = true;
    this.spinDir = dir >= 0 ? 1 : -1;
    this.spinRemain = Math.max(1, turns) * Math.PI * 2;
    this.spinLastYaw = s.yaw;
    this.spinElapsed = 0;
    this.spinStartX = s.trunkPos[0];
    this.spinStartY = s.trunkPos[1];
    this.controller.setWalkTwist(0, 0, 0);
    return true;
  }

  push(dx: number, dy: number, strength = 1.1): void {
    this.sim.pushImpulse(dx, dy, strength);
  }

  beginGrab(): void {
    this.cancelSpin();
    this.target = null;
    const s = this.lastState;
    this.sim.held = { x: s.trunkPos[0], y: s.trunkPos[1], z: s.trunkPos[2] };
    this.sim.controller.setWalkTwist(0, 0, 0);
  }

  moveGrab(x: number, y: number, z: number): void {
    if (!this.sim.held) return;
    this.sim.held.x = x;
    this.sim.held.y = y;
    this.sim.held.z = z;
  }

  endGrab(): void {
    this.sim.held = null;
  }

  get grabbing(): boolean {
    return this.sim.held !== null;
  }

  // ------------------------------------------------------------------ rag approach
  /** trunk target so that the lowest beak point lands on (gx, gy) when facing it from here */
  private approachTo(gx: number, gy: number): { tx: number; ty: number } {
    const s = this.lastState;
    const dx = gx - s.trunkPos[0];
    const dy = gy - s.trunkPos[1];
    const yaw = Math.atan2(dy, dx);
    const c = Math.cos(yaw), sn = Math.sin(yaw);
    // trunk target so that trunk + Rz(yaw)*(BEAK_OFFSET_FWD, BEAK_OFFSET_LEFT) == goal
    return {
      tx: gx - (c * BEAK_OFFSET_FWD - sn * BEAK_OFFSET_LEFT),
      ty: gy - (sn * BEAK_OFFSET_FWD + c * BEAK_OFFSET_LEFT)
    };
  }

  private routeToRag(): void {
    const { tx, ty } = this.approachTo(this.rag.x, this.rag.y);
    this.target = { x: tx, y: ty, kind: "rag" };
  }

  private releaseRagAtFeet(s: DuckSimState): void {
    this.rag.state = "onFloor";
    this.rag.x = s.beakTip[0];
    this.rag.y = s.beakTip[1];
    this.rag.z = s.floorZ;
    this.rag.rot = (this.rag.x * 7.3 + this.rag.y * 3.1) % Math.PI;
    this.rag.autoPick = false;
    this.sim.mouthTarget = MOUTH_CLOSED;
    this.dropStage = "none";
    this.dropAim = null;
    this.dropRetries = 0;
    this.target = null;
    this.events.onToast?.("抹布放回你手边啦～");
    this.events.onRagChange?.(this.rag);
    this.events.onRagDrop?.();
  }

  // ------------------------------------------------------------------ frame update
  update(dt: number): void {
    const ctrl = this.controller;
    let s = this.lastState;

    // If a rag waits on the floor and the duck is free, (re)start routing
    if (this.rag.active && this.rag.state === "onFloor" && this.pickStage === "none" && !ctrl.isBusy && !this.sim.held) {
      this.pickStage = "approach";
      if (this.rag.autoPick) this.routeToRag();
    }

    if (this.dropCooldown > 0) this.dropCooldown = Math.max(0, this.dropCooldown - dt);

    // ---- carrying the rag: bring it back to the user's receiving hand and put it down there
    if (
      this.rag.active &&
      this.rag.state === "carried" &&
      !this.sim.held &&
      this.dropStage === "none" &&
      !ctrl.isBusy &&
      (ctrl.label === "stand" || ctrl.label === "walk")
    ) {
      const goal = this.handDrop;
      if (goal) {
        const cur = this.target;
        const moved = !this.dropAim || Math.hypot(goal.x - this.dropAim.x, goal.y - this.dropAim.y) > 0.14;
        if ((!cur && this.dropCooldown <= 0) || (cur && cur.kind === "drop" && moved)) {
          this.dropAim = { x: goal.x, y: goal.y };
          const { tx, ty } = this.approachTo(goal.x, goal.y);
          this.target = { x: tx, y: ty, kind: "drop" };
        }
      }
    }

    // ---- steering (only while the gait policy controls the body)
    if (this.sim.held || s.upDot < 0.55) {
      // held in a hand, or knocked over: let velstand stand back up without locomotion commands
      this.cancelSpin();
      ctrl.setWalkTwist(0, 0, 0);
    } else if (ctrl.label === "stand" || ctrl.label === "walk") {
      if (ctrl.emotionActive) {
        // an emotion (e.g. excited after petting) plays standing in place
        this.cancelSpin();
        ctrl.setWalkTwist(0, 0, 0);
      } else if (this.spinActive) {
        // closed-loop in-place spin: track the real integrated heading and brake into the target
        const dir = this.spinDir;
        const dyaw = wrapPi(s.yaw - this.spinLastYaw);
        this.spinLastYaw = s.yaw;
        this.spinRemain -= dir * dyaw;
        const rate = dir * (dyaw / Math.max(dt, 1e-3));
        this.spinElapsed += dt;
        const settled = Math.abs(this.spinRemain) <= SPIN_DONE_EPS && Math.abs(rate) < 0.3;
        if (settled || this.spinElapsed > 30) {
          this.cancelSpin();
          ctrl.setWalkTwist(0, 0, 0);
        } else {
          // PD heading servo. velstand tracks a commanded twist at ~45% gain and ignores tiny
          // twists (static friction), so keep a minimum drive magnitude until close to the target
          // and let the derivative term brake; overshoot is corrected by driving the other way.
          let cmd = 1.0 * this.spinRemain - 0.45 * rate;
          if (Math.abs(this.spinRemain) > SPIN_DONE_EPS) {
            const sg = Math.sign(this.spinRemain);
            cmd = sg * Math.max(Math.abs(cmd), 0.75);
          }
          cmd = clamp(cmd, -SPIN_MAX_CMD, SPIN_MAX_CMD);
          // gentle position hold: nudge back toward the starting spot while turning
          const ex = this.spinStartX - s.trunkPos[0];
          const ey = this.spinStartY - s.trunkPos[1];
          const cs = Math.cos(s.yaw), sn = Math.sin(s.yaw);
          const ef = ex * cs + ey * sn;
          const el = -ex * sn + ey * cs;
          const vx = clamp(SPIN_POS_GAIN * ef, -SPIN_POS_MAX, SPIN_POS_MAX);
          const vy = clamp(SPIN_POS_GAIN * el, -SPIN_POS_MAX, SPIN_POS_MAX);
          ctrl.setWalkTwist(vx, vy, dir * cmd);
        }
      } else if (this.target) {
        const dx = this.target.x - s.trunkPos[0];
        const dy = this.target.y - s.trunkPos[1];
        const dist = Math.hypot(dx, dy);
        const kind = this.target.kind;
        const eps = kind === "walk" ? ARRIVE_EPS : 0.04;
        // at the approach point: face the target before crouching (a sideways peck misses laterally)
        const goal = kind === "rag" ? this.rag : kind === "drop" ? (this.dropAim ?? this.handDrop) : null;
        let faceOnly = false;
        if (goal && dist < eps) {
          const ryaw = Math.atan2(goal.y - s.trunkPos[1], goal.x - s.trunkPos[0]);
          const rerr = Math.atan2(Math.sin(ryaw - s.yaw), Math.cos(ryaw - s.yaw));
          if (Math.abs(rerr) > 0.45) {
            faceOnly = true;
            ctrl.setWalkTwist(0, 0, clamp(2.4 * rerr, -MAX_TURN, MAX_TURN));
          }
        }
        if (faceOnly) {
          // turning in place until the beak points at the cloth / drop spot
        } else if (dist < eps) {
          this.target = null;
          ctrl.setWalkTwist(0, 0, 0);
          if (kind === "rag") {
            // arrived next to the rag: crouch and pick it up
            if (ctrl.requestPick()) {
              this.pickStage = "crouch";
              this.pickBest = null;
              this.sim.mouthTarget = MOUTH_OPEN;
            }
          } else if (kind === "drop") {
            // arrived at the hand spot: crouch and gently set the rag down
            if (ctrl.requestPick()) {
              this.dropStage = "crouch";
              this.sim.mouthTarget = MOUTH_OPEN;
            }
          } else {
            this.events.onArrive?.();
          }
        } else {
          const yaw = s.yaw;
          const cs = Math.cos(yaw), sn = Math.sin(yaw);
          const f = dx * cs + dy * sn;
          const l = -dx * sn + dy * cs;
          const yawErr = Math.atan2(l, f);
          const vyaw = clamp(2.4 * yawErr, -MAX_TURN, MAX_TURN);
          const align = Math.max(0, Math.cos(yawErr));
          let vx = MAX_FWD * align * clamp((dist - 0.025) / 0.14, 0.25, 1);
          if (Math.abs(yawErr) > 1.2) vx = 0; // turn in place first when the target is behind / far to the side
          // room geometry: stop before a wall / piece of furniture instead of walking through it
          let blockedHit: "wall" | "furniture" | null = null;
          if (this.blockedTest) {
            const ux = dx / dist, uy = dy / dist;
            const look = 0.15;
            blockedHit = this.blockedTest(s.trunkPos[0] + ux * look, s.trunkPos[1] + uy * look, s.floorZ);
          }
          if (blockedHit) {
            this.target = null;
            ctrl.setWalkTwist(0, 0, 0);
            if (kind === "drop") this.dropCooldown = 3.0; // don't immediately re-route into the same obstacle
            this.events.onBlocked?.(blockedHit);
          } else {
            ctrl.setWalkTwist(vx, 0, vyaw);
          }
        }
      } else {
        ctrl.setWalkTwist(0, 0, 0);
      }
    } else {
      // sit / rise / roulade / ground_pick own the body: no gait twist
      this.cancelSpin();
      ctrl.setWalkTwist(0, 0, 0);
    }

    const prevX = s.trunkPos[0];
    const prevY = s.trunkPos[1];
    this.sim.advance(dt);
    s = this.sim.getState();

    // ---- hard containment against walls / raised furniture: if an impulse (push, stumble) would
    // carry the trunk inside room geometry, hold it at its previous free spot instead of clipping through.
    if (this.blockedTest && !this.sim.held) {
      if (this.blockedTest(s.trunkPos[0], s.trunkPos[1], s.floorZ) && !this.blockedTest(prevX, prevY, s.floorZ)) {
        this.sim.setTrunkXZ(prevX, prevY);
        s = this.sim.getState();
      }
    }
    this.lastState = s;

    // ---- walked off the raised surface it was standing on: remove the collider, physics takes over
    const plat = this.sim.platform;
    if (plat && !this.sim.held) {
      if (this.supportTest) {
        if (!this.supportTest(s.trunkPos[0], s.trunkPos[1])) {
          this.sim.clearPlatform();
          this.lastState = this.sim.getState();
          s = this.lastState;
          this.events.onToast?.("哎呀，掉下去了！等它自己翻身站起来～");
        } else if (Math.hypot(s.trunkPos[0] - plat.x, s.trunkPos[1] - plat.y) > 0.22) {
          // keep the (fixed-size) mocap support patch centred under the duck while it roams a big bed / table
          this.sim.setPlatform(s.trunkPos[0], s.trunkPos[1], plat.z, plat.hx, plat.hy);
        }
      } else if (Math.abs(s.trunkPos[0] - plat.x) > plat.hx + 0.02 || Math.abs(s.trunkPos[1] - plat.y) > plat.hy + 0.02) {
        this.sim.clearPlatform();
        this.lastState = this.sim.getState();
        s = this.lastState;
        this.events.onToast?.("哎呀，掉下去了！等它自己翻身站起来～");
      }
    }

    // ---- putting the carried rag down at the receiving hand (crouch, then let go at the lowest point)
    if (this.dropStage === "crouch" && this.rag.active && this.rag.state === "carried") {
      if (ctrl.pickPhase !== null) {
        const goal = this.dropAim ?? this.handDrop;
        if (goal) {
          const tip = s.beakTip;
          const dxy = Math.hypot(tip[0] - goal.x, tip[1] - goal.y);
          const h = tip[2] - s.floorZ;
          if (h < 0.075 && dxy < 0.13) {
            this.rag.state = "onFloor";
            this.rag.x = goal.x;
            this.rag.y = goal.y;
            this.rag.z = this.handDrop ? this.handDrop.z : s.floorZ;
            this.rag.rot = (goal.x * 7.3 + goal.y * 3.1) % Math.PI;
            this.rag.autoPick = false;
            this.sim.mouthTarget = MOUTH_CLOSED;
            this.dropStage = "none";
            this.dropAim = null;
            this.dropRetries = 0;
            this.target = null;
            this.events.onToast?.("抹布放回你手边啦～");
            this.events.onRagChange?.(this.rag);
            this.events.onRagDrop?.();
          }
        }
      } else {
        // crouch window finished without reaching the surface
        this.sim.mouthTarget = MOUTH_CLOSED;
        this.dropStage = "none";
        if (this.rag.active && this.rag.state === "carried") {
          if (this.dropRetries < 2 && this.handDrop) {
            this.dropRetries++;
            this.target = null; // re-route to the (possibly moved) hand next frame
          } else {
            this.releaseRagAtFeet(s);
          }
        }
      }
    }

    // ---- pick choreography
    if (this.pickStage === "crouch") {
      if (ctrl.pickPhase !== null) {
        if (this.rag.active && this.rag.state === "onFloor") {
          const tip = s.beakTip;
          const dxy = Math.hypot(tip[0] - this.rag.x, tip[1] - this.rag.y);
          const dz = Math.abs(tip[2] - this.rag.z);
          const h = tip[2] - s.floorZ;
          if (h < 0.08) {
            // remember the lowest / closest beak point of this pick window
            const score = dxy + dz * 0.5;
            const prev = this.pickBest;
            if (!prev || score < prev.d + prev.dz * 0.5) {
              this.pickBest = { d: dxy, dz, h, tip: [tip[0], tip[1], tip[2]] };
            }
          }
          const b = this.pickBest;
          if (b && b.d < GRAB_RADIUS && b.dz < GRAB_MAX_DZ && b.h < GRAB_MAX_H) {
            this.rag.state = "carried";
            this.sim.mouthTarget = MOUTH_CLOSED + 0.06; // clamp the cloth
            this.pickStage = "none";
            this.pickBest = null;
            this.events.onToast?.("叼起来啦！");
            this.events.onRagChange?.(this.rag);
          }
        }
      } else {
        // pick window finished
        this.sim.mouthTarget = MOUTH_CLOSED;
        if (this.rag.active && this.rag.state === "onFloor") {
          // missed the rag: step the trunk by the residual (cloth - lowest beak point) and try again
          if (this.pickRetries < RAG_MAX_RETRIES && this.rag.autoPick) {
            this.pickRetries++;
            this.pickStage = "approach";
            const b = this.pickBest;
            let rdx = 0, rdy = 0, rlen = 0;
            if (b) {
              rdx = this.rag.x - b.tip[0];
              rdy = this.rag.y - b.tip[1];
              rlen = Math.hypot(rdx, rdy);
            }
            if (b && rlen > 0.012) {
              const step = Math.min(rlen * 0.9, 0.12);
              this.target = {
                x: s.trunkPos[0] + (rdx / rlen) * step,
                y: s.trunkPos[1] + (rdy / rlen) * step,
                kind: "rag"
              };
            } else {
              this.routeToRag();
            }
            this.pickBest = null;
          } else {
            this.pickStage = "none";
            this.pickBest = null;
            this.rag.autoPick = false;
          }
        } else {
          this.pickStage = "none";
          this.pickBest = null;
        }
      }
    } else if (this.rag.active && this.rag.state === "carried") {
      // rag hangs from the beak
      this.rag.x = s.beakTip[0];
      this.rag.y = s.beakTip[1];
      this.rag.z = Math.max(s.beakTip[2] - 0.006, s.floorZ + 0.003);
    }
  }
}

