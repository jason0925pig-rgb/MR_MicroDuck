import * as THREE from "three";
import type { HandSide } from "./types";

/**
 * WebXR session manager for the Microduck MR demo (PICO 4 Ultra): immersive-ar with passthrough,
 * local-floor, hit-test + hand-tracking (+ optional plane-detection when the browser offers it).
 */
export interface XrSessionManagerOptions {
  renderer: THREE.WebGLRenderer;
  button: HTMLButtonElement;
  onReady?: (supported: boolean, mode: string) => void;
  /** runs inside the button-click gesture before the XR session starts (e.g. ask for mic permission) */
  onBeforeEnter?: () => Promise<void> | void;
  onEnter?: () => void;
  onExit?: () => void;
  onError?: (message: string) => void;
}

export class XrSessionManager {
  readonly renderer: THREE.WebGLRenderer;
  session: XRSession | null = null;
  mode: XRSessionMode | "not_supported" | "initializing" = "initializing";
  hitTestSource: XRHitTestSource | null = null;
  enabledFeatures: string[] = [];
  onSelectStart: ((source: XRInputSource) => void) | null = null;
  onSelectEnd: ((source: XRInputSource) => void) | null = null;

  private readonly button: HTMLButtonElement;
  private readonly onReady?: (supported: boolean, mode: string) => void;
  private readonly onBeforeEnter?: () => Promise<void> | void;
  private readonly onEnter?: () => void;
  private readonly onExit?: () => void;
  private readonly onError?: (message: string) => void;
  private readonly enterLabel = "进入 PICO 4 Ultra MR 空间";
  private readonly exitLabel = "退出 MR 空间";
  private readonly unsupportedLabel = "桌面浏览器预览模式（头显请用 PICO 浏览器打开）";
  private busy = false;

  constructor(opts: XrSessionManagerOptions) {
    this.renderer = opts.renderer;
    this.button = opts.button;
    this.onReady = opts.onReady;
    this.onBeforeEnter = opts.onBeforeEnter;
    this.onEnter = opts.onEnter;
    this.onExit = opts.onExit;
    this.onError = opts.onError;
    this.button.addEventListener("click", () => {
      void this.toggle();
    });
    void this.init();
  }

  private async init(): Promise<void> {
    this.button.textContent = "检测 WebXR 中...";
    this.button.disabled = true;
    const xr = (navigator as Navigator & { xr?: XRSystem }).xr;
    if (!xr) {
      this.mode = "not_supported";
      this.button.textContent = this.unsupportedLabel;
      this.onReady?.(false, this.mode);
      return;
    }
    let supported: XRSessionMode | null = null;
    for (const m of ["immersive-ar", "immersive-vr"] as XRSessionMode[]) {
      try {
        if (await xr.isSessionSupported(m)) {
          supported = m;
          break;
        }
      } catch {
        // keep probing
      }
    }
    if (!supported) {
      this.mode = "not_supported";
      this.button.textContent = this.unsupportedLabel;
      this.onReady?.(false, this.mode);
      return;
    }
    this.mode = supported;
    this.renderer.xr.enabled = true;
    this.renderer.xr.setReferenceSpaceType("local-floor");
    this.renderer.xr.setFramebufferScaleFactor(0.85);
    this.button.disabled = false;
    this.button.textContent = supported === "immersive-ar" ? this.enterLabel : "进入 PICO VR 空间";
    this.onReady?.(true, this.mode);
  }

  private async requestSessionWith(mode: XRSessionMode, optional: string[]): Promise<XRSession> {
    const init: XRSessionInit = {
      requiredFeatures: ["local-floor"],
      optionalFeatures: optional
    };
    return navigator.xr!.requestSession(mode, init);
  }

  async toggle(): Promise<void> {
    if (this.busy) return;
    if (this.session) {
      await this.session.end();
      return;
    }
    if (this.mode === "initializing" || this.mode === "not_supported") return;
    this.busy = true;
    try {
      if (this.onBeforeEnter) {
        try {
          await this.onBeforeEnter();
        } catch (e) {
          console.warn("onBeforeEnter failed", e);
        }
      }
      let session: XRSession;
      try {
        session = await this.requestSessionWith(this.mode, ["hit-test", "hand-tracking", "plane-detection"]);
      } catch {
        // unknown optional features are usually ignored, but if a browser rejects them retry plain
        session = await this.requestSessionWith(this.mode, ["hit-test", "hand-tracking"]);
      }
      this.session = session;
      try {
        this.enabledFeatures = Array.from((session as XRSession & { enabledFeatures?: string[] }).enabledFeatures ?? []);
      } catch {
        this.enabledFeatures = [];
      }
      this.button.textContent = this.exitLabel;

      const onEnded = (): void => {
        session.removeEventListener("end", onEnded);
        session.removeEventListener("visibilitychange", onVisibility);
        session.removeEventListener("selectstart", onSelectStart);
        session.removeEventListener("selectend", onSelectEnd);
        try {
          this.hitTestSource?.cancel();
        } catch {
          // ignore
        }
        this.hitTestSource = null;
        this.session = null;
        this.button.textContent = this.mode === "immersive-ar" ? this.enterLabel : "进入 PICO VR 空间";
        this.onExit?.();
      };
      let lastVisibility = session.visibilityState;
      const onVisibility = (): void => {
        if (session.visibilityState === "visible-blurred" && lastVisibility === "visible") {
          void session.end();
        }
        lastVisibility = session.visibilityState;
      };
      const onSelectStart = (ev: Event): void => {
        const src = (ev as XRInputSourceEvent).inputSource;
        if (src) this.onSelectStart?.(src);
      };
      const onSelectEnd = (ev: Event): void => {
        const src = (ev as XRInputSourceEvent).inputSource;
        if (src) this.onSelectEnd?.(src);
      };
      session.addEventListener("end", onEnded);
      session.addEventListener("visibilitychange", onVisibility);
      session.addEventListener("selectstart", onSelectStart);
      session.addEventListener("selectend", onSelectEnd);

      await this.renderer.xr.setSession(session);

      // hit-test lets the reticle sit on the real floor even if local-floor differs
      try {
        const withHitTest = session as XRSession & {
          requestHitTestSource?: (opts: { space: XRReferenceSpace }) => Promise<XRHitTestSource>;
        };
        if (typeof withHitTest.requestHitTestSource === "function") {
          const viewer = await session.requestReferenceSpace("viewer");
          this.hitTestSource = (await withHitTest.requestHitTestSource({ space: viewer })) ?? null;
        }
      } catch (e) {
        console.warn("hit-test unavailable:", e);
        this.hitTestSource = null;
      }

      this.onEnter?.();
    } catch (error) {
      const msg = error instanceof Error ? error.message : String(error);
      console.error("requestSession failed", error);
      this.onError?.(msg);
    } finally {
      this.busy = false;
    }
  }

  /** Latest surface point hit by the head-gaze ray from the viewer-based hit-test source. */
  readHitTest(frame: XRFrame | null): THREE.Vector3 | null {
    if (!frame || !this.hitTestSource) return null;
    const refSpace = this.renderer.xr.getReferenceSpace();
    if (!refSpace) return null;
    try {
      const results = frame.getHitTestResults(this.hitTestSource);
      if (!results.length) return null;
      const pose = results[0].getPose(refSpace);
      if (!pose) return null;
      const p = pose.transform.position;
      return new THREE.Vector3(p.x, p.y, p.z);
    } catch {
      return null;
    }
  }
}

// ---------------------------------------------------------------------------- hand input

/** every WebXR hand joint, in skeleton order */
export const HAND_JOINT_NAMES: XRHandJoint[] = [
  "wrist",
  "thumb-metacarpal",
  "thumb-phalanx-proximal",
  "thumb-phalanx-distal",
  "thumb-tip",
  "index-finger-metacarpal",
  "index-finger-phalanx-proximal",
  "index-finger-phalanx-intermediate",
  "index-finger-phalanx-distal",
  "index-finger-tip",
  "middle-finger-metacarpal",
  "middle-finger-phalanx-proximal",
  "middle-finger-phalanx-intermediate",
  "middle-finger-phalanx-distal",
  "middle-finger-tip",
  "ring-finger-metacarpal",
  "ring-finger-phalanx-proximal",
  "ring-finger-phalanx-intermediate",
  "ring-finger-phalanx-distal",
  "ring-finger-tip",
  "pinky-finger-metacarpal",
  "pinky-finger-phalanx-proximal",
  "pinky-finger-phalanx-intermediate",
  "pinky-finger-phalanx-distal",
  "pinky-finger-tip"
];

/** bones for drawing the virtual hand (parent -> child) */
export const HAND_BONES: [XRHandJoint, XRHandJoint][] = [
  ["wrist", "thumb-metacarpal"],
  ["thumb-metacarpal", "thumb-phalanx-proximal"],
  ["thumb-phalanx-proximal", "thumb-phalanx-distal"],
  ["thumb-phalanx-distal", "thumb-tip"],
  ["wrist", "index-finger-metacarpal"],
  ["index-finger-metacarpal", "index-finger-phalanx-proximal"],
  ["index-finger-phalanx-proximal", "index-finger-phalanx-intermediate"],
  ["index-finger-phalanx-intermediate", "index-finger-phalanx-distal"],
  ["index-finger-phalanx-distal", "index-finger-tip"],
  ["wrist", "middle-finger-metacarpal"],
  ["middle-finger-metacarpal", "middle-finger-phalanx-proximal"],
  ["middle-finger-phalanx-proximal", "middle-finger-phalanx-intermediate"],
  ["middle-finger-phalanx-intermediate", "middle-finger-phalanx-distal"],
  ["middle-finger-phalanx-distal", "middle-finger-tip"],
  ["wrist", "ring-finger-metacarpal"],
  ["ring-finger-metacarpal", "ring-finger-phalanx-proximal"],
  ["ring-finger-phalanx-proximal", "ring-finger-phalanx-intermediate"],
  ["ring-finger-phalanx-intermediate", "ring-finger-phalanx-distal"],
  ["ring-finger-phalanx-distal", "ring-finger-tip"],
  ["wrist", "pinky-finger-metacarpal"],
  ["pinky-finger-metacarpal", "pinky-finger-phalanx-proximal"],
  ["pinky-finger-phalanx-proximal", "pinky-finger-phalanx-intermediate"],
  ["pinky-finger-phalanx-intermediate", "pinky-finger-phalanx-distal"],
  ["pinky-finger-phalanx-distal", "pinky-finger-tip"]
];

// Tunables matched to the user's habits measured in Walk Into Memory (web/src/xrInput.ts):
//  - right hand: quick light tap, fingers reopen only to ~3.5-4.5 cm
//  - left hand: slower pinch, reopens to ~6.3-7.0 cm, double pinch gap ~0.25 s
const PINCH_DOWN_DIST = 0.036;
const PINCH_UP_DIST = 0.06;
const PINCH_REARM_DIST = 0.04;
const PINCH_HOLD_SEC = 0.025;
const CONTACT_MERGE_MS = 150;
const SELECT_DOWN_TIMEOUT_MS = 1600;
/** per-side single/double disambiguation timing */
const RIGHT_SINGLE_DELAY_MS = 0; // walk / grab reacts immediately; a 2nd tap inside the window upgrades to rag
const RIGHT_DOUBLE_WINDOW_MS = 650;
const LEFT_SINGLE_DELAY_MS = 420; // wait for a possible 2nd pinch (roulade) before firing sit/stand
const LEFT_DOUBLE_WINDOW_MS = 420;

export type JointMap = Map<string, THREE.Vector3>;

export interface SideState {
  kind: "hand" | "controller" | null;
  valid: boolean;
  pinching: boolean;
  open: boolean;
  pinchPos: THREE.Vector3;
  palmPos: THREE.Vector3;
  palmSpeed: number;
  rayOrigin: THREE.Vector3;
  rayDirection: THREE.Vector3;
  /** all 25 hand joints in world space (fresh vectors each frame; null for controllers) */
  joints: JointMap | null;
}

export interface ContactEvent {
  side: HandSide;
  source: "hand" | "controller";
  /** stable ray snapshot taken at the moment of the pinch (origin = pinch point, dir = palm/middle-finger axis) */
  origin: THREE.Vector3;
  direction: THREE.Vector3;
  pinchPos: THREE.Vector3;
  timeMs: number;
}

function makeSideState(): SideState {
  return {
    kind: null,
    valid: false,
    pinching: false,
    open: false,
    pinchPos: new THREE.Vector3(),
    palmPos: new THREE.Vector3(),
    palmSpeed: 0,
    rayOrigin: new THREE.Vector3(),
    rayDirection: new THREE.Vector3(0, 0, -1),
    joints: null
  };
}

interface PendingSingle {
  t: number;
  snap: ContactEvent;
  singleFired: boolean;
}

/**
 * Reads PICO hand joints + select events. Produces:
 *  - a stable pointing ray (palm / middle-finger axis, never the index finger that curls during a pinch)
 *  - pinch down/up (continuous, for grabbing)
 *  - single & double pinch "contact" events with the user's left/right timing habits
 *  - full joint positions for the virtual hand model and hand-vs-duck contact tests
 */
export class XrInput {
  readonly left: SideState = makeSideState();
  readonly right: SideState = makeSideState();

  onSingle: ((e: ContactEvent) => void) | null = null;
  onDouble: ((e: ContactEvent) => void) | null = null;
  onPinchEnd: ((side: HandSide, source: "hand" | "controller") => void) | null = null;
  /** debug: every raw contact pulse before single/double classification */
  onContact: ((e: ContactEvent) => void) | null = null;

  private readonly renderer: THREE.WebGLRenderer;
  private readonly camera: THREE.Camera;
  private readonly sourceSide = new WeakMap<XRInputSource, HandSide>();
  private readonly holdTimer: Record<HandSide, number> = { left: 0, right: 0 };
  private readonly looseTimer: Record<HandSide, number> = { left: 0, right: 0 };
  private readonly lastPalm = { left: new THREE.Vector3(), right: new THREE.Vector3() };
  private hasPalm = { left: false, right: false };
  private prevValid = { left: false, right: false };
  private readonly distClosed = { left: false, right: false };
  private readonly selectDown = { left: false, right: false };
  private readonly selectDownAt = { left: 0, right: 0 };
  private readonly selectForceRelease = { left: false, right: false };
  /** once a hand's XR select events are seen they are the authoritative contact signal (right hand reopens to only ~4 cm) */
  private readonly selectSeen = { left: false, right: false };
  private readonly lastContactMs = { left: -1e9, right: -1e9 };
  private readonly pending: Record<HandSide, PendingSingle | null> = { left: null, right: null };
  private controllersReady = false;

  constructor(renderer: THREE.WebGLRenderer, camera: THREE.Camera) {
    this.renderer = renderer;
    this.camera = camera;
  }

  /** Adds the two controller objects to the scene; selection is received through session select events. */
  bindControllers(sceneRoot: THREE.Object3D): void {
    if (this.controllersReady) return;
    this.controllersReady = true;
    for (let i = 0; i < 2; i++) {
      sceneRoot.add(this.renderer.xr.getController(i));
    }
  }

  private resolveSide(source: XRInputSource): HandSide {
    if (source.handedness === "left") return "left";
    if (source.handedness === "right") return "right";
    return this.sourceSide.get(source) ?? "right";
  }

  handleSelectStart(source: XRInputSource): void {
    const side = this.resolveSide(source);
    this.selectDown[side] = true;
    this.selectDownAt[side] = performance.now();
    this.selectForceRelease[side] = false;
    const st = side === "left" ? this.left : this.right;
    const isHand = !!source.hand;
    if (isHand) this.selectSeen[side] = true;
    if (!isHand) {
      // controller: treat trigger press as the pinch state as well
      st.pinching = true;
    }
    this.emitContact(side, isHand ? "hand" : "controller");
  }

  handleSelectEnd(source: XRInputSource): void {
    const side = this.resolveSide(source);
    this.selectDown[side] = false;
    const st = side === "left" ? this.left : this.right;
    if (source.hand) {
      // right-hand pinches release only to ~4 cm, below PINCH_UP_DIST: trust the XR selectend
      if (st.pinching) this.selectForceRelease[side] = true;
    } else if (st.pinching) {
      this.endPinch(side, "controller");
    }
  }

  reset(): void {
    for (const side of ["left", "right"] as HandSide[]) {
      const st = side === "left" ? this.left : this.right;
      st.valid = false;
      st.pinching = false;
      st.kind = null;
      st.joints = null;
      this.holdTimer[side] = 0;
      this.looseTimer[side] = 0;
      this.hasPalm[side] = false;
      this.prevValid[side] = false;
      this.distClosed[side] = false;
      this.selectDown[side] = false;
      this.selectForceRelease[side] = false;
      this.selectSeen[side] = false;
      this.pending[side] = null;
      this.lastContactMs[side] = -1e9;
    }
  }

  private startPinch(side: HandSide, source: "hand" | "controller"): void {
    const st = side === "left" ? this.left : this.right;
    if (st.pinching) return;
    st.pinching = true;
    void source;
  }

  private endPinch(side: HandSide, source: "hand" | "controller"): void {
    const st = side === "left" ? this.left : this.right;
    this.looseTimer[side] = 0;
    this.holdTimer[side] = 0;
    if (!st.pinching) return;
    st.pinching = false;
    this.onPinchEnd?.(side, source);
  }

  private emitContact(side: HandSide, source: "hand" | "controller"): void {
    const now = performance.now();
    if (now - this.lastContactMs[side] < CONTACT_MERGE_MS) return;
    this.lastContactMs[side] = now;
    const st = side === "left" ? this.left : this.right;
    const snap: ContactEvent = {
      side,
      source,
      origin: st.rayOrigin.clone(),
      direction: st.rayDirection.clone(),
      pinchPos: st.pinchPos.clone(),
      timeMs: now
    };
    this.onContact?.(snap);

    const doubleWindow = side === "right" ? RIGHT_DOUBLE_WINDOW_MS : LEFT_DOUBLE_WINDOW_MS;
    const singleDelay = side === "right" ? RIGHT_SINGLE_DELAY_MS : LEFT_SINGLE_DELAY_MS;
    const pend = this.pending[side];
    if (pend && now - pend.t <= doubleWindow) {
      this.pending[side] = null;
      this.onDouble?.(snap);
      return;
    }
    this.pending[side] = { t: now, snap, singleFired: singleDelay <= 0 };
    if (singleDelay <= 0) this.onSingle?.(snap);
  }

  /** call once per XR frame */
  update(frame: XRFrame | null, dt: number): void {
    const now = performance.now();
    // ---- delayed singles (left hand) + pending expiry
    for (const side of ["left", "right"] as HandSide[]) {
      const p = this.pending[side];
      if (!p) continue;
      const singleDelay = side === "right" ? RIGHT_SINGLE_DELAY_MS : LEFT_SINGLE_DELAY_MS;
      const doubleWindow = side === "right" ? RIGHT_DOUBLE_WINDOW_MS : LEFT_DOUBLE_WINDOW_MS;
      if (!p.singleFired && now - p.t >= singleDelay) {
        p.singleFired = true;
        this.onSingle?.(p.snap);
      }
      if (now - p.t > Math.max(doubleWindow, singleDelay) + 50) this.pending[side] = null;
    }

    this.prevValid.left = this.left.valid;
    this.prevValid.right = this.right.valid;
    this.left.valid = false;
    this.right.valid = false;
    this.left.kind = null;
    this.right.kind = null;
    this.left.open = false;
    this.right.open = false;
    this.left.joints = null;
    this.right.joints = null;

    const session = this.renderer.xr.getSession();
    const refSpace = this.renderer.xr.getReferenceSpace();
    if (!frame || !session || !refSpace) {
      for (const side of ["left", "right"] as HandSide[]) {
        const st = side === "left" ? this.left : this.right;
        if (st.pinching) this.endPinch(side, st.kind ?? "hand");
        this.hasPalm[side] = false;
      }
      return;
    }

    const sources = session.inputSources;
    // ---- controllers (non-hand sources)
    for (let i = 0; i < sources.length; i++) {
      const src = sources[i] as XRInputSource & { hand?: XRHand | null };
      if (src.hand) continue;
      const ctrl = this.renderer.xr.getController(i);
      const side = this.resolveSide(src);
      this.sourceSide.set(src, side);
      const st = side === "left" ? this.left : this.right;
      const origin = ctrl.getWorldPosition(new THREE.Vector3());
      const quat = ctrl.getWorldQuaternion(new THREE.Quaternion());
      st.kind = "controller";
      st.valid = true;
      st.rayOrigin.copy(origin);
      st.rayDirection.set(0, 0, -1).applyQuaternion(quat).normalize();
      st.pinchPos.copy(origin);
      st.palmPos.copy(origin);
    }

    // ---- hands
    const cands: { source: XRInputSource; joints: JointMap; lateral: number }[] = [];
    const camPos = this.camera.getWorldPosition(new THREE.Vector3());
    const camQuat = this.camera.getWorldQuaternion(new THREE.Quaternion());
    const camRight = new THREE.Vector3(1, 0, 0).applyQuaternion(camQuat);
    camRight.y = 0;
    if (camRight.lengthSq() < 1e-6) camRight.set(1, 0, 0);
    camRight.normalize();
    const tmp = new THREE.Vector3();

    const getJointPose = typeof frame.getJointPose === "function" ? frame.getJointPose.bind(frame) : null;
    if (getJointPose) {
      for (const src of sources) {
        const s = src as XRInputSource & { hand?: XRHand | null };
        if (!s.hand) continue;
        const map: JointMap = new Map();
        for (const name of HAND_JOINT_NAMES) {
          const space = s.hand.get(name);
          if (!space) continue;
          const pose = getJointPose(space, refSpace);
          if (!pose) continue;
          const p = pose.transform.position;
          map.set(name, new THREE.Vector3(p.x, p.y, p.z));
        }
        const wrist = map.get("wrist");
        const thumbTip = map.get("thumb-tip");
        const indexTip = map.get("index-finger-tip");
        if (!wrist || !thumbTip || !indexTip) continue;
        const lateral = tmp.copy(wrist).sub(camPos).dot(camRight);
        cands.push({ source: s, joints: map, lateral });
      }
    }

    type Resolved = { side: HandSide; source: XRInputSource; joints: JointMap };
    const resolved: Resolved[] = [];
    if (cands.length >= 2) {
      const sorted = [...cands].sort((a, b) => a.lateral - b.lateral);
      resolved.push({ side: "left", source: sorted[0].source, joints: sorted[0].joints });
      resolved.push({ side: "right", source: sorted[sorted.length - 1].source, joints: sorted[sorted.length - 1].joints });
    } else if (cands.length === 1) {
      const c = cands[0];
      let side: HandSide | null =
        c.source.handedness === "left" || c.source.handedness === "right" ? (c.source.handedness as HandSide) : null;
      if (!side) side = this.sourceSide.get(c.source) ?? (c.lateral >= 0 ? "right" : "left");
      resolved.push({ side, source: c.source, joints: c.joints });
    }

    for (const { side, source, joints } of resolved) {
      this.sourceSide.set(source, side);
      const st = side === "left" ? this.left : this.right;
      const wrist = joints.get("wrist")!;
      const thumbTip = joints.get("thumb-tip")!;
      const indexTip = joints.get("index-finger-tip")!;
      const middleProx = joints.get("middle-finger-phalanx-proximal");
      const middleMeta = joints.get("middle-finger-metacarpal");
      const middleTip = joints.get("middle-finger-tip");
      const indexMeta = joints.get("index-finger-metacarpal");
      const ringTip = joints.get("ring-finger-tip");
      const pinkyTip = joints.get("pinky-finger-tip");

      const wasValid = st.kind === "hand" && this.prevValid[side];
      st.kind = "hand";
      st.valid = true;
      st.joints = joints;

      // ---- palm centre & forward axis (independent of the index finger curl)
      const palm = new THREE.Vector3();
      if (middleProx) palm.copy(wrist).lerp(middleProx, 0.58);
      else if (middleMeta) palm.copy(wrist).lerp(middleMeta, 0.6);
      else palm.copy(wrist).lerp(thumbTip, 0.5);

      const palmAxis = new THREE.Vector3();
      if (middleProx) palmAxis.copy(middleProx).sub(wrist);
      else if (middleMeta) palmAxis.copy(middleMeta).sub(wrist);
      else if (indexMeta) palmAxis.copy(indexMeta).sub(wrist);
      else palmAxis.copy(indexTip).sub(wrist);
      if (palmAxis.lengthSq() < 1e-8) palmAxis.set(0, 0, -1);
      palmAxis.normalize();

      const dir = new THREE.Vector3();
      const wristToMiddleTip = middleTip ? tmp.copy(middleTip).sub(wrist).clone() : null;
      if (wristToMiddleTip && wristToMiddleTip.length() > 0.072) {
        // middle finger is extended: blend palm axis with wrist->middle-tip (still immune to index curling)
        dir.copy(palmAxis).multiplyScalar(0.35).addScaledVector(wristToMiddleTip.normalize(), 0.65).normalize();
      } else {
        dir.copy(palmAxis);
      }

      // smoothed pinch point & ray direction
      const pinchMid = new THREE.Vector3().addVectors(thumbTip, indexTip).multiplyScalar(0.5);
      if (!wasValid) {
        st.pinchPos.copy(pinchMid);
        st.rayDirection.copy(dir);
      } else {
        const kPos = 1 - Math.exp(-dt / 0.035);
        const kDir = 1 - Math.exp(-dt / 0.055);
        st.pinchPos.lerp(pinchMid, kPos);
        st.rayDirection.lerp(dir, kDir);
        if (st.rayDirection.lengthSq() < 1e-8) st.rayDirection.copy(dir);
        st.rayDirection.normalize();
      }
      st.rayOrigin.copy(st.pinchPos);
      st.palmPos.copy(palm);

      // palm speed (smoothed)
      if (this.hasPalm[side]) {
        const inst = palm.distanceTo(this.lastPalm[side]) / Math.max(dt, 1e-3);
        st.palmSpeed += (inst - st.palmSpeed) * Math.min(1, dt * 12);
      } else {
        st.palmSpeed = 0;
      }
      this.lastPalm[side].copy(palm);
      this.hasPalm[side] = true;

      // open hand: fingers spread far from the palm
      const pinchDist = thumbTip.distanceTo(indexTip);
      if (middleTip && ringTip && pinkyTip) {
        const spread =
          (indexTip.distanceTo(palm) + middleTip.distanceTo(palm) + ringTip.distanceTo(palm) + pinkyTip.distanceTo(palm)) / 4;
        st.open = pinchDist > PINCH_UP_DIST && spread > 0.068;
      }

      // ---- raw contact pulse from joints (merged with XR selectstart by time)
      if (pinchDist < PINCH_DOWN_DIST) {
        if (!this.distClosed[side]) {
          this.distClosed[side] = true;
          // XR select events are authoritative when the browser sends them (merged by time otherwise)
          if (!this.selectSeen[side]) this.emitContact(side, "hand");
        }
      } else if (pinchDist > PINCH_REARM_DIST) {
        this.distClosed[side] = false;
      }

      // ---- continuous pinch state (grab / hold), driven by both joints and select events
      if (this.selectDown[side] && now - this.selectDownAt[side] > SELECT_DOWN_TIMEOUT_MS) {
        this.selectDown[side] = false;
      }
      if (!st.pinching) {
        if (this.selectDown[side] || pinchDist < PINCH_DOWN_DIST) {
          this.holdTimer[side] += dt;
          if (this.selectDown[side] || this.holdTimer[side] >= PINCH_HOLD_SEC) {
            this.looseTimer[side] = 0;
            this.startPinch(side, "hand");
          }
        } else {
          this.holdTimer[side] = 0;
        }
      } else if (this.selectForceRelease[side]) {
        this.selectForceRelease[side] = false;
        this.endPinch(side, "hand");
      } else if (pinchDist > PINCH_UP_DIST) {
        this.looseTimer[side] += dt;
        if (this.looseTimer[side] > 0.05) this.endPinch(side, "hand");
      } else {
        this.looseTimer[side] = 0;
      }
    }

    // hands that were valid last frame but are gone now
    for (const side of ["left", "right"] as HandSide[]) {
      const st = side === "left" ? this.left : this.right;
      if (this.prevValid[side] && !st.valid) {
        if (st.pinching) this.endPinch(side, "hand");
        this.hasPalm[side] = false;
      }
      // controller selected without select events reaching a hand branch
      if (st.kind === "controller" && !this.selectDown[side] && st.pinching) {
        this.endPinch(side, "controller");
      }
    }
  }
}