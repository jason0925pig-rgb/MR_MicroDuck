import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { MicroduckSim } from "./mujocoDuck";
import { DuckController, type EmotionClip, type GaitLabel } from "./controller";
import { DuckBrain } from "./brain";
import { DuckView, simToThree } from "./duckView";
import { RagView, PlatformView } from "./props";
import { FloorRing, ContactShadow, Beam, Toast } from "./effects";
import { XrSessionManager, XrInput, type ContactEvent } from "./xr";
import { QuackAudio } from "./audio";
import { VirtualHands } from "./hands";
import { RoomModel, containsXZ, polyArea, type RoomSurface } from "./room";
import { RoomView } from "./roomView";
import { alignBakedToLiveDetailed, loadBakedRoom, rotateY, type BakedRoomData, type AlignDiag } from "./roomAlign";
import { VoiceRecognizer, matchCommand, type VoiceCommand, type VoiceStatus } from "./voice";
import type { MicroduckMeta, HandSide } from "./types";

const ASSET_ROOT = "/models/microduck/";
const MODEL_URL = `${ASSET_ROOT}microduck.glb`;
const META_URL = `${ASSET_ROOT}microduck.meta.json`;
const FILES_URL = `${ASSET_ROOT}files.json`;
const ROOM_URL = `${ASSET_ROOT}room/room.json`;
const EMOTION_URL = `${ASSET_ROOT}emotions/excited.json`;
const EMOTION_WAV_URL = `${ASSET_ROOT}emotions/excited.wav`;
const EMOTION_YES_URL = `${ASSET_ROOT}emotions/yes.json`;
const EMOTION_YES_WAV_URL = `${ASSET_ROOT}emotions/yes.wav`;
/** bump when policy bins / manifest change so the PICO browser does not reuse stale cached copies */
const POLICY_ASSET_VER = "20261220b";

interface CamPreset {
  pos: [number, number, number];
  target: [number, number, number];
}
const CAM_PRESETS: Record<string, CamPreset> = {
  default: { pos: [0.62, 0.42, 0.86], target: [0, 0.125, 0] },
  front: { pos: [0.08, 0.24, 0.66], target: [0, 0.135, 0] },
  side: { pos: [0.78, 0.22, 0.06], target: [0, 0.135, 0] },
  left: { pos: [-0.72, 0.25, 0.36], target: [0, 0.135, 0] },
  back: { pos: [-0.35, 0.3, -0.72], target: [0, 0.135, 0] },
  top: { pos: [0.25, 0.75, 0.55], target: [0, 0.12, 0] },
  wide: { pos: [1.15, 0.62, 1.55], target: [0, 0.16, 0] }
};
const DESKTOP_YAW = 0.62; // faces the default camera (sim yaw; sim +X = three +Z)
/** open-floor start spot of the captured room once centred on its floor centroid (sim x, sim y, yaw) */
const DESKTOP_BAKED_START: [number, number, number] = [-0.4, 0.35, 0.39];
const DESKTOP_GRAB_HEIGHT = 0.34;
/** palm speed below this (m/s) counts as a gentle petting stroke; faster = push */
const PET_SPEED_MAX = 0.55;

const LABEL_CN: Record<GaitLabel, string> = {
  stand: "站立待机",
  walk: "RL 策略走路中",
  sit: "坐下",
  rise: "站起来",
  roulade: "前滚翻",
  ground_pick: "低头叼抹布",
  polite_bow: "礼貌鞠躬",
  happy_hop: "开心跳两下",
  flamingo: "金鸡独立"
};

function clamp(v: number, a: number, b: number): number {
  return v < a ? a : v > b ? b : v;
}

function rayPlaneY(origin: THREE.Vector3, dir: THREE.Vector3, y: number, minT = 0.06, maxT = 8): THREE.Vector3 | null {
  if (Math.abs(dir.y) < 1e-5) return null;
  const t = (y - origin.y) / dir.y;
  if (t < minT || t > maxT) return null;
  return new THREE.Vector3().copy(dir).multiplyScalar(t).add(origin);
}

interface SurfaceHit {
  /** three.js world point lying on the surface (p.y = surface height) */
  p: THREE.Vector3;
  onPlatform: boolean;
  /** detected room surface (WebXR plane detection) when the hit landed on scanned furniture */
  surface?: RoomSurface | null;
}

/** raised surface the duck is currently standing on (three.js XZ polygon + height) */
interface SupportInfo {
  y: number;
  label: string;
  /** world XZ polygon, interleaved (three x, z) */
  poly: number[];
  /** link to the detected room surface (null for hit-test / debug square patches) */
  surface: RoomSurface | null;
}

function labelCn(label: string): string {
  switch (label) {
    case "bed":
      return "床";
    case "table":
    case "desk":
      return "桌子";
    case "couch":
    case "sofa":
      return "沙发";
    case "chair":
      return "椅子";
    case "cabinet":
      return "柜子";
    case "surface":
      return "台面";
    default:
      return "家具";
  }
}

function squarePoly(cx: number, cz: number, half: number): number[] {
  return [cx - half, cz - half, cx + half, cz - half, cx + half, cz + half, cx - half, cz + half];
}

interface DebugInfo {
  ready: boolean;
  placed: boolean;
  xrSupported: boolean | null;
  xrMode: string;
  presenting: boolean;
  framesInXr: number;
  hasHitTest: boolean;
  hitTest: number[] | null;
  enabledFeatures: string[];
  hand: { left: unknown; right: unknown };
  fps: number;
  events: string[];
  errors: string[];
  room?: unknown;
  support?: unknown;
  baked?: unknown;
  happy?: number;
}

async function bootstrap(): Promise<void> {
  // Same Chromium 125 / PICO Browser workaround as the main Walk Into Memory app:
  // force three's WebXRManager onto XRWebGLLayer instead of XRProjectionLayer.
  try {
    if (typeof XRWebGLBinding !== "undefined" && "createProjectionLayer" in XRWebGLBinding.prototype) {
      delete (XRWebGLBinding.prototype as unknown as Record<string, unknown>).createProjectionLayer;
    }
  } catch {
    // non-configurable in strict environments — continue
  }

  const debug: DebugInfo = {
    ready: false,
    placed: false,
    xrSupported: null,
    xrMode: "initializing",
    presenting: false,
    framesInXr: 0,
    hasHitTest: false,
    hitTest: null,
    enabledFeatures: [],
    hand: { left: null, right: null },
    fps: 0,
    events: [],
    errors: []
  };
  (window as unknown as { __duckDebug?: DebugInfo }).__duckDebug = debug;
  const logEvent = (msg: string): void => {
    debug.events.push(`${(performance.now() / 1000).toFixed(2)} ${msg}`);
    if (debug.events.length > 80) debug.events.shift();
  };
  window.addEventListener("error", (ev) => {
    debug.errors.push(`error: ${ev.message}`);
  });
  window.addEventListener("unhandledrejection", (ev) => {
    debug.errors.push(`rejection: ${String(ev.reason)}`);
  });

  // ------------------------------------------------------------------ DOM
  const hud = document.getElementById("hud")!;
  const statusEl = document.getElementById("status-line")!;
  const xrBtn = document.getElementById("xr-enter-btn") as HTMLButtonElement;
  const pushBtn = document.getElementById("btn-push") as HTMLButtonElement;
  const ragBtn = document.getElementById("btn-rag") as HTMLButtonElement;
  const sitBtn = document.getElementById("btn-sit") as HTMLButtonElement;
  const rollBtn = document.getElementById("btn-roll") as HTMLButtonElement;
  const resetBtn = document.getElementById("btn-reset") as HTMLButtonElement;
  const voiceBtn = document.getElementById("btn-voice") as HTMLButtonElement | null;
  const voiceLine = document.getElementById("voice-line");
  const setStatus = (text: string): void => {
    statusEl.textContent = text;
  };

  // ------------------------------------------------------------------ renderer / scene
  const renderer = new THREE.WebGLRenderer({ antialias: false, alpha: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.domElement.id = "duck-canvas";
  document.getElementById("app")!.appendChild(renderer.domElement);
  const canvas = renderer.domElement;

  const scene = new THREE.Scene();
  scene.environment = buildEnvironment(renderer);

  const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.02, 60);
  camera.position.set(...CAM_PRESETS.default.pos);
  camera.lookAt(...CAM_PRESETS.default.target);

  const controls = new OrbitControls(camera, canvas);
  controls.target.set(...CAM_PRESETS.default.target);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.enablePan = false;
  controls.minDistance = 0.22;
  controls.maxDistance = 3.6;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.update();

  // lighting — soft studio-like so the official cream/yellow shell reads well over passthrough
  const hemi = new THREE.HemisphereLight(0xf1f7ff, 0x2b3444, 1.4);
  scene.add(hemi);
  const key = new THREE.DirectionalLight(0xffffff, 2.2);
  key.position.set(1.4, 2.6, 1.8);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xa5c8ff, 0.65);
  fill.position.set(-1.8, 1.2, -1.2);
  scene.add(fill);
  const rim = new THREE.DirectionalLight(0xffd9a0, 0.6);
  rim.position.set(-0.5, 0.8, 2.2);
  scene.add(rim);

  // desktop-only floor
  const groundGroup = new THREE.Group();
  const groundMat = new THREE.MeshStandardMaterial({ color: 0x0e1729, roughness: 0.95, metalness: 0.0 });
  const ground = new THREE.Mesh(new THREE.CircleGeometry(3.2, 64), groundMat);
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = 0;
  groundGroup.add(ground);
  const grid = new THREE.GridHelper(6.4, 64, 0x2a3b57, 0x18243a);
  grid.position.y = 0.001;
  (grid.material as THREE.Material).transparent = true;
  (grid.material as THREE.Material).opacity = 0.55;
  groundGroup.add(grid);
  scene.add(groundGroup);

  // ------------------------------------------------------------------ effects / props (created before assets so toasts work during loading)
  const reticle = new FloorRing(scene, 0x7dd3fc, 0.066, 0.084);
  const targetRing = new FloorRing(scene, 0xffb347, 0.052, 0.076);
  const shadow = new ContactShadow(scene);
  const beamR = new Beam(scene, 0x93c5fd);
  const beamL = new Beam(scene, 0x67e8f9);
  const toast = new Toast(scene);
  const ragView = new RagView(scene);
  const platformView = new PlatformView(scene);
  const virtualHands = new VirtualHands(scene);
  const room = new RoomModel();
  const roomView = new RoomView(scene);

  // ---- baked room layout exported from the PICO 4 Ultra room calibration (SceneAnchorData.json)
  const bakedEnabled = new URLSearchParams(location.search).get("baked") !== "0";
  let bakedRoom: BakedRoomData | null = null;
  if (bakedEnabled) {
    try {
      const loaded = await loadBakedRoom(ROOM_URL);
      if (loaded) {
        bakedRoom = loaded;
        logEvent(
          `baked room loaded: furniture=${loaded.furniture.length} fixtures=${loaded.fixtures.length} walls=${loaded.walls.length}`
        );
      }
    } catch (err) {
      console.warn("baked room load failed", err);
      debug.errors.push(`room: ${String(err)}`);
    }
  }

  /**
   * Desktop / idle view: show the baked room centred on its floor centroid (yaw 0, floor y = 0).
   * In XR the same layout is registered to the live local-floor frame via alignBakedToLive().
   */
  function applyDesktopRoom(): boolean {
    if (!bakedRoom) return false;
    const c = bakedRoom.floorCentroid;
    room.setBakedRoom(bakedRoom, { yaw: 0, tx: -c[0], tz: -c[1], dy: 0 });
    roomView.update(room);
    debug.room = room.summary();
    return true;
  }
  applyDesktopRoom();

  // ------------------------------------------------------------------ load assets
  let meta: MicroduckMeta;
  let gltfScene: THREE.Object3D;
  let sim: MicroduckSim;
  let controller: DuckController;
  let brain: DuckBrain;
  let duckView: DuckView;
  const audio = new QuackAudio();
  let happyUntil = -10;
  let lastQuackAt = -10;
  let lastPetLogAt = -10;
  let lastPetReactAt = -10;
  let petCount = 0;
  let excitedClip: EmotionClip | null = null;
  let yesClip: EmotionClip | null = null;
  const voice = new VoiceRecognizer({
    onCommand: (cmd, text) => handleVoiceCommand(cmd, text),
    onText: (text) => logEvent(`voice text "${text}"`),
    onStatus: (st) => updateVoiceUi(st)
  });

  try {
    setStatus("加载 Microduck 模型与 RL 策略资源…");
    const gltfPromise = new GLTFLoader().loadAsync(MODEL_URL);
    const metaPromise = fetch(META_URL).then((r) => r.json() as Promise<MicroduckMeta>);
    const emotionPromise = fetch(EMOTION_URL)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((j: { keyframes?: EmotionClip["keyframes"] }) => (j.keyframes?.length ? ({ name: "excited", keyframes: j.keyframes } as EmotionClip) : null))
      .catch((err) => {
        console.warn("emotion clip load failed", err);
        return null;
      });
    const yesPromise = fetch(EMOTION_YES_URL)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((j: { keyframes?: EmotionClip["keyframes"] }) => (j.keyframes?.length ? ({ name: "yes", keyframes: j.keyframes } as EmotionClip) : null))
      .catch((err) => {
        console.warn("yes emotion clip load failed", err);
        return null;
      });
    const files = ((await (await fetch(`${FILES_URL}?v=${POLICY_ASSET_VER}`, { cache: "no-store" })).json()).files as string[]).filter(
      (f) => !f.startsWith("policies/")
    );
    const cache = new Map<string, Uint8Array>();
    let fetched = 0;
    const BATCH = 4;
    for (let i = 0; i < files.length; i += BATCH) {
      const batch = files.slice(i, i + BATCH);
      const bufs = await Promise.all(batch.map((f) => fetch(`${ASSET_ROOT}${f}`).then((r) => r.arrayBuffer())));
      for (let k = 0; k < batch.length; k++) cache.set(batch[k], new Uint8Array(bufs[k]));
      fetched += batch.length;
      setStatus(`加载 MuJoCo 仿真资源 ${fetched}/${files.length}…`);
    }
    const assets = {
      async listFiles(): Promise<string[]> {
        return files;
      },
      async fetchFile(p: string): Promise<Uint8Array> {
        if (p.startsWith("policies/")) {
          // policy weights / manifest change between builds: always fetch fresh from the server
          const res = await fetch(`${ASSET_ROOT}${p}?v=${POLICY_ASSET_VER}`, { cache: "no-store" });
          if (!res.ok) throw new Error(`HTTP ${res.status} for ${p}`);
          return new Uint8Array(await res.arrayBuffer());
        }
        const hit = cache.get(p);
        if (hit) return hit;
        return new Uint8Array(await (await fetch(`${ASSET_ROOT}${p}`)).arrayBuffer());
      }
    };
    {
      const gltf = await gltfPromise;
      meta = await metaPromise;
      gltfScene = gltf.scene;
      excitedClip = await emotionPromise;
      yesClip = await yesPromise;
    }

    setStatus("启动 MuJoCo 物理仿真 + 载入 PPO 策略网络…");
    const nets = await MicroduckSim.loadPolicies(assets);
    controller = new DuckController(nets);
    sim = await MicroduckSim.create(assets, controller);
    brain = new DuckBrain(sim, controller, {
      onToast: (t) => toast.show(t),
      onArrive: () => toast.show("到啦！"),
      onRagDrop: () => {
        // happy little quack when the rag has been placed back by the user's hand
        const nowS = performance.now() / 1000;
        happyUntil = Math.max(happyUntil, nowS + 2.4);
        lastQuackAt = nowS;
        audio.resume();
        audio.quack(1.06);
      },
      onBlocked: (kind) => {
        logEvent(`blocked by ${kind}`);
        const now = performance.now();
        if (now - lastBlockToastAt < 1800) return;
        lastBlockToastAt = now;
        toast.show(kind === "wall" ? "前面是墙，过不去啦～" : "被家具挡住了，过不去啦～");
      }
    });
    // room collisions (walls / raised furniture) come from the scanned room when available
    brain.blockedTest = (sx, sy, feetZ) => room.obstructed(sy, sx, feetZ, 0.085, support?.surface ?? null)?.type ?? null;
    controller.events.onLabelChange = (label, prev) => {
      logEvent(`label ${prev} -> ${label}`);
      if (label === "roulade") toast.show("前滚翻！");
      else if (label === "sit") toast.show("坐下啦～");
      else if (label === "rise") toast.show("起立！");
      else if (label === "ground_pick") toast.show("低头，叼抹布…");
      else if (label === "polite_bow") toast.show("你好呀～（礼貌鞠躬）");
      else if (label === "happy_hop") toast.show("开心跳两下！");
      else if (label === "flamingo") toast.show("金鸡独立！");
    };
    duckView = new DuckView(gltfScene, meta);
    scene.add(duckView.root);
  } catch (err) {
    console.error("failed to load Microduck stack", err);
    setStatus(`加载 Microduck 失败：${err instanceof Error ? err.message : String(err)}`);
    debug.errors.push(`load: ${String(err)}`);
    return;
  }
  (window as unknown as { __duckScene?: THREE.Scene }).__duckScene = scene;
  (window as unknown as { __duckView?: DuckView }).__duckView = duckView;
  logEvent("sim ready");
  debug.ready = true;
  // warm the offline speech model in the background while the user reads the HUD / puts on the headset
  window.setTimeout(() => {
    void voice.warmup();
  }, 700);

  // ------------------------------------------------------------------ world <-> sim helpers
  let placed = false;
  let grabbed = false;
  let grabbedSide: HandSide = "right";
  let targetShown = false;
  const holdOffset = new THREE.Vector3();
  let lastHitTestPoint: THREE.Vector3 | null = null;
  let hitCand: { x: number; y: number; z: number; t0: number } | null = null;
  let lastHitFeed = 0;
  let lastPushToastAt = -10;
  let lastBlockToastAt = -10;
  const pushCd: Record<HandSide, number> = { left: -10, right: -10 };
  /** raised surface the duck currently stands on (bed/table from the room model, or an ad-hoc patch) */
  let support: SupportInfo | null = null;

  function setSupport(info: SupportInfo | null): void {
    support = info;
    if (info) {
      const poly = info.poly;
      brain.supportTest = (sx, sy) => containsXZ(poly, sy, sx); // sim (x,y) -> three (X=y, Z=x)
    } else {
      brain.supportTest = null;
    }
  }

  function supportFromSurface(surface: RoomSurface): SupportInfo {
    return { y: surface.y, label: surface.label, poly: surface.poly, surface };
  }

  /** a hit surface grew (more of the bed / table was observed): refresh the duck's support polygon */
  function refreshSupportFromRoom(): void {
    if (!support || !support.surface) return;
    const cur = room.surfaces.find((s) => s.id === support!.surface!.id);
    if (cur && cur !== support.surface) {
      setSupport({ y: cur.y, label: cur.label, poly: cur.poly, surface: cur });
    }
  }

  // ---- baked room registration (XR): match live plane-detection floor + walls to the baked layout
  let xrAlignTries = 0;
  let lastAlignTryAt = 0;
  let lastLiveDump: {
    t: number;
    floorY: number | null;
    floorPoly: number[];
    liveWalls: { ax: number; az: number; bx: number; bz: number }[];
    labels: Record<string, number>;
    diag: AlignDiag | null;
    ok: boolean;
  } | null = null;
  function tryAlignBakedRoom(now: number): void {
    if (!bakedRoom || room.bakedActive) return;
    if (!room.liveFloorPolys.length || room.walls.length < 4) return;
    if (now - lastAlignTryAt < 400) return;
    lastAlignTryAt = now;
    xrAlignTries++;
    let floorPoly = room.liveFloorPolys[0];
    let bestArea = -1;
    for (const p of room.liveFloorPolys) {
      const a = polyArea(p);
      if (a > bestArea) {
        bestArea = a;
        floorPoly = p;
      }
    }
    const liveWalls = room.walls.map((w) => ({ ax: w.ends[0], az: w.ends[1], bx: w.ends[2], bz: w.ends[3] }));
    const t0 = performance.now();
    const out = alignBakedToLiveDetailed(bakedRoom, floorPoly, liveWalls);
    const ms = performance.now() - t0;
    const res = out.result;
    const r3 = (v: number): number => Math.round(v * 1000) / 1000;
    lastLiveDump = {
      t: Math.round(now),
      floorY: room.liveFloorY,
      floorPoly: floorPoly.map(r3),
      liveWalls: liveWalls.map((w) => ({ ax: r3(w.ax), az: r3(w.az), bx: r3(w.bx), bz: r3(w.bz) })),
      labels: { ...room.rawLabels },
      diag: out.diag,
      ok: !!res
    };
    if (!res) {
      if (xrAlignTries === 1 || xrAlignTries % 10 === 0) {
        const d = out.diag.direct;
        const m = out.diag.mirror;
        const fmt = (f: typeof d): string =>
          f ? `[rms=${f.floorRms.toFixed(3)} cov=${f.floorCoverage.toFixed(2)} rev=${f.reverseRms.toFixed(3)}/${f.reverseCoverage.toFixed(2)} yaw=${((f.yaw * 180) / Math.PI).toFixed(1)}]` : "null";
        logEvent(
          `baked align try ${xrAlignTries} failed (${ms.toFixed(0)}ms) floorVerts=${floorPoly.length / 2} liveWalls=${liveWalls.length} direct=${fmt(d)} mirror=${fmt(m)}`
        );
      }
      return;
    }
    const liveFloorY = room.liveFloorY ?? 0;
    room.setBakedRoom(bakedRoom, {
      yaw: res.yaw,
      tx: res.tx,
      tz: res.tz,
      dy: liveFloorY,
      mirror: res.mirror,
      rms: res.rms,
      coverage: res.coverage
    });
    roomView.update(room);
    debug.room = room.summary();
    logEvent(
      `baked room aligned mirror=${res.mirror} yaw=${((res.yaw * 180) / Math.PI).toFixed(1)}° t=(${res.tx.toFixed(2)},${res.tz.toFixed(2)}) rms=${res.rms.toFixed(3)} cov=${res.coverage.toFixed(2)} floor=${res.floorRms.toFixed(3)}/${res.floorCoverage.toFixed(2)} rev=${res.reverseRms.toFixed(3)}/${res.reverseCoverage.toFixed(2)} ${ms.toFixed(0)}ms`
    );
    toast.show("房间模型加载好啦：床、桌子、柜子都认识～");
    refreshSupportFromRoom();
  }

  function isSameSupport(surface: RoomSurface | null | undefined): boolean {
    if (!surface) return !support || support.y <= 0.025;
    if (support) {
      if (support.surface && support.surface.id === surface.id) return true;
      // tolerate a plane being re-issued as a new object by the runtime: same height & place
      if (Math.abs(support.y - surface.y) < 0.035 && Math.abs(support.poly[0] - surface.poly[0]) < 0.35 && Math.abs(support.poly[1] - surface.poly[1]) < 0.35) {
        return true;
      }
    }
    return false;
  }

  const _tmpA = new THREE.Vector3();
  const _tmpB = new THREE.Vector3();
  const _tmpC = new THREE.Vector3();

  function surfaceFromSim(sx: number, sy: number, sz: number): THREE.Vector3 {
    return new THREE.Vector3(sy, sz, sx);
  }

  /**
 * Where does this ray land? Uses the room model built from WebXR plane detection first
 * (scanned bed/table tops, walls, floor); if the room is empty this degrades to the plain floor.
 * Walls are not valid targets (returns null). When placing on an unscanned raised surface the
 * gaze hit-test point can lift a floor hit up to the real surface height (legacy assist).
 */
  function resolveSurface(
    origin: THREE.Vector3,
    dir: THREE.Vector3,
    opts: { maxDist?: number; allowHitTest?: boolean } = {}
  ): SurfaceHit | null {
    const maxDist = opts.maxDist ?? 4.2;
    const rh = room.raycast(origin, dir, maxDist, 0);
    const hp = opts.allowHitTest ? lastHitTestPoint : null;
    // ad-hoc patch the duck is standing on (hit-test / debug platform not present in the room model)
    if (support && support.y > 0.025 && !support.surface && Math.abs(dir.y) > 1e-4) {
      const t = (support.y - origin.y) / dir.y;
      if (t > 0.03 && t <= maxDist) {
        const px = origin.x + dir.x * t;
        const pz = origin.z + dir.z * t;
        if (containsXZ(support.poly, px, pz) && (!rh || t < rh.t + 0.02)) {
          return { p: new THREE.Vector3(px, support.y, pz), onPlatform: true, surface: null };
        }
      }
    }
    if (rh) {
      if (rh.kind === "wall") return null;
      if (rh.kind === "furniture" && rh.surface) {
        return { p: rh.p, onPlatform: true, surface: rh.surface };
      }
      // floor hit: if the viewer hit-test sits on a raised real surface (bed / table top) and the
      // pointing ray aims at that same spot, lift the target onto the hit-test height.
      if (hp && hp.y > 0.08 && hp.y < 1.7 && dir.y < -0.02) {
        const t = (hp.y - origin.y) / dir.y;
        if (t > 0.03 && t <= maxDist) {
          const px = origin.x + dir.x * t;
          const pz = origin.z + dir.z * t;
          if (Math.hypot(px - hp.x, pz - hp.z) < 0.8) {
            const top = room.topAt(px, pz);
            if (top && Math.abs(top.y - hp.y) < 0.12) {
              return { p: new THREE.Vector3(px, top.y, pz), onPlatform: true, surface: top };
            }
            return { p: new THREE.Vector3(px, hp.y, pz), onPlatform: true, surface: null };
          }
        }
      }
      return { p: rh.p, onPlatform: false, surface: null };
    }
    // ray never met the floor (pointing up / horizontal): fall back to the gaze hit-test surface
    if (hp && hp.y > 0.02) return { p: hp.clone(), onPlatform: true, surface: null };
    return null;
  }

  /** target surface derived when a caller gives sim coordinates without an explicit RoomSurface */
  function surfaceAtSim(sx: number, sy: number, sz: number): RoomSurface | null {
    const top = room.topAt(sy, sx); // three (x = sim y, z = sim x)
    if (top && Math.abs(top.y - sz) < 0.045) return top;
    return null;
  }

  /**
   * Where should the duck put the rag down for a hand held above (threeX, threeZ)?
   * Projects the hand to the walkable level the duck is on (its bed/table top or the floor), walking
   * the sample back toward the duck when the hand hovers over a surface it cannot reach.
   * Returns sim coordinates {x, y, z} (x=three.z, y=three.x, z=surface height).
   */
  function reachableDropPoint(threeX: number, threeZ: number): { x: number; y: number; z: number } | null {
    if (!placed) return null;
    const s = brain.state;
    const duckOnFloor = !support || support.y <= 0.025;
    const footY = duckOnFloor ? 0 : support!.y;
    const surfRef = duckOnFloor ? null : (support!.surface ?? null);
    const floorPoly = room.bakedFloorPoly.length >= 6 ? room.bakedFloorPoly : (room.liveFloorPolys[0] ?? null);
    const toX = s.trunkPos[1]; // three X = sim y
    const toZ = s.trunkPos[0]; // three Z = sim x
    const STEPS = 28;
    for (let i = 0; i <= STEPS; i++) {
      const t = i / STEPS;
      const x = threeX + (toX - threeX) * t;
      const z = threeZ + (toZ - threeZ) * t;
      const top = room.topAt(x, z);
      const surfY = top ? top.y : 0;
      if (duckOnFloor) {
        if (top && top.y > 0.06) continue; // hand is over a raised surface the duck cannot climb
        if (floorPoly && floorPoly.length >= 6 && !containsXZ(floorPoly, x, z)) continue;
      } else {
        if (!top || Math.abs(top.y - footY) > 0.05) continue;
      }
      if (room.obstructed(x, z, surfY, 0.085, surfRef)) continue;
      return { x: z, y: x, z: surfY };
    }
    return null;
  }

  function duckTrunkThree(out = new THREE.Vector3()): THREE.Vector3 {
    const s = brain.state;
    return simToThree(s.trunkPos[0], s.trunkPos[1], s.trunkPos[2], out);
  }

  function rayHitsDuck(origin: THREE.Vector3, dir: THREE.Vector3): boolean {
    if (!placed) return false;
    const s = brain.state;
    const c = duckTrunkThree(_tmpA);
    const oc = _tmpB.copy(c).sub(origin);
    const t = oc.dot(dir);
    if (t < 0.02 || t > 3) return false;
    const closest = _tmpC.copy(dir).multiplyScalar(t).add(origin);
    if (closest.distanceTo(c) < 0.125) return true;
    // head sphere (trunk frame: up +0.085, forward +0.03)
    const up = DuckView.upVector(s, _tmpA);
    const fw = DuckView.forwardVector(s, _tmpB);
    const head = c.clone().addScaledVector(up, 0.085).addScaledVector(fw, 0.03);
    const oc2 = head.clone().sub(origin);
    const t2 = oc2.dot(dir);
    if (t2 < 0.02 || t2 > 3) return false;
    const cl2 = dir.clone().multiplyScalar(t2).add(origin);
    return cl2.distanceTo(head) < 0.095;
  }

  function simYawFacingCamera(sx: number, sy: number): number {
    const c = camera.getWorldPosition(new THREE.Vector3());
    // camera in sim coords: sim x = three z, sim y = three x
    const dx = c.z - sx;
    const dy = c.x - sy;
    if (Math.hypot(dx, dy) < 1e-3) return DESKTOP_YAW;
    return Math.atan2(dy, dx);
  }

  /**
   * Place the duck on a surface point (three coords).
   * If `surface` (from the scanned room model) is given and raised, the duck stands on that
   * surface with its full polygon as support; otherwise p.y > 0.025 becomes an ad-hoc square patch.
   */
  function placeDuckAt(p: THREE.Vector3, surface: RoomSurface | null = null): void {
    const sx = p.z;
    const sy = p.x;
    let top = surface ?? (p.y > 0.025 ? surfaceAtSim(sx, sy, p.y) : null);
    if (!top && p.y > 0.025) {
      // unscanned raised surface (bed / table learned from hit-test): create / reuse a hit surface
      const obs = room.observeHit(p.x, p.y, p.z);
      if (obs.surface && containsXZ(obs.surface.poly, p.x, p.z)) top = obs.surface;
      else top = room.topAt(p.x, p.z);
    }
    const platZ = top ? top.y : p.y > 0.025 ? p.y : 0;
    const yaw = simYawFacingCamera(sx, sy);
    targetRing.setPosition(null);
    targetShown = false;
    grabbed = false;
    setSupport(null);
    sim.reset(sx, sy, yaw, platZ, platZ > 0 ? MicroduckSim.PLATFORM_HALF : 0, platZ > 0 ? MicroduckSim.PLATFORM_HALF : 0);
    if (platZ > 0.025) {
      if (top) setSupport(supportFromSurface(top));
      else setSupport({ y: platZ, label: "surface", poly: squarePoly(p.x, p.z, 0.5), surface: null });
    }
    brain.reset();
    placed = true;
    debug.placed = true;
    logEvent(`placed at (${sx.toFixed(2)},${sy.toFixed(2)},z=${platZ.toFixed(2)})${top ? ` on ${top.label}` : ""}`);
    if (platZ > 0.025) {
      toast.show(top ? `放好啦！它站在${labelCn(top.label)}上～` : "放好啦！它站在这上面～");
    } else {
      toast.show("放好啦！捏地面让它走 · 双捏放抹布");
    }
  }

  function walkCommand(sx: number, sy: number, sz = 0, surface?: RoomSurface | null): void {
    if (!placed) return;
    const tgt = surface !== undefined ? surface : surfaceAtSim(sx, sy, sz);
    if (tgt) {
      // a raised surface from the scan: reachable only if the duck already stands on that same surface
      if (!isSameSupport(tgt)) {
        toast.show(`它还爬不上${labelCn(tgt.label)}哦，先把它放到上面吧～`);
        logEvent(`walk rejected: target on ${tgt.label} (duck not on it)`);
        return;
      }
      sz = tgt.y;
    }
    brain.walkTo(sx, sy);
    const p = surfaceFromSim(sx, sy, sz);
    targetRing.setPosition(p, sz);
    targetRing.setColor(0xffb347);
    targetRing.setOpacity(1);
    targetShown = true;
    logEvent(`walkTo (${sx.toFixed(2)},${sy.toFixed(2)},${sz.toFixed(2)})${tgt ? ` on ${tgt.label}` : ""}`);
  }

  function ragCommand(sx: number, sy: number, sz: number, surface?: RoomSurface | null): void {
    if (!placed) return;
    const tgt = surface !== undefined ? surface : surfaceAtSim(sx, sy, sz);
    if (tgt) {
      if (!isSameSupport(tgt)) {
        toast.show(`它现在上不去${labelCn(tgt.label)}叼抹布～`);
        logEvent(`rag rejected: target on ${tgt.label} (duck not on it)`);
        return;
      }
      sz = tgt.y;
    }
    brain.placeRag(sx, sy, sz);
    logEvent(`placeRag (${sx.toFixed(2)},${sy.toFixed(2)},${sz.toFixed(2)})${tgt ? ` on ${tgt.label}` : ""}`);
  }

  function startGrab(side: HandSide, base: THREE.Vector3): void {
    if (!placed || grabbed) return;
    if (brain.state.upDot < 0.5 && !sim.held) {
      // lying on its side: it will get up by itself first
    }
    brain.beginGrab();
    grabbed = true;
    grabbedSide = side;
    const trunk = duckTrunkThree(new THREE.Vector3());
    holdOffset.copy(trunk).sub(base);
    holdOffset.x = clamp(holdOffset.x, -0.11, 0.11);
    holdOffset.z = clamp(holdOffset.z, -0.11, 0.11);
    holdOffset.y = clamp(holdOffset.y, -0.12, 0.04);
    toast.show("抓起来啦！松开就掉下去～");
    logEvent(`grab ${side}`);
  }

  /** release the duck onto whatever it is above: scanned bed/table (room model), its previous support patch, or the hit-test surface */
  function releaseHeldDuck(): void {
    if (!grabbed) return;
    grabbed = false;
    const s = brain.state;
    const tx = s.trunkPos[0];
    const ty = s.trunkPos[1];
    const tz = s.trunkPos[2];
    const prevSupport = support;
    // 1) a scanned furniture surface directly below the duck (three x = sim y, z = sim x)
    const under = room.topAt(ty, tx);
    if (under && tz >= under.y + 0.025 && tz - under.y < 0.5) {
      setSupport(supportFromSurface(under));
      sim.setPlatform(tx, ty, under.y, MicroduckSim.PLATFORM_HALF, MicroduckSim.PLATFORM_HALF);
      logEvent(`dropped on room surface ${under.label} z=${under.y.toFixed(2)}`);
      toast.show(`放在${labelCn(under.label)}上啦！`);
      brain.endGrab();
      return;
    }
    // 2) over the ad-hoc support patch it was picked up from (hit-test / debug square)
    if (
      prevSupport &&
      prevSupport.y > 0.025 &&
      !prevSupport.surface &&
      containsXZ(prevSupport.poly, ty, tx) &&
      tz >= prevSupport.y + 0.025
    ) {
      sim.setPlatform(tx, ty, prevSupport.y, MicroduckSim.PLATFORM_HALF, MicroduckSim.PLATFORM_HALF);
      logEvent(`dropped back on patch z=${prevSupport.y.toFixed(2)}`);
      brain.endGrab();
      return;
    }
    // 3) viewer hit-test on a raised real surface (bed / table top): learn a hit surface under the duck
    const hp = lastHitTestPoint;
    if (hp && hp.y > 0.08 && hp.y < 1.7 && tz > hp.y + 0.04 && Math.hypot(hp.x - ty, hp.z - tx) < 0.65) {
      let top = room.topAt(ty, tx);
      if (!top || Math.abs(top.y - hp.y) > 0.12) {
        const obs = room.observeHit(ty, hp.y, tx);
        top = obs.surface ?? room.topAt(ty, tx);
      }
      if (top) {
        setSupport(supportFromSurface(top));
        sim.setPlatform(tx, ty, top.y, MicroduckSim.PLATFORM_HALF, MicroduckSim.PLATFORM_HALF);
        toast.show(`放在${labelCn(top.label)}上啦！`);
        logEvent(`dropped on hit surface z=${top.y.toFixed(2)}`);
        brain.endGrab();
        return;
      }
      // fallback: ad-hoc patch directly at the hit-test height
      setSupport({ y: hp.y, label: "surface", poly: squarePoly(hp.x, hp.z, 0.5), surface: null });
      sim.setPlatform(tx, ty, hp.y, MicroduckSim.PLATFORM_HALF, MicroduckSim.PLATFORM_HALF);
      toast.show("放在桌子/箱子上了！");
      logEvent(`platform adopted at hitTest (${hp.z.toFixed(2)},${hp.x.toFixed(2)},${hp.y.toFixed(2)})`);
      brain.endGrab();
      return;
    }
    // 4) nothing underneath: let it fall to the floor
    setSupport(null);
    sim.clearPlatform();
    brain.endGrab();
    logEvent("release");
  }

  function sitCommand(): void {
    const ok = brain.sitToggle();
    if (!ok) {
      toast.show(sim.held ? "先放手再坐下～" : "现在做不了哦");
    }
  }

  function rouladeCommand(): void {
    const ok = brain.roulade();
    if (!ok) toast.show(sim.held ? "先放手再翻～" : "现在翻不了哦");
  }

  function bowCommand(): void {
    const ok = brain.bow();
    if (!ok) toast.show(sim.held ? "先放手再鞠躬～" : "现在鞠不了躬哦");
  }

  function hopCommand(count = 2): void {
    const ok = brain.happyHop(count);
    if (!ok) toast.show(sim.held ? "先放手再跳～" : "现在跳不了哦");
  }

  function flamingoCommand(): void {
    const ok = brain.flamingo();
    if (!ok) toast.show(sim.held ? "先放手再单脚站～" : "现在站不了哦");
  }

  /** voice "转两圈": two full counter-clockwise turns in place (closed-loop on real yaw). */
  function spinCommand(turns = 2): void {
    const ok = brain.spin(turns, 1);
    if (!ok) toast.show(sim.held ? "先放手再转圈～" : "现在转不了圈哦");
    else logEvent(`spin ${turns} turns cmd`);
  }

  /**
   * voice "小鸭小鸭": official `yes` emotion (nod + open beak, 1.4 s) with the real quack clip,
   * plus a floating "我在" right above its head (Toast is a 3D sprite, visible in MR).
   */
  function summonCommand(): void {
    if (!placed) return;
    const nowS = performance.now() / 1000;
    lastPetReactAt = Math.max(lastPetReactAt, nowS + 0.6);
    const carrying = brain.rag.active && brain.rag.state === "carried";
    const started = !carrying && !!yesClip && controller.startEmotion("yes", yesClip.keyframes);
    audio.resume();
    if (started) {
      audio.playClip(EMOTION_YES_WAV_URL);
      logEvent("summon yes (nod + quack)");
    } else {
      // busy / carrying: still answer with a quick quack
      lastQuackAt = nowS;
      audio.quack(1.08);
      logEvent("summon quack");
    }
    toast.show("我在", 2.4);
  }

  /**
   * Gentle hand touch reaction: official `excited` emotion (head/body keyframes + real wav) via the
   * velstand policy. Falls back to the synthesized quack when the duck is busy (sitting / rolling…).
   */
  function startPetReaction(where: string, happySec = 3.3): "emotion" | "quack" {
    const nowS = performance.now() / 1000;
    lastPetReactAt = nowS;
    const started = !!excitedClip && controller.startEmotion("excited", excitedClip.keyframes);
    audio.resume();
    if (started) {
      audio.playClip(EMOTION_WAV_URL);
      happyUntil = Math.max(happyUntil, nowS + happySec);
      petCount++;
      logEvent(`pet emotion excited (${where})`);
      return "emotion";
    }
    if (where === "debug" || nowS - lastQuackAt > 1.15) {
      lastQuackAt = nowS;
      audio.quack(where === "head" ? 1.0 : 0.92);
      petCount++;
      logEvent(`pet quack (${where})`);
    }
    happyUntil = Math.max(happyUntil, nowS + Math.min(happySec, 1.5));
    return "quack";
  }

  function updateVoiceUi(st: VoiceStatus): void {
    if (voiceLine) {
      voiceLine.textContent = `语音识别：${st.detail}` + (st.lastText ? ` · 最近：“${st.lastText}”` : "");
    }
    if (voiceBtn) {
      voiceBtn.textContent =
        st.state === "listening" ? "🎤 语音监听中（点击暂停）" : "🎤 启用语音（你好 / 金鸡独立 / 跳两下 / 转两圈 / 小鸭小鸭）";
    }
  }

  function handleVoiceCommand(cmd: VoiceCommand, text: string): void {
    if (cmd === "unknown") return;
    logEvent(`voice cmd=${cmd} text="${text}"`);
    if (!placed) return;
    if (cmd === "hello") bowCommand();
    else if (cmd === "flamingo") flamingoCommand();
    else if (cmd === "hop") hopCommand(2);
    else if (cmd === "spin") spinCommand(2);
    else if (cmd === "summon") summonCommand();
  }

  function pushFromCamera(): void {
    if (!placed || grabbed) return;
    const s = brain.state;
    // push away from the camera in sim plane
    const c = camera.getWorldPosition(new THREE.Vector3());
    const t = duckTrunkThree(new THREE.Vector3());
    const dxs = s.trunkPos[0] - c.z;
    const dys = s.trunkPos[1] - c.x;
    let dx = dxs;
    let dy = dys;
    if (Math.hypot(dx, dy) < 1e-3) {
      dx = Math.cos(s.yaw);
      dy = Math.sin(s.yaw);
    }
    brain.push(dx, dy, 10.5);
    logEvent("desktop push");
  }

  // ------------------------------------------------------------------ XR
  const xrInput = new XrInput(renderer, camera);
  const xrMgr = new XrSessionManager({
    renderer,
    button: xrBtn,
    onReady: (supported, mode) => {
      debug.xrSupported = supported;
      debug.xrMode = mode;
      logEvent(`xr ready supported=${supported} mode=${mode}`);
    },
    onBeforeEnter: async () => {
      // inside the click gesture & before the 2D HUD is hidden: ask for the microphone once.
      // Wait at most 6 s so an unanswered permission dialog can never block MR entry forever
      // (the shared in-flight request resolves later if the user allows it).
      const res = await Promise.race([
        voice.ensureMic().then(() => true).catch(() => false),
        new Promise<boolean>((resolve) => window.setTimeout(() => resolve(false), 6000))
      ]);
      logEvent(res ? "mic granted" : `mic not ready: ${voice.status.detail}`);
    },
    onError: (msg) => {
      debug.errors.push(`xr: ${msg}`);
      setStatus(`进入 MR 失败：${msg}`);
    },
    onEnter: () => {
      audio.resume();
      hud.style.display = "none";
      controls.enabled = false;
      groundGroup.visible = false;
      placed = false;
      debug.placed = false;
      debug.framesInXr = 0;
      debug.presenting = true;
      grabbed = false;
      targetRing.setPosition(null);
      reticle.setPosition(null);
      xrInput.reset();
      xrInput.bindControllers(scene);
      targetShown = false;
      hitCand = null;
      xrAlignTries = 0;
      lastAlignTryAt = 0;
      // keep the sim running at origin but hide the duck until the user places it
      setSupport(null);
      // the desktop-centred baked room is wrong for this session: clear it and re-register from
      // the live plane-detection floor / walls (tryAlignBakedRoom runs when planes arrive)
      room.clear();
      roomView.update(room);
      debug.room = room.summary();
      sim.reset(0, 0, 0, 0);
      brain.reset();
      happyUntil = -10;
      lastPetReactAt = -10;
      audio.stopClip();
      logEvent("xr enter");
      void voice.start().then((ok) => {
        logEvent(ok ? "voice listening" : `voice start failed: ${voice.status.detail}`);
      });
    },
    onExit: () => {
      voice.stop();
      audio.stopClip();
      hud.style.display = "block";
      controls.enabled = true;
      groundGroup.visible = true;
      debug.presenting = false;
      xrInput.reset();
      virtualHands.update("left", xrInput.left);
      virtualHands.update("right", xrInput.right);
      reticle.setPosition(null);
      beamR.update(_tmpA, _tmpB, false);
      beamL.update(_tmpA, _tmpB, false);
      room.clear(); // planes belong to the XR session
      if (!applyDesktopRoom()) roomView.update(room);
      resetDesktop();
      logEvent("xr exit");
    }
  });
  xrMgr.onSelectStart = (src) => {
    audio.resume();
    xrInput.handleSelectStart(src);
  };
  xrMgr.onSelectEnd = (src) => {
    xrInput.handleSelectEnd(src);
  };

  /** live (smoothed) ray of the hand that produced the contact; falls back to the contact snapshot */
  function contactRay(e: ContactEvent): { origin: THREE.Vector3; direction: THREE.Vector3; pinchPos: THREE.Vector3 } {
    const st = e.side === "left" ? xrInput.left : xrInput.right;
    if (st.valid && st.rayDirection.lengthSq() > 0.5) {
      return { origin: st.rayOrigin, direction: st.rayDirection, pinchPos: st.pinchPos };
    }
    return { origin: e.origin, direction: e.direction, pinchPos: e.pinchPos };
  }

  xrInput.onSingle = (e: ContactEvent) => {
    logEvent(`single ${e.side} ${e.source}`);
    const ray = contactRay(e);
    if (!placed) {
      if (e.side === "right") {
        let surf = resolveSurface(ray.origin, ray.direction, { maxDist: 4.5, allowHitTest: true });
        if (!surf) {
          // pointing at the sky: drop it ~1.1 m in front of the viewer on the floor
          const c = camera.getWorldPosition(new THREE.Vector3());
          const d = camera.getWorldDirection(new THREE.Vector3());
          d.y = 0;
          if (d.lengthSq() < 1e-4) d.set(0, 0, -1);
          d.normalize();
          surf = { p: new THREE.Vector3(c.x + d.x * 1.1, 0, c.z + d.z * 1.1), onPlatform: false, surface: null };
        }
        placeDuckAt(surf.p, surf.surface ?? null);
      }
      return;
    }
    if (e.side === "left") {
      sitCommand();
      return;
    }
    // right hand: grab if aimed at the duck, otherwise walk there
    if (!grabbed && (rayHitsDuck(ray.origin, ray.direction) || ray.pinchPos.distanceTo(duckTrunkThree(_tmpA)) < 0.17)) {
      startGrab("right", e.source === "hand" ? ray.pinchPos : ray.origin);
      return;
    }
    const surf = resolveSurface(ray.origin, ray.direction, { maxDist: 4.2, allowHitTest: false });
    if (surf) walkCommand(surf.p.z, surf.p.x, surf.p.y, surf.surface ?? null);
  };

  xrInput.onDouble = (e: ContactEvent) => {
    logEvent(`double ${e.side} ${e.source}`);
    if (e.side === "left") {
      if (placed) rouladeCommand();
      return;
    }
    if (!placed || grabbed) return;
    const ray = contactRay(e);
    if (rayHitsDuck(ray.origin, ray.direction)) return;
    // rag lies on the floor or on the surface the duck is standing on
    const surf = resolveSurface(ray.origin, ray.direction, { maxDist: 4.2, allowHitTest: false });
    if (!surf) return;
    ragCommand(surf.p.z, surf.p.x, surf.p.y, surf.surface ?? null);
  };

  xrInput.onPinchEnd = (side: HandSide, source) => {
    logEvent(`pinchEnd ${side} ${source}`);
    if (grabbed && side === grabbedSide) releaseHeldDuck();
  };

  // ------------------------------------------------------------------ desktop pointer input
  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2(0, 0);
  let desktopGrab = false;
  let desktopHoldY = DESKTOP_GRAB_HEIGHT;
  let hoverFloor: THREE.Vector3 | null = null;
  let hoverDuck = false;
  let lastHoverFloor: THREE.Vector3 | null = null;

  function updateNdc(ev: PointerEvent): void {
    const rect = canvas.getBoundingClientRect();
    ndc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    ndc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  }
  function pointerRay(): { origin: THREE.Vector3; dir: THREE.Vector3 } {
    raycaster.setFromCamera(ndc, camera);
    return { origin: raycaster.ray.origin.clone(), dir: raycaster.ray.direction.clone() };
  }

  canvas.addEventListener("pointerdown", (ev) => {
    if (renderer.xr.isPresenting || !placed) return;
    if (ev.button !== 0) return;
    updateNdc(ev);
    const { origin, dir } = pointerRay();
    if (rayHitsDuck(origin, dir)) {
      if (grabbed) return;
      brain.beginGrab();
      grabbed = true;
      grabbedSide = "right";
      desktopGrab = true;
      desktopHoldY = Math.max(DESKTOP_GRAB_HEIGHT, brain.state.trunkPos[2] + 0.05);
      controls.enabled = false;
      try {
        canvas.setPointerCapture(ev.pointerId);
      } catch {
        // ignore
      }
      const hit = rayPlaneY(origin, dir, desktopHoldY, 0.05, 8);
      if (hit) {
        brain.moveGrab(hit.z, hit.x, desktopHoldY);
        const trunk = duckTrunkThree(new THREE.Vector3());
        holdOffset.copy(trunk).sub(new THREE.Vector3(hit.x, desktopHoldY, hit.z));
      }
      return;
    }
    const surf = resolveSurface(origin, dir, { maxDist: 8 });
    if (surf) walkCommand(surf.p.z, surf.p.x, surf.p.y, surf.surface ?? null);
  });

  canvas.addEventListener("pointermove", (ev) => {
    if (renderer.xr.isPresenting) return;
    updateNdc(ev);
    const { origin, dir } = pointerRay();
    if (desktopGrab && grabbed) {
      const hit = rayPlaneY(origin, dir, desktopHoldY, 0.05, 8);
      if (hit) brain.moveGrab(hit.z + holdOffset.z, hit.x + holdOffset.x, desktopHoldY);
      return;
    }
    if (!placed) return;
    hoverDuck = rayHitsDuck(origin, dir);
    const surf = hoverDuck ? null : resolveSurface(origin, dir, { maxDist: 8 });
    hoverFloor = surf ? surf.p : null;
    if (surf) lastHoverFloor = surf.p.clone();
  });

  const endDesktopGrab = (ev: PointerEvent): void => {
    if (!desktopGrab || !grabbed) return;
    desktopGrab = false;
    controls.enabled = true;
    try {
      canvas.releasePointerCapture(ev.pointerId);
    } catch {
      // ignore
    }
    releaseHeldDuck();
  };
  canvas.addEventListener("pointerup", endDesktopGrab);
  canvas.addEventListener("pointercancel", endDesktopGrab);

  function resetDesktop(): void {
    grabbed = false;
    desktopGrab = false;
    controls.enabled = true;
    targetRing.setPosition(null);
    targetShown = false;
    setSupport(null);
    audio.stopClip();
    if (room.bakedActive) sim.reset(DESKTOP_BAKED_START[0], DESKTOP_BAKED_START[1], DESKTOP_BAKED_START[2], 0);
    else sim.reset(0, 0, DESKTOP_YAW, 0);
    brain.reset();
    placed = true;
    debug.placed = true;
    lastHitTestPoint = null;
    hitCand = null;
    logEvent("desktop reset");
  }

  function desktopRag(): void {
    if (!placed) return;
    let p = lastHoverFloor;
    if (!p) {
      const s = brain.state;
      // put it ~0.3 m in front-left of the duck
      const fx = Math.cos(s.yaw);
      const fy = Math.sin(s.yaw);
      p = surfaceFromSim(s.trunkPos[0] + fx * 0.32 - fy * 0.12, s.trunkPos[1] + fy * 0.32 + fx * 0.12, s.floorZ);
    }
    const surf = resolveSurface(camera.position, p.clone().sub(camera.position).normalize(), { maxDist: 12 });
    const q = surf ? surf.p : p;
    ragCommand(q.z, q.x, q.y, surf ? (surf.surface ?? null) : undefined);
  }

  window.addEventListener("keydown", (ev) => {
    if (renderer.xr.isPresenting) return;
    if (ev.repeat) return;
    const k = ev.key.toLowerCase();
    if (k === "p") pushFromCamera();
    else if (k === "q") desktopRag();
    else if (k === "c") sitCommand();
    else if (k === "f") rouladeCommand();
    else if (k === "b") bowCommand();
    else if (k === "j") hopCommand(2);
    else if (k === "k") flamingoCommand();
    else if (k === "r") resetDesktop();
  });
  window.addEventListener("pointerdown", () => audio.resume(), { capture: true });

  pushBtn.addEventListener("click", () => pushFromCamera());
  ragBtn.addEventListener("click", () => desktopRag());
  sitBtn.addEventListener("click", () => sitCommand());
  rollBtn.addEventListener("click", () => rouladeCommand());
  resetBtn.addEventListener("click", () => resetDesktop());
  voiceBtn?.addEventListener("click", () => {
    if (voice.isListening) {
      voice.stop();
      return;
    }
    void (async () => {
      try {
        await voice.ensureMic();
      } catch {
        // status already updated (denied / error)
      }
      const ok = await voice.start();
      if (!ok) {
        setStatus(`语音：${voice.status.detail}`);
        toast.show(voice.status.state === "denied" ? "麦克风权限被拒绝啦，请在浏览器里允许麦克风" : `语音启动失败：${voice.status.detail}`);
      }
    })();
  });

  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  // ------------------------------------------------------------------ initial state
  resetDesktop();
  setStatus("点击地面让它走 · 按住它拖动再松手 = 抓起来丢下 · Q 抹布 / C 坐站 / F 前滚翻 / P 推 / R 重置");

  // ------------------------------------------------------------------ URL params / scripted demos
  const params = new URLSearchParams(location.search);
  const camPreset = params.get("cam");
  if (camPreset && CAM_PRESETS[camPreset]) {
    camera.position.set(...CAM_PRESETS[camPreset].pos);
    controls.target.set(...CAM_PRESETS[camPreset].target);
    controls.update();
  }
  if (params.get("hud") === "0") hud.style.display = "none";

  const auto = params.get("auto");
  if (auto) {
    const at = parseFloat(params.get("at") ?? "0.4") * 1000;
    window.setTimeout(() => {
      if (!placed) return;
      if (auto === "walk") {
        const tx = parseFloat(params.get("tx") ?? "0.35");
        const ty = parseFloat(params.get("ty") ?? "0.0");
        walkCommand(tx, ty, 0);
      } else if (auto === "rag") {
        const tx = parseFloat(params.get("tx") ?? "0.26");
        const ty = parseFloat(params.get("ty") ?? "0.12");
        ragCommand(tx, ty, 0);
      } else if (auto === "sit") sitCommand();
      else if (auto === "roll") rouladeCommand();
      else if (auto === "push") brain.push(0, 1, parseFloat(params.get("s") ?? "11"));
      else if (auto === "grab") {
        sim.held = { x: 0.05, y: 0.05, z: parseFloat(params.get("h") ?? "0.4") };
        grabbed = true;
      }
    }, at);
  }

  // ------------------------------------------------------------------ debug hooks
  Object.assign(debug, {
    reset: () => resetDesktop(),
    /** place on a point; if a scanned room surface lies there at that height it becomes the support */
    placeAt: (sx: number, sy: number, sz: number) => {
      const top = surfaceAtSim(sx, sy, sz);
      placeDuckAt(surfaceFromSim(sx, sy, sz), top);
    },
    walkTo: (sx: number, sy: number, sz = 0) => walkCommand(sx, sy, sz),
    walkOnSurface: (sx: number, sy: number) => {
      const s = room.topAt(sy, sx);
      if (!s) return "no surface there";
      placeDuckAt(new THREE.Vector3(sy, s.y, sx), s);
      return `placed on ${s.label} z=${s.y.toFixed(2)}`;
    },
    placeRag: (sx: number, sy: number, sz = 0) => ragCommand(sx, sy, sz),
    /** receiving hand spot (sim coords, z = surface height) for the carried-rag return */
    setHandDrop: (sx: number, sy: number, sz = 0) => {
      brain.setHandDrop(sx, sy, sz);
      return `handDrop (${sx.toFixed(2)},${sy.toFixed(2)},${sz.toFixed(2)})`;
    },
    clearHandDrop: () => brain.clearHandDrop(),
    /** trigger the petted reaction (official excited emotion + real wav) for `sec` seconds */
    pet: (sec = 2) => {
      const res = startPetReaction("debug", sec);
      logEvent(`debug pet ${sec.toFixed(1)}s -> ${res}`);
      return res;
    },
    /** synthetic room for desktop tests: {furniture:[{label,y,poly:[x0,z0,...]}], walls:[{ax,az,bx,bz}]} (three coords) */
    setRoom: (spec: Parameters<RoomModel["setSynthetic"]>[0]) => {
      room.setSynthetic(spec);
      roomView.update(room);
      debug.room = room.summary();
      logEvent(`synthetic room: f=${room.furniture.length} w=${room.walls.length}`);
    },
    clearRoom: () => {
      room.clear();
      roomView.update(room);
    },
    roomInfo: () => room.summary(),
    bakedRoom: () => bakedRoom,
    liveDump: () => lastLiveDump,
    /** register the baked room onto the current (desktop-centred) frame again after a clear/synthetic room */
    applyBakedDesktop: () => applyDesktopRoom(),
    /** pure alignment self-test: bake room -> pretend it is live plane data under a known pose -> recover it */
    alignTest: (yawDeg: number, tx: number, tz: number, opts: { wallFrac?: number; jitter?: number; mirror?: boolean } = {}) => {
      if (!bakedRoom) return "no baked room";
      const yaw = (yawDeg * Math.PI) / 180;
      const jitter = opts.jitter ?? 0;
      const jn = (i: number): number => Math.sin(i * 12.9898 + 4.1414) * jitter;
      const sx = opts.mirror ? -1 : 1;
      const xf = (x: number, z: number, i: number): [number, number] => {
        const [rx, rz] = rotateY(sx * x, z, yaw);
        return [rx + tx + jn(i), rz + tz + jn(i + 37)];
      };
      const floor: number[] = [];
      for (let i = 0, k = 0; i < bakedRoom.floorPoly.length; i += 2, k++) {
        floor.push(...xf(bakedRoom.floorPoly[i], bakedRoom.floorPoly[i + 1], k));
      }
      const wallFrac = opts.wallFrac ?? 1;
      const keepEvery = Math.max(1, Math.round(1 / Math.max(0.05, wallFrac)));
      const walls = bakedRoom.walls
        .filter((_, i) => i % keepEvery === 0)
        .map((w, i) => {
          const [ax, az] = xf(w.ax, w.az, i * 2 + 101);
          const [bx, bz] = xf(w.bx, w.bz, i * 2 + 102);
          return { ax, az, bx, bz };
        });
      const t0 = performance.now();
      const out = alignBakedToLiveDetailed(bakedRoom, floor, walls);
      const res = out.result;
      const ms = Math.round(performance.now() - t0);
      return res
        ? {
            truth: { yawDeg, tx, tz, mirror: !!opts.mirror },
            got: {
              yawDeg: +((res.yaw * 180) / Math.PI).toFixed(2),
              tx: +res.tx.toFixed(3),
              tz: +res.tz.toFixed(3),
              mirror: res.mirror
            },
            rms: +res.rms.toFixed(4),
            coverage: +res.coverage.toFixed(3),
            floorRms: +res.floorRms.toFixed(4),
            floorCoverage: +res.floorCoverage.toFixed(3),
            reverseRms: +res.reverseRms.toFixed(4),
            reverseCoverage: +res.reverseCoverage.toFixed(3),
            ms
          }
        : { truth: { yawDeg, tx, tz, mirror: !!opts.mirror }, got: null, diag: out.diag, ms };
    },
    hitAt: (x: number, y: number, z: number) => room.observeHit(x, y, z),
    supportInfo: () => (support ? { y: +support.y.toFixed(3), label: support.label, verts: support.poly.length / 2, surfaceId: support.surface?.id ?? null } : null),
    /** resolve a ray through the current surface logic (three coords) */
    probeRay: (ox: number, oy: number, oz: number, dx: number, dy: number, dz: number) => {
      const r = resolveSurface(new THREE.Vector3(ox, oy, oz), new THREE.Vector3(dx, dy, dz).normalize(), { maxDist: 8, allowHitTest: false });
      return r ? { p: [+r.p.x.toFixed(3), +r.p.y.toFixed(3), +r.p.z.toFixed(3)], onPlatform: r.onPlatform, label: r.surface?.label ?? null } : null;
    },
    sit: () => sitCommand(),
    roulade: () => rouladeCommand(),
    bow: () => bowCommand(),
    hop: (count = 1) => hopCommand(count),
    flamingo: () => flamingoCommand(),
    spin: (turns = 2, dir = 1) => {
      const ok = brain.spin(turns, dir);
      if (!ok) toast.show(sim.held ? "先放手再转圈～" : "现在转不了圈哦");
      return ok;
    },
    summon: () => {
      summonCommand();
      return { emotion: controller.emotionName, toast: toast.activeText };
    },
    /** simulate a recognized voice text through the same matcher / command handler as real ASR */
    voiceSim: (text: string) => {
      const cmd = matchCommand(text);
      handleVoiceCommand(cmd, text);
      return { text, cmd };
    },
    voiceInfo: () => ({
      state: voice.status.state,
      detail: voice.status.detail,
      listening: voice.isListening,
      micReady: voice.status.micReady,
      lastText: voice.status.lastText,
      lastCommand: voice.status.lastCommand,
      heard: voice.status.heard.slice(-6),
      clipPlaying: audio.clipPlaying,
      audio: voice.audioInfo
    }),
    voiceMic: async () => {
      try {
        await voice.ensureMic();
        return { ok: true, detail: voice.status.detail };
      } catch (err) {
        return { ok: false, detail: voice.status.detail, err: String(err) };
      }
    },
    voiceStart: async () => ({ ok: await voice.start(), detail: voice.status.detail }),
    voiceStop: () => {
      voice.stop();
      return voice.status.detail;
    },
    voiceWarm: async () => ({ ok: await voice.warmup(), detail: voice.status.detail }),
    voiceTest: (url: string, useGrammar = true) => voice.transcribeWav(url, useGrammar),
    voiceTestG: (url: string, grammarJson?: string) => voice.transcribeWavWithGrammar(url, grammarJson),
    voiceProbeModel: (url: string, id: string) => voice.probeModel(url, id),
    push: (sx = 0, sy = 1, strength = 10.5) => brain.push(sx, sy, strength),
    dragTo: (sx: number, sy: number, sz: number) => {
      if (!grabbed) {
        sim.held = { x: brain.state.trunkPos[0], y: brain.state.trunkPos[1], z: brain.state.trunkPos[2] };
        grabbed = true;
      }
      brain.moveGrab(sx, sy, sz);
    },
    release: () => {
      if (grabbed) releaseHeldDuck();
    },
    setPlatform: (sx: number, sy: number, sz: number) => {
      sim.setPlatform(sx, sy, sz);
    },
    cam: (name: string | { pos: number[]; target: number[] }) => {
      const p = typeof name === "string" ? CAM_PRESETS[name] : name;
      if (!p || !Array.isArray(p.pos) || !Array.isArray(p.target)) return;
      camera.position.set(p.pos[0], p.pos[1], p.pos[2]);
      controls.target.set(p.target[0], p.target[1], p.target[2]);
      controls.update();
    },
    state: () => {
      const s = brain.state;
      return {
        ready: debug.ready,
        placed,
        label: s.label,
        sit: controller.sit,
        upDot: +s.upDot.toFixed(3),
        yaw: +s.yaw.toFixed(3),
        trunk: s.trunkPos.map((v) => +v.toFixed(3)),
        beak: s.beakTip.map((v) => +v.toFixed(3)),
        floorZ: +s.floorZ.toFixed(3),
        platform: sim.platform,
        support: support ? { y: +support.y.toFixed(3), label: support.label, surfaceId: support.surface?.id ?? null } : null,
        room: { furniture: room.furniture.length, hit: room.hitSurfaces.length, walls: room.walls.length, floor: room.floorPlanes, baked: room.bakedActive },
        held: sim.held !== null,
        happy: performance.now() / 1000 < happyUntil ? 1 : 0,
        pets: petCount,
        emotion: controller.emotionName,
        emotionT: +controller.emotionTime.toFixed(2),
        mouthOverride: controller.mouthOverride,
        joints: Array.from(s.joints).map((v) => +v.toFixed(3)),
        bowLeft: controller.bowLeft,
        hopLeft: controller.hopLeft,
        hopGapLeft: +controller.hopGapLeft.toFixed(2),
        hopQueue: controller.hopQueue,
        flamingo: { phase: controller.flamingo.phase, side: controller.flamingo.side, left: +controller.flamingo.timeLeft.toFixed(2) },
        spin: { active: brain.isSpinning, left: +brain.spinRemainingRad.toFixed(3) },
        toast: toast.activeText,
        voice: voice.status.state,
        rag: {
          active: brain.rag.active,
          state: brain.rag.state,
          x: +brain.rag.x.toFixed(3),
          y: +brain.rag.y.toFixed(3),
          z: +brain.rag.z.toFixed(3),
          autoPick: brain.rag.autoPick
        },
        nav: brain.navTarget,
        fps: debug.fps,
        errors: debug.errors.slice(-5),
        events: debug.events.slice(-8)
      };
    }
  });

  // ------------------------------------------------------------------ main loop
  let lastMs = performance.now();
  let fpsTime = 0;
  let fpsFrames = 0;
  let statusTick = 0;
  let lastRoomDebugAt = 0;

  renderer.setAnimationLoop((_timeMs: number, frame?: XRFrame) => {
    const now = performance.now();
    const dt = Math.min(0.05, Math.max(0.0005, (now - lastMs) / 1000));
    lastMs = now;
    const inXr = renderer.xr.isPresenting;
    const tSec = now / 1000;

    if (inXr) {
      debug.framesInXr++;
      xrInput.update(frame ?? null, dt);
      lastHitTestPoint = xrMgr.readHitTest(frame ?? null);
      // ---- learn furniture tops from the viewer hit-test: PICO plane detection only reports the
      // room's walls / floor / ceiling (no furniture, no semantic labels), but hit-test does land
      // on real bed / table tops. A hit point that stays put for ~0.2 s becomes (or extends) a surface.
      {
        const hp = lastHitTestPoint;
        if (!room.bakedActive && hp && hp.y > 0.10 && hp.y < 1.65) {
          if (!hitCand || Math.hypot(hp.x - hitCand.x, hp.z - hitCand.z) > 0.07 || Math.abs(hp.y - hitCand.y) > 0.07) {
            hitCand = { x: hp.x, y: hp.y, z: hp.z, t0: now };
          } else if (now - hitCand.t0 > 220 && now - lastHitFeed > 110) {
            lastHitFeed = now;
            const res = room.observeHit(hitCand.x, hitCand.y, hitCand.z);
            if (res.updated && res.surface) {
              logEvent(`hit surface y=${res.surface.y.toFixed(2)} area=${res.surface.area.toFixed(2)} verts=${res.surface.poly.length / 2}`);
              refreshSupportFromRoom();
            }
          }
        } else {
          hitCand = null;
        }
      }
      debug.hasHitTest = !!xrMgr.hitTestSource;
      debug.hitTest = lastHitTestPoint ? [lastHitTestPoint.x, lastHitTestPoint.y, lastHitTestPoint.z] : null;
      debug.enabledFeatures = xrMgr.enabledFeatures;

      // ---- room understanding from WebXR plane detection (PICO Browser grants "plane-detection")
      const refSpace = renderer.xr.getReferenceSpace();
      if (frame && refSpace) {
        const changed = room.update(frame.detectedPlanes ?? null, frame, refSpace);
        if (changed) {
          logEvent(`room planes=${room.totalPlanes} furniture=${room.furniture.length} walls=${room.walls.length} labels=${JSON.stringify(room.rawLabels)}`);
        }
        tryAlignBakedRoom(now);
      }
      if (now - lastRoomDebugAt > 1000) {
        lastRoomDebugAt = now;
        debug.room = room.summary();
        debug.baked = room.bakedActive ? room.bakedInfo : null;
        debug.support = support ? { y: +support.y.toFixed(3), label: support.label, verts: support.poly.length / 2, surfaceId: support.surface?.id ?? null } : null;
      }

      const right = xrInput.right;
      const left = xrInput.left;

      // ---- virtual hands
      virtualHands.update("left", left);
      virtualHands.update("right", right);

      // ---- reticle / beams
      let rightOnDuck = false;
      let rightSurf: SurfaceHit | null = null;
      if (right.valid) {
        rightOnDuck = placed && rayHitsDuck(right.rayOrigin, right.rayDirection);
        rightSurf = resolveSurface(right.rayOrigin, right.rayDirection, {
          maxDist: 4.5,
          allowHitTest: !placed
        });
      }
      if (!placed && right.valid) {
        const placeSurf = resolveSurface(right.rayOrigin, right.rayDirection, { maxDist: 4.5, allowHitTest: true });
        reticle.setColor(0xffb347);
        reticle.setScale(1.35);
        reticle.setPosition(placeSurf ? placeSurf.p : null, placeSurf ? placeSurf.p.y : 0);
      } else if (placed && right.valid) {
        reticle.setColor(rightSurf && rightSurf.onPlatform ? 0x86efac : 0x7dd3fc);
        reticle.setScale(1);
        reticle.setPosition(rightOnDuck || !rightSurf ? null : rightSurf.p, rightSurf ? rightSurf.p.y : 0);
      } else {
        reticle.setPosition(null);
      }

      if (right.valid) {
        const end = rightOnDuck
          ? duckTrunkThree(new THREE.Vector3())
          : rightSurf
            ? rightSurf.p
            : _tmpA.copy(right.rayOrigin).addScaledVector(right.rayDirection, 1.6);
        beamR.update(right.rayOrigin, end, true);
      } else {
        beamR.update(_tmpA, _tmpB, false);
      }

      let leftSurf: SurfaceHit | null = null;
      if (left.valid) {
        leftSurf = resolveSurface(left.rayOrigin, left.rayDirection, { maxDist: 4.2 });
      }
      if (left.valid) {
        const end = leftSurf ? leftSurf.p : _tmpB.copy(left.rayOrigin).addScaledVector(left.rayDirection, 1.2);
        beamL.update(left.rayOrigin, end, true);
      } else {
        beamL.update(_tmpA, _tmpB, false);
      }

      // ---- held duck follows the pinching hand
      if (grabbed && placed && sim.held) {
        const st = grabbedSide === "left" ? left : right;
        if (st.valid) {
          const base = st.kind === "hand" ? st.pinchPos : st.rayOrigin;
          _tmpB.copy(base).add(holdOffset);
          const floorRef = sim.platform ? sim.platform.z : 0;
          _tmpB.y = Math.max(_tmpB.y, floorRef + 0.085);
          brain.moveGrab(_tmpB.z, _tmpB.x, _tmpB.y);
        }
      }

      // ---- hand-vs-duck contact, classified by hand speed:
      //      slow touch = gentle petting (squint eyes, wag tail, quack) · fast touch = push over
      if (placed && !grabbed && brain.state.upDot > 0.5) {
        const s = brain.state;
        const trunkC = simToThree(s.trunkPos[0], s.trunkPos[1], s.trunkPos[2], new THREE.Vector3());
        const up = DuckView.upVector(s, new THREE.Vector3());
        const fw = DuckView.forwardVector(s, new THREE.Vector3());
        const headC = trunkC.clone().addScaledVector(up, 0.085).addScaledVector(fw, 0.03);
        for (const side of ["left", "right"] as HandSide[]) {
          const st = side === "left" ? left : right;
          if (!st.valid || st.kind !== "hand" || !st.joints) continue;
          let contactPoint: THREE.Vector3 | null = null;
          let onHead = false;
          for (const p of st.joints.values()) {
            if (p.distanceTo(headC) < 0.095) {
              contactPoint = p;
              onHead = true;
              break;
            }
            if (!contactPoint && p.distanceTo(trunkC) < 0.1) {
              contactPoint = p;
            }
          }
          if (!contactPoint) continue;
          const speed = st.palmSpeed;
          if (speed < PET_SPEED_MAX) {
            // gentle stroke: official excited emotion + real quack, never pushes
            happyUntil = Math.max(happyUntil, tSec + 1.5);
            const carryingRag = brain.rag.active && brain.rag.state === "carried";
            if (!controller.emotionActive && tSec - lastPetReactAt > 1.1) {
              if (!carryingRag) {
                startPetReaction(onHead ? "head" : "body");
              } else if (tSec - lastQuackAt > 1.15) {
                lastQuackAt = tSec;
                audio.resume();
                audio.quack(onHead ? 1.0 : 0.92);
                petCount++;
              }
            }
            if (tSec - lastPetLogAt > 1.6) {
              lastPetLogAt = tSec;
              logEvent(`pet ${side} ${onHead ? "head" : "body"} speed=${speed.toFixed(2)}`);
            }
          } else {
            if (tSec < pushCd[side]) continue;
            pushCd[side] = tSec + 0.55;
            const dir3 = trunkC.clone().sub(contactPoint);
            dir3.y = 0;
            if (dir3.lengthSq() < 1e-6) dir3.set(0, 0, 1);
            dir3.normalize();
            const strength = clamp(2.6 + speed * 6.5, 3.2, 16);
            // three (x,z) -> sim (x=three.z, y=three.x)
            brain.push(dir3.z, dir3.x, strength);
            logEvent(`handPush ${side} speed=${speed.toFixed(2)} strength=${strength.toFixed(1)}`);
            if (tSec - lastPushToastAt > 2.5) {
              lastPushToastAt = tSec;
              toast.show("哎呀，碰到它啦！");
            }
            break;
          }
        }
      }

      debug.hand.left = {
        kind: left.kind,
        valid: left.valid,
        pinching: left.pinching,
        speed: +left.palmSpeed.toFixed(2),
        dir: [+left.rayDirection.x.toFixed(2), +left.rayDirection.y.toFixed(2), +left.rayDirection.z.toFixed(2)]
      };
      debug.hand.right = {
        kind: right.kind,
        valid: right.valid,
        pinching: right.pinching,
        speed: +right.palmSpeed.toFixed(2),
        dir: [+right.rayDirection.x.toFixed(2), +right.rayDirection.y.toFixed(2), +right.rayDirection.z.toFixed(2)]
      };
    } else {
      controls.update();
      if (!desktopGrab && placed) {
        reticle.setColor(0x7dd3fc);
        reticle.setScale(1);
        reticle.setPosition(hoverDuck ? null : hoverFloor, hoverFloor ? hoverFloor.y : 0);
        canvas.style.cursor = hoverDuck ? "grab" : "default";
      } else if (desktopGrab) {
        reticle.setPosition(null);
      }
    }

    // ---- receiving hand for the rag: project the palm (XR) or the desktop cursor onto a reachable spot
    if (placed && brain.rag.active && brain.rag.state === "carried" && brain.state.upDot > 0.5) {
      let anchor: THREE.Vector3 | null = null;
      if (inXr) {
        const s0 = brain.state;
        let bestD = Infinity;
        for (const side of ["left", "right"] as HandSide[]) {
          const st = side === "left" ? xrInput.left : xrInput.right;
          if (!st.valid || st.kind !== "hand") continue;
          const pt = st.palmPos;
          const d = Math.hypot(pt.z - s0.trunkPos[0], pt.x - s0.trunkPos[1]);
          if (d < bestD) {
            bestD = d;
            anchor = pt;
          }
        }
      } else if (hoverFloor) {
        anchor = hoverFloor;
      }
      if (anchor) {
        const dp = reachableDropPoint(anchor.x, anchor.z);
        if (dp) brain.setHandDrop(dp.x, dp.y, dp.z);
      }
    }

    // ---- step the RL brain (MuJoCo + policies) and pose the avatar
    refreshSupportFromRoom(); // a learned surface may have grown this frame — keep the support polygon fresh
    brain.update(dt);
    // the brain clears the support platform when the duck walks off the scanned surface edge
    if (!sim.platform && support) setSupport(null);
    const s = brain.state;
    duckView.apply(s);
    debug.happy = tSec < happyUntil ? 1 : 0;
    duckView.root.visible = placed;
    // the MuJoCo support box is only an invisible physics helper when the duck stands on a scanned
    // room surface (bed / table / cabinet) — the holographic furniture slab already shows the surface;
    // only ad-hoc hit-test patches keep the small highlight box
    platformView.set(support && support.surface ? null : sim.platform);
    ragView.set(brain.rag);
    roomView.update(room);

    // ---- effects follow-up
    if (reticle.mesh.visible) reticle.pulse(tSec);
    if (targetShown) {
      if (brain.navTarget && brain.navTarget.kind === "walk") {
        targetRing.pulse(tSec);
        const d = Math.hypot(s.trunkPos[0] - targetRing.mesh.position.z, s.trunkPos[1] - targetRing.mesh.position.x);
        targetRing.setOpacity(clamp(0.35 + d * 1.4, 0.35, 1));
      } else {
        targetRing.setPosition(null);
        targetShown = false;
      }
    }
    if (placed) {
      const duckFloor = s.floorZ;
      shadow.set(s.trunkPos[1], s.trunkPos[0], Math.max(0, s.height - 0.116), 0.36, duckFloor);
      _tmpA.copy(duckView.root.position);
      _tmpA.y += 0.04;
      toast.update(dt, _tmpA);
    } else {
      shadow.hide();
      toast.update(dt, _tmpA.set(0, -100, 0));
    }

    fpsTime += dt;
    fpsFrames++;
    if (fpsTime >= 0.5) {
      debug.fps = Math.round(fpsFrames / fpsTime);
      fpsTime = 0;
      fpsFrames = 0;
      statusTick++;
      if (!inXr && placed && statusTick >= 2) {
        statusTick = 0;
        const ragTxt = brain.rag.active ? (brain.rag.state === "carried" ? " · 叼着抹布往你手边送" : " · 地上有块抹布") : "";
        setStatus(`${LABEL_CN[s.label as GaitLabel] ?? s.label}${ragTxt} · 左键点地面走过去 · 拖动它可抓起 · Q 抹布 / C 坐站 / F 前滚翻 / P 推 / R 重置`);
      }
    }

    renderer.render(scene, camera);
  });
}

/** cheap gradient environment map (PMREM) for plastic highlights on the duck shell */
function buildEnvironment(renderer: THREE.WebGLRenderer): THREE.Texture | null {
  try {
    const c = document.createElement("canvas");
    c.width = 256;
    c.height = 128;
    const ctx = c.getContext("2d")!;
    const g = ctx.createLinearGradient(0, 0, 0, 128);
    g.addColorStop(0, "#cfd9ee");
    g.addColorStop(0.42, "#f6f8ff");
    g.addColorStop(0.52, "#b9c4d6");
    g.addColorStop(1, "#2c3444");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 256, 128);
    // warm key light blob + cool rim blob
    const blob = (x: number, y: number, r: number, col: string) => {
      const rg = ctx.createRadialGradient(x, y, 0, x, y, r);
      rg.addColorStop(0, col);
      rg.addColorStop(1, "rgba(255,255,255,0)");
      ctx.fillStyle = rg;
      ctx.fillRect(0, 0, 256, 128);
    };
    blob(70, 34, 46, "rgba(255,246,225,0.95)");
    blob(190, 54, 40, "rgba(180,215,255,0.75)");
    const tex = new THREE.CanvasTexture(c);
    tex.mapping = THREE.EquirectangularReflectionMapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    const pmrem = new THREE.PMREMGenerator(renderer);
    const env = pmrem.fromEquirectangular(tex).texture;
    pmrem.dispose();
    tex.dispose();
    return env;
  } catch (e) {
    console.warn("env map failed", e);
    return null;
  }
}

void bootstrap();