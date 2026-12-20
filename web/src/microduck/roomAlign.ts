/**
 * Baked room layout captured from the PICO 4 Ultra room calibration (SceneAnchorData.json) and the
 * 2D rigid alignment that registers it to the WebXR `local-floor` frame of a given session.
 *
 * Why: PICO Browser's WebXR plane-detection only exposes walls / floor / ceiling; the furniture
 * boxes (bed / table / cabinet ...) live in the system room calibration and are only surfaced by
 * the native SDK. For the one room this demo lives in we exported that calibration once, baked it
 * into `public/models/microduck/room/room.json`, and at runtime only need to find where the baked
 * world is relative to the viewer's local-floor origin (yaw + translation around the vertical axis).
 * That is solved by matching the live floor/ceiling boundary + wall segments from plane-detection
 * against the baked ones (brute-force yaw search, then ICP refinement).
 */
export interface BakedFurniture {
  label: string;
  raw?: string;
  cx: number;
  cz: number;
  bottom: number;
  top: number;
  width: number;
  depth: number;
  height: number;
  /** 4 corners in baked world XZ, interleaved [x0, z0, ...] */
  poly: number[];
}

export interface BakedWall {
  label: string;
  raw?: string;
  ax: number;
  az: number;
  bx: number;
  bz: number;
  minY: number;
  maxY: number;
}

export interface BakedRoomData {
  version: number;
  source?: string;
  /** Y of the calibrated floor plane in baked world coords */
  floorY: number;
  ceilingY: number;
  floorCentroid: [number, number];
  /** floor outline in baked world XZ, interleaved [x0, z0, ...] */
  floorPoly: number[];
  furniture: BakedFurniture[];
  /** wall-mounted / non-walkable boxes kept only for the holographic room view */
  fixtures: BakedFurniture[];
  walls: BakedWall[];
  windows: BakedWall[];
}

/** maps a baked world point to the target frame: p' = rotY(yaw) * (mirror ? (-x, z) : (x, z)) + (tx, tz) */
export interface BakedTransform {
  yaw: number;
  tx: number;
  tz: number;
  /** vertical shift added after floor normalisation (live floor plane height) */
  dy?: number;
  /** orientation-reversing fit (PICO room calibration quaternions follow Unity's left-handed frame,
   *  so the baked layout can be a mirror image of the WebXR right-handed frame) */
  mirror?: boolean;
}

export interface AlignResult {
  yaw: number;
  tx: number;
  tz: number;
  /** true when the baked layout had to be mirrored to match the live plane-detection frame */
  mirror: boolean;
  /** RMS nearest-neighbour distance from live outline samples to the transformed baked outline (m) */
  rms: number;
  /** fraction of live outline samples landing within 0.12 m of the transformed baked outline */
  coverage: number;
  /** floor-boundary metrics: baked floor -> live floor */
  floorRms: number;
  floorCoverage: number;
  /** floor-boundary metrics: live floor -> baked floor */
  reverseRms: number;
  reverseCoverage: number;
  samples: number;
}

export interface FloorFit {
  yaw: number;
  tx: number;
  tz: number;
  bestYaw: number;
  coarseScore: number;
  floorRms: number;
  floorCoverage: number;
  reverseRms: number;
  reverseCoverage: number;
  pairs: number;
}

export interface AlignDiag {
  floorVerts: number;
  liveFloorVerts: number;
  walls: number;
  direct: FloorFit | null;
  mirror: FloorFit | null;
  wallRms?: number | null;
  wallCoverage?: number | null;
}

type P2 = [number, number];

/** rotate (x, z) about +Y by `yaw` (same convention as THREE.Object3D.rotation.y) */
export function rotateY(x: number, z: number, yaw: number): P2 {
  const c = Math.cos(yaw), s = Math.sin(yaw);
  return [x * c + z * s, -x * s + z * c];
}

/** apply a baked -> target rigid (or mirrored) transform to a world XZ point */
export function applyTransform(x: number, z: number, tr: BakedTransform): P2 {
  const [rx, rz] = rotateY(tr.mirror ? -x : x, z, tr.yaw);
  return [rx + tr.tx, rz + tr.tz];
}

export function normalizeAngle(a: number): number {
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

function sampleSegment(ax: number, az: number, bx: number, bz: number, step: number, out: P2[]): void {
  const len = Math.hypot(bx - ax, bz - az);
  const n = Math.max(1, Math.ceil(len / step));
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    out.push([ax + (bx - ax) * t, az + (bz - az) * t]);
  }
}

export function samplePolyBoundary(poly: number[], step: number, out: P2[] = []): P2[] {
  const n = poly.length / 2;
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    sampleSegment(poly[i * 2], poly[i * 2 + 1], poly[j * 2], poly[j * 2 + 1], step, out);
  }
  return out;
}

function sampleWalls(walls: { ax: number; az: number; bx: number; bz: number }[], step: number): P2[] {
  const out: P2[] = [];
  for (const w of walls) sampleSegment(w.ax, w.az, w.bx, w.bz, step, out);
  return out;
}

function polyCentroid(poly: number[]): P2 {
  const n = poly.length / 2;
  let a = 0, cx = 0, cz = 0;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = poly[i * 2], zi = poly[i * 2 + 1];
    const xj = poly[j * 2], zj = poly[j * 2 + 1];
    const cr = xj * zi - xi * zj;
    a += cr;
    cx += (xj + xi) * cr;
    cz += (zj + zi) * cr;
  }
  if (Math.abs(a) < 1e-9) {
    let sx = 0, sz = 0;
    for (let i = 0; i < n; i++) {
      sx += poly[i * 2];
      sz += poly[i * 2 + 1];
    }
    return [sx / n, sz / n];
  }
  return [cx / (3 * a), cz / (3 * a)];
}

function nearestDist2(pts: P2[], x: number, z: number): number {
  let best = Infinity;
  for (let i = 0; i < pts.length; i++) {
    const dx = pts[i][0] - x, dz = pts[i][1] - z;
    const d = dx * dx + dz * dz;
    if (d < best) best = d;
  }
  return best;
}

function symmetricChamfer(bakedAll: P2[], liveAll: P2[], yaw: number, cb: P2, cl: P2): number {
  const c = Math.cos(yaw), s = Math.sin(yaw);
  // rotate baked around its floor centroid, then move centroid onto the live floor centroid
  const moved: P2[] = bakedAll.map(([x, z]) => {
    const dx = x - cb[0], dz = z - cb[1];
    return [dx * c + dz * s + cl[0], -dx * s + dz * c + cl[1]];
  });
  let sumAB = 0, sumBA = 0;
  for (let i = 0; i < moved.length; i++) sumAB += Math.sqrt(nearestDist2(liveAll, moved[i][0], moved[i][1]));
  for (let i = 0; i < liveAll.length; i++) sumBA += Math.sqrt(nearestDist2(moved, liveAll[i][0], liveAll[i][1]));
  // cap outliers so a partial wall set doesn't dominate
  return sumAB / moved.length + sumBA / liveAll.length;
}

/** Kabsch 2D rigid fit (rotation + translation, no scale) mapping a -> b, with THREE yaw convention */
function fitRigid(pairs: { a: P2; b: P2 }[]): { yaw: number; tx: number; tz: number } {
  let ax = 0, az = 0, bx = 0, bz = 0;
  for (const p of pairs) {
    ax += p.a[0]; az += p.a[1]; bx += p.b[0]; bz += p.b[1];
  }
  const n = pairs.length;
  ax /= n; az /= n; bx /= n; bz /= n;
  let dot = 0, cross = 0;
  for (const p of pairs) {
    const pax = p.a[0] - ax, paz = p.a[1] - az;
    const pbx = p.b[0] - bx, pbz = p.b[1] - bz;
    dot += pax * pbx + paz * pbz;
    cross += pbx * paz - pbz * pax;
  }
  const yaw = Math.atan2(cross, dot);
  const [rx, rz] = rotateY(ax, az, yaw);
  return { yaw, tx: bx - rx, tz: bz - rz };
}

function boundaryMetrics(src: P2[], dst: P2[]): { rms: number; coverage: number } {
  let sq = 0;
  let cov = 0;
  for (let i = 0; i < src.length; i++) {
    const d = Math.sqrt(nearestDist2(dst, src[i][0], src[i][1]));
    sq += d * d;
    if (d < 0.12) cov++;
  }
  return { rms: Math.sqrt(sq / Math.max(1, src.length)), coverage: cov / Math.max(1, src.length) };
}

/**
 * Fit a source floor boundary onto a target floor boundary: 2 degree coarse yaw search around the
 * polygon centroids, then ICP refinement on the boundary samples. Only the floor is used — it is
 * the one closed shape both PICO room calibration and WebXR plane-detection agree on.
 */
function fitFloor(srcPoly: number[], srcSamples: P2[], dstPoly: number[], dstSamples: P2[]): FloorFit {
  const cs = polyCentroid(srcPoly);
  const cd = polyCentroid(dstPoly);
  const STEPS = 180;
  let bestYaw = 0;
  let bestScore = Infinity;
  for (let k = 0; k < STEPS; k++) {
    const yaw = (k / STEPS) * Math.PI * 2;
    const sc = symmetricChamfer(srcSamples, dstSamples, yaw, cs, cd);
    if (sc < bestScore) {
      bestScore = sc;
      bestYaw = yaw;
    }
  }
  const [rcx, rcz] = rotateY(cs[0], cs[1], bestYaw);
  const tr: BakedTransform = { yaw: bestYaw, tx: cd[0] - rcx, tz: cd[1] - rcz };
  let pairs = 0;
  const GATE = 0.24;
  for (let iter = 0; iter < 40; iter++) {
    const moved = srcSamples.map(([x, z]) => applyTransform(x, z, tr));
    const prs: { a: P2; b: P2 }[] = [];
    for (let i = 0; i < srcSamples.length; i++) {
      let bd = GATE * GATE, bj = -1;
      const mx = moved[i][0], mz = moved[i][1];
      for (let j = 0; j < dstSamples.length; j++) {
        const dx = dstSamples[j][0] - mx, dz = dstSamples[j][1] - mz;
        const d = dx * dx + dz * dz;
        if (d < bd) {
          bd = d;
          bj = j;
        }
      }
      if (bj >= 0) prs.push({ a: srcSamples[i], b: dstSamples[bj] });
    }
    for (let j = 0; j < dstSamples.length; j++) {
      let bd = GATE * GATE, bi = -1;
      const lx = dstSamples[j][0], lz = dstSamples[j][1];
      for (let i = 0; i < moved.length; i++) {
        const dx = lx - moved[i][0], dz = lz - moved[i][1];
        const d = dx * dx + dz * dz;
        if (d < bd) {
          bd = d;
          bi = i;
        }
      }
      if (bi >= 0) prs.push({ a: srcSamples[bi], b: dstSamples[j] });
    }
    pairs = prs.length;
    if (prs.length < 12) break;
    const next = fitRigid(prs);
    const dYaw = Math.abs(normalizeAngle(next.yaw - tr.yaw));
    const dPos = Math.hypot(next.tx - tr.tx, next.tz - tr.tz);
    tr.yaw = next.yaw;
    tr.tx = next.tx;
    tr.tz = next.tz;
    if (dYaw < 1e-4 && dPos < 1e-4) break;
  }
  const movedFinal = srcSamples.map(([x, z]) => applyTransform(x, z, tr));
  const fwd = boundaryMetrics(movedFinal, dstSamples);
  const rev = boundaryMetrics(dstSamples, movedFinal);
  return {
    yaw: normalizeAngle(tr.yaw),
    tx: tr.tx,
    tz: tr.tz,
    bestYaw,
    coarseScore: bestScore,
    floorRms: fwd.rms,
    floorCoverage: fwd.coverage,
    reverseRms: rev.rms,
    reverseCoverage: rev.coverage,
    pairs
  };
}

const FLOOR_ACCEPT = { rms: 0.09, coverage: 0.7 };

function floorFitAccepted(f: FloorFit): boolean {
  return (
    f.floorRms < FLOOR_ACCEPT.rms &&
    f.floorCoverage > FLOOR_ACCEPT.coverage &&
    f.reverseRms < FLOOR_ACCEPT.rms &&
    f.reverseCoverage > FLOOR_ACCEPT.coverage
  );
}

/**
 * Register the baked room onto the live WebXR local-floor frame.
 * Tries the direct (orientation-preserving) fit first and the mirrored fit second, because the
 * PICO room-calibration dump uses Unity-style quaternions (left-handed) while WebXR is right-handed.
 */
export function alignBakedToLiveDetailed(
  baked: BakedRoomData,
  liveFloorPoly: number[] | null | undefined,
  liveWalls: { ax: number; az: number; bx: number; bz: number }[]
): { result: AlignResult | null; diag: AlignDiag } {
  const diag: AlignDiag = {
    floorVerts: baked.floorPoly.length / 2,
    liveFloorVerts: liveFloorPoly ? liveFloorPoly.length / 2 : 0,
    walls: liveWalls.length,
    direct: null,
    mirror: null
  };
  if (!liveFloorPoly || liveFloorPoly.length < 6) return { result: null, diag };
  const bakedFloor = samplePolyBoundary(baked.floorPoly, 0.1);
  const liveFloor = samplePolyBoundary(liveFloorPoly, 0.1);
  if (bakedFloor.length < 12 || liveFloor.length < 12) return { result: null, diag };

  const direct = fitFloor(baked.floorPoly, bakedFloor, liveFloorPoly, liveFloor);
  diag.direct = direct;
  const mirroredPoly = baked.floorPoly.map((v, i) => (i % 2 === 0 ? -v : v));
  const mirroredSamples = samplePolyBoundary(mirroredPoly, 0.1);
  const mirror = fitFloor(mirroredPoly, mirroredSamples, liveFloorPoly, liveFloor);
  diag.mirror = mirror;

  const okDirect = floorFitAccepted(direct);
  const okMirror = floorFitAccepted(mirror);
  if (!okDirect && !okMirror) return { result: null, diag };
  const score = (f: FloorFit): number => f.floorRms + f.reverseRms;
  const useMirror = okMirror && (!okDirect || score(mirror) < score(direct) - 0.005);
  const pick = useMirror ? mirror : direct;
  const tr: BakedTransform = { yaw: pick.yaw, tx: pick.tx, tz: pick.tz, mirror: useMirror };

  // combined (floor + walls) fitness for reporting / debugging
  const bakedAll = bakedFloor.concat(sampleWalls(baked.walls, 0.2));
  const liveAll = liveFloor.concat(sampleWalls(liveWalls, 0.2));
  const movedAll = bakedAll.map(([x, z]) => applyTransform(x, z, tr));
  const allM = boundaryMetrics(movedAll, liveAll);
  const wallOnly = boundaryMetrics(sampleWalls(baked.walls, 0.2).map(([x, z]) => applyTransform(x, z, tr)), sampleWalls(liveWalls, 0.2));
  diag.wallRms = wallOnly.rms;
  diag.wallCoverage = wallOnly.coverage;

  return {
    result: {
      yaw: pick.yaw,
      tx: pick.tx,
      tz: pick.tz,
      mirror: useMirror,
      rms: allM.rms,
      coverage: allM.coverage,
      floorRms: pick.floorRms,
      floorCoverage: pick.floorCoverage,
      reverseRms: pick.reverseRms,
      reverseCoverage: pick.reverseCoverage,
      samples: liveAll.length
    },
    diag
  };
}

export function alignBakedToLive(
  baked: BakedRoomData,
  liveFloorPoly: number[] | null | undefined,
  liveWalls: { ax: number; az: number; bx: number; bz: number }[]
): AlignResult | null {
  return alignBakedToLiveDetailed(baked, liveFloorPoly, liveWalls).result;
}

export async function loadBakedRoom(url: string): Promise<BakedRoomData | null> {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error(`room data ${res.status}`);
  const data = (await res.json()) as BakedRoomData;
  if (!data || !Array.isArray(data.floorPoly) || data.floorPoly.length < 6 || !Array.isArray(data.furniture)) {
    throw new Error("room data malformed");
  }
  return data;
}