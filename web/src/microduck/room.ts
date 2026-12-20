/**
 * Room understanding for the Microduck MR demo.
 *
 * Consumes the real WebXR plane-detection data that PICO Browser exposes
 * (`XRFrame.detectedPlanes`, supported since PICO OS 5/6 Chromium builds) and turns it into a
 * small, game-usable room model in three.js world coordinates (the same `local-floor` frame the
 * duck lives in):
 *   - furniture surfaces: horizontal polygons facing up, above the floor (table / bed / sofa / ...)
 *   - walls: vertical planes, kept as thin oriented boxes on the floor plane
 *   - floor: implicit plane y = 0 (local-floor)
 *
 * NOTE on coordinate conversion: the sim (MuJoCo) frame is (x, y, z-up) while three.js is
 * (X = sim.y, Y = sim.z, Z = sim.x). Everything in this file is THREE coordinates; main.ts converts
 * at the boundary (sim x -> three z, sim y -> three x).
 */
import * as THREE from "three";
import { applyTransform, type BakedRoomData, type BakedTransform } from "./roomAlign";

export interface RoomSurface {
  id: number;
  kind: "furniture";
  /** normalized semantic label: table / bed / couch / sofa / chair / cabinet / other / surface */
  label: string;
  /** top surface height (three Y, metres above local-floor) */
  y: number;
  /** bottom of the solid (three Y); undefined = legacy top-only plane, treated as floor-standing */
  bottom?: number;
  /** world XZ polygon, interleaved [x0, z0, x1, z1, ...] */
  poly: number[];
  cx: number;
  cz: number;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  area: number;
}

/** non-walkable baked box kept for the room view only (e.g. wall-mounted screen) */
export interface RoomFixture {
  label: string;
  cx: number;
  cz: number;
  bottom: number;
  top: number;
  poly: number[];
}

export interface RoomWall {
  id: number;
  label: string;
  /** centre of the wall segment on the floor plane */
  cx: number;
  cz: number;
  /** unit tangent along the wall (XZ) */
  ux: number;
  uz: number;
  /** unit horizontal normal (XZ) */
  nx: number;
  nz: number;
  halfLen: number;
  halfThick: number;
  minY: number;
  maxY: number;
  /** 4 bottom/top corners for rendering: [x0,z0,x1,z1] (the two ends of the wall centre line) */
  ends: [number, number, number, number];
}

export type RoomHitKind = "floor" | "furniture" | "wall";

export interface RoomHit {
  t: number;
  p: THREE.Vector3;
  kind: RoomHitKind;
  surface?: RoomSurface;
  wall?: RoomWall;
}

// ------------------------------------------------------------------ 2D polygon helpers

export function polyArea(poly: number[]): number {
  let a = 0;
  const n = poly.length / 2;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    a += (poly[j * 2] * poly[i * 2 + 1]) - (poly[i * 2] * poly[j * 2 + 1]);
  }
  return Math.abs(a) * 0.5;
}

export function pointInPoly(poly: number[], x: number, z: number): boolean {
  let inside = false;
  const n = poly.length / 2;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = poly[i * 2], zi = poly[i * 2 + 1];
    const xj = poly[j * 2], zj = poly[j * 2 + 1];
    const intersect = zi > z !== zj > z && x < ((xj - xi) * (z - zi)) / (zj - zi) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

export function distToPolyEdges(poly: number[], x: number, z: number): number {
  let best = Infinity;
  const n = poly.length / 2;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const ax = poly[j * 2], az = poly[j * 2 + 1];
    const bx = poly[i * 2], bz = poly[i * 2 + 1];
    const dx = bx - ax, dz = bz - az;
    const l2 = dx * dx + dz * dz;
    let t = l2 > 1e-12 ? ((x - ax) * dx + (z - az) * dz) / l2 : 0;
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    const d = Math.hypot(x - (ax + dx * t), z - (az + dz * t));
    if (d < best) best = d;
  }
  return best;
}

/** inside polygon or within `margin` of its boundary */
export function containsXZ(poly: number[], x: number, z: number, margin = 0): boolean {
  if (pointInPoly(poly, x, z)) return true;
  return margin > 0 && distToPolyEdges(poly, x, z) <= margin;
}

function centroidOf(poly: number[]): { cx: number; cz: number } {
  let cx = 0, cz = 0;
  const n = poly.length / 2;
  for (let i = 0; i < n; i++) {
    cx += poly[i * 2];
    cz += poly[i * 2 + 1];
  }
  return { cx: cx / Math.max(1, n), cz: cz / Math.max(1, n) };
}

/** convex hull (monotone chain) of interleaved [x,z,...] points, flat array in CCW order */
export function convexHull(points: number[]): number[] {
  const n = points.length / 2;
  if (n < 3) return points.slice();
  const order = Array.from({ length: n }, (_, i) => i).sort(
    (a, b) => points[a * 2] - points[b * 2] || points[a * 2 + 1] - points[b * 2 + 1]
  );
  const cross = (o: number, a: number, b: number): number =>
    (points[a * 2] - points[o * 2]) * (points[b * 2 + 1] - points[o * 2 + 1]) -
    (points[a * 2 + 1] - points[o * 2 + 1]) * (points[b * 2] - points[o * 2]);
  const lower: number[] = [];
  for (const i of order) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], i) <= 0) lower.pop();
    lower.push(i);
  }
  const upper: number[] = [];
  for (let k = order.length - 1; k >= 0; k--) {
    const i = order[k];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], i) <= 0) upper.pop();
    upper.push(i);
  }
  lower.pop();
  upper.pop();
  const out: number[] = [];
  for (const i of lower.concat(upper)) out.push(points[i * 2], points[i * 2 + 1]);
  return out;
}

// hit-test-derived surfaces (PICO WebXR plane detection only reports walls/floor/ceiling, so table
// and bed tops are learned from the viewer hit-test point, which the runtime does place on furniture)
const HIT_BASE_HALF = 0.36; // footprint around the very first observed point (metres)
const HIT_BUFFER = 0.12; // growth margin around further observed points
const HIT_MIN_Y = 0.08;
const HIT_MAX_Y = 1.7;

// ------------------------------------------------------------------ room model

interface PlaneEntry {
  id: number;
  kind: "furniture" | "wall" | "ignored";
  label: string;
  /** short human-readable reason for the classification (debug) */
  reason: string;
  /** raw numbers for debugging what the runtime actually sends */
  detail: Record<string, unknown>;
  surface?: RoomSurface;
  wall?: RoomWall;
  /** floor plane outline (three XZ) and height — kept for baked-room alignment */
  floorPoly?: number[];
  floorY?: number;
}

interface HitCluster {
  id: number;
  /** surface height (metres); fixed to the first observation of the cluster */
  y: number;
  /** anchor points observed outside the already padded hull, interleaved [x, z, ...] */
  anchors: number[];
  surface: RoomSurface;
}

export interface HitObservation {
  updated: boolean;
  surface: RoomSurface | null;
}

export class RoomModel {
  /** scanned furniture tops from plane detection (none on PICO today, kept for other runtimes) */
  furniture: RoomSurface[] = [];
  /** furniture tops learned from hit-test points (bed / table / desk tops etc.) */
  hitSurfaces: RoomSurface[] = [];
  walls: RoomWall[] = [];
  floorPlanes = 0;
  otherPlanes = 0;
  totalPlanes = 0;
  /** raw semantic label histogram (for debugging what PICO sends) */
  rawLabels: Record<string, number> = {};
  /** properties exposed by the runtime's XRPlane objects (debug: discover vendor extensions) */
  planeProps: string[] = [];
  planeProtoKeys: string[] = [];
  /** increments whenever the surface/wall set changes (RoomView rebuild trigger) */
  version = 0;
  /** true when the room is the baked layout from the PICO room calibration (authoritative) */
  bakedActive = false;
  /** transform + fitness that placed the baked layout into the current frame (debug) */
  bakedInfo: Record<string, unknown> | null = null;
  /** baked non-walkable boxes (Screen etc.) for rendering only */
  fixtures: RoomFixture[] = [];
  /** baked floor outline in the current frame (three XZ) */
  bakedFloorPoly: number[] = [];
  /** live plane-detection floor outlines + height (three XZ), used to register the baked room */
  liveFloorPolys: number[][] = [];
  liveFloorY: number | null = null;

  private entries = new Map<XRPlane, PlaneEntry>();
  private hitClusters: HitCluster[] = [];
  private seq = 1;
  private synthetic = false;

  /** all standable raised surfaces: plane-detected furniture + hit-test-learned tops */
  get surfaces(): RoomSurface[] {
    return this.hitSurfaces.length ? this.furniture.concat(this.hitSurfaces) : this.furniture;
  }

  clear(): void {
    if (
      this.entries.size ||
      this.furniture.length ||
      this.walls.length ||
      this.totalPlanes ||
      this.hitClusters.length ||
      this.bakedActive ||
      this.fixtures.length
    ) {
      this.version++;
    }
    this.entries.clear();
    this.furniture = [];
    this.hitSurfaces = [];
    this.hitClusters = [];
    this.walls = [];
    this.floorPlanes = 0;
    this.otherPlanes = 0;
    this.totalPlanes = 0;
    this.rawLabels = {};
    this.planeProps = [];
    this.planeProtoKeys = [];
    this.synthetic = false;
    this.bakedActive = false;
    this.bakedInfo = null;
    this.fixtures = [];
    this.bakedFloorPoly = [];
    this.liveFloorPolys = [];
    this.liveFloorY = null;
  }

  get empty(): boolean {
    return this.furniture.length === 0 && this.hitSurfaces.length === 0 && this.walls.length === 0;
  }

  /**
   * Ingest the frame's detected planes. Cheap enough to call every XR frame:
   * known planes are looked up by identity; new planes are parsed once (their pose/polygon is
   * stable for the lifetime of the XRPlane object — PICO updates identity when a plane changes).
   */
  update(planes: XRPlaneSet | Iterable<XRPlane> | null | undefined, frame: XRFrame, refSpace: XRReferenceSpace): boolean {
    if (this.bakedActive) return false; // baked layout is authoritative once registered
    if (!planes) {
      if (this.totalPlanes !== 0 || this.entries.size !== 0) this.clear();
      return false;
    }
    const seen = new Set<XRPlane>();
    let changed = false;
    let total = 0;
    for (const plane of planes as Iterable<XRPlane>) {
      total++;
      seen.add(plane);
      if (this.entries.has(plane)) continue;
      changed = true;
      const entry = this.parsePlane(plane, frame, refSpace);
      this.entries.set(plane, entry);
    }
    for (const plane of Array.from(this.entries.keys())) {
      if (!seen.has(plane)) {
        this.entries.delete(plane);
        changed = true;
      }
    }
    if (changed || total !== this.totalPlanes) {
      this.totalPlanes = total;
      this.rebuild();
      if (this.synthetic) this.synthetic = false;
      this.version++;
    }
    return changed;
  }

  private rebuild(): void {
    const furniture: RoomSurface[] = [];
    const walls: RoomWall[] = [];
    const floorPolys: number[][] = [];
    let floorYSum = 0;
    let floor = 0, other = 0;
    const labels: Record<string, number> = {};
    for (const e of this.entries.values()) {
      labels[e.label] = (labels[e.label] ?? 0) + 1;
      if (e.kind === "furniture" && e.surface) furniture.push(e.surface);
      else if (e.kind === "wall" && e.wall) walls.push(e.wall);
      else if (e.kind === "ignored" && e.label === "floor") {
        floor++;
        if (e.floorPoly && e.floorPoly.length >= 6) {
          floorPolys.push(e.floorPoly);
          floorYSum += e.floorY ?? 0;
        }
      } else other++;
    }
    this.furniture = furniture;
    this.walls = walls;
    this.floorPlanes = floor;
    this.otherPlanes = other;
    this.rawLabels = labels;
    this.liveFloorPolys = floorPolys;
    this.liveFloorY = floorPolys.length ? floorYSum / floorPolys.length : null;
  }

  private parsePlane(plane: XRPlane, frame: XRFrame, refSpace: XRReferenceSpace): PlaneEntry {
    const anyP = plane as unknown as {
      planeSpace?: XRSpace;
      transform?: XRSpace;
      orientation?: string | null;
      polygon?: Iterable<{ x: number; y: number; z: number }>;
      semanticLabel?: string | null;
    };
    const id = this.seq++;
    if (!this.planeProps.length) {
      try {
        this.planeProps = Object.keys(plane);
        const proto = Object.getPrototypeOf(plane);
        this.planeProtoKeys = proto ? Object.getOwnPropertyNames(proto) : [];
      } catch {
        // ignore
      }
    }
    const tagRaw = anyP.semanticLabel;
    const rawLabel = typeof tagRaw === "string" && tagRaw ? tagRaw.toLowerCase() : "other";
    const detail: Record<string, unknown> = {
      rawTag: tagRaw === undefined ? "(undefined)" : tagRaw,
      orientation: anyP.orientation === undefined ? "(undefined)" : anyP.orientation
    };
    const r3 = (v: number): number => Math.round(v * 1000) / 1000;
    const done = (kind: PlaneEntry["kind"], label: string, reason: string): PlaneEntry => {
      detail.reason = reason;
      return { id, kind, label, reason, detail };
    };
    const space = anyP.planeSpace ?? anyP.transform;
    if (!space) return done("ignored", rawLabel, "no planeSpace/transform");
    let pose: XRPose | null = null;
    try {
      pose = frame.getPose(space, refSpace) ?? null;
    } catch {
      pose = null;
    }
    if (!pose) return done("ignored", rawLabel, "frame.getPose returned null");
    const mat = new THREE.Matrix4().fromArray(pose.transform.matrix as unknown as number[]);
    const pts: number[] = [];
    const ys: number[] = [];
    let ySum = 0, n = 0;
    const v3 = new THREE.Vector3();
    if (anyP.polygon) {
      for (const v of anyP.polygon) {
        v3.set(v.x, v.y ?? 0, v.z).applyMatrix4(mat);
        pts.push(v3.x, v3.z);
        ys.push(v3.y);
        ySum += v3.y;
        n++;
      }
    }
    if (n < 3) return done("ignored", rawLabel, `polygon verts=${n}`);
    const yAvg = ySum / n;
    const normal = new THREE.Vector3(0, 1, 0).transformDirection(mat);
    const orientRaw = anyP.orientation;
    // PICO sends "Horizontal" / "Vertical" (capitalised) — normalise before comparing
    const orient = typeof orientRaw === "string" ? orientRaw.toLowerCase() : "";
    const horizontal = orient ? orient === "horizontal" : Math.abs(normal.y) > 0.8;
    const area = polyArea(pts);
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (let i = 0; i < pts.length; i += 2) {
      minX = Math.min(minX, pts[i]);
      maxX = Math.max(maxX, pts[i]);
      minZ = Math.min(minZ, pts[i + 1]);
      maxZ = Math.max(maxZ, pts[i + 1]);
    }
    let minY = Infinity, maxY = -Infinity;
    for (const y of ys) {
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);
    }
    detail.verts = n;
    detail.y = r3(yAvg);
    detail.area = r3(area);
    detail.normal = [r3(normal.x), r3(normal.y), r3(normal.z)];
    detail.minY = r3(minY);
    detail.maxY = r3(maxY);
    detail.bbox = [r3(minX), r3(Math.max(minX, maxX)), r3(minZ), r3(Math.max(minZ, maxZ))];

    if (horizontal) {
      if (normal.y < -0.2) {
        // faces down: ceiling / under-side of something — not usable
        return done("ignored", rawLabel === "other" ? "ceiling?" : rawLabel, "faces down");
      }
      if (yAvg < 0.06) {
        // the real floor: we already live on local-floor y = 0; keep its outline for baked alignment
        return { ...done("ignored", "floor", "floor height"), floorPoly: pts, floorY: yAvg };
      }
      if (area < 0.035) return done("ignored", rawLabel, "area<0.035");
      if (yAvg > 1.9) return done("ignored", rawLabel, "y>1.9");
      const { cx, cz } = centroidOf(pts);
      const label = rawLabel === "floor" ? "surface" : rawLabel;
      const surface: RoomSurface = {
        id,
        kind: "furniture",
        label,
        y: yAvg,
        poly: pts,
        cx,
        cz,
        minX,
        maxX,
        minZ,
        maxZ,
        area
      };
      return { ...done("furniture", label, "horizontal top"), surface };
    }

    // ---- vertical-ish plane -> wall collider
    const hLen = Math.hypot(normal.x, normal.z);
    if (hLen < 0.35) {
      // sloped plane: not modelled
      return done("ignored", rawLabel, `sloped hLen=${r3(hLen)}`);
    }
    const nx = normal.x / hLen, nz = normal.z / hLen;
    // tangent perpendicular to the horizontal normal
    const ux = nz, uz = -nx;
    const { cx, cz } = centroidOf(pts);
    let minS = Infinity, maxS = -Infinity;
    for (let i = 0; i < pts.length; i += 2) {
      const s = (pts[i] - cx) * ux + (pts[i + 1] - cz) * uz;
      minS = Math.min(minS, s);
      maxS = Math.max(maxS, s);
    }
    const halfLen = (maxS - minS) / 2;
    if (halfLen < 0.15 || maxY - minY < 0.15) {
      return done("ignored", rawLabel, `small wall halfLen=${r3(halfLen)} h=${r3(maxY - minY)}`);
    }
    const midS = (minS + maxS) / 2;
    const wcx = cx + ux * midS;
    const wcz = cz + uz * midS;
    const halfThick = 0.035;
    const wall: RoomWall = {
      id,
      label: rawLabel,
      cx: wcx,
      cz: wcz,
      ux,
      uz,
      nx,
      nz,
      halfLen,
      halfThick,
      minY: Math.max(0, minY),
      maxY,
      ends: [wcx - ux * halfLen, wcz - uz * halfLen, wcx + ux * halfLen, wcz + uz * halfLen]
    };
    return { ...done("wall", rawLabel, "vertical plane"), wall };
  }

  // ------------------------------------------------------------------ baked room (PICO room calibration)

  /**
   * Install the baked room layout exported from PICO's room calibration (bed / table / cabinet
   * boxes, real + virtual walls, floor outline), transformed into the current frame:
   *   live XZ = rotY(yaw) · baked XZ + (tx, tz)
   *   live Y  = baked Y - calibrated floor height + dy
   * Heights are re-zeroed to the calibrated floor, so the duck's local-floor y = 0 is the floor.
   */
  setBakedRoom(
    data: BakedRoomData,
    tr: BakedTransform & { rms?: number | null; coverage?: number | null }
  ): void {
    this.clear();
    const floorY = data.floorY;
    const dy = tr.dy ?? 0;
    const r4 = (v: number): number => Math.round(v * 1e4) / 1e4;
    const yOf = (y: number): number => r4(y - floorY + dy);
    const xf = (x: number, z: number): [number, number] => applyTransform(x, z, tr);

    const furniture: RoomSurface[] = [];
    for (const f of data.furniture) {
      const poly: number[] = [];
      for (let i = 0; i < f.poly.length; i += 2) {
        const [x, z] = xf(f.poly[i], f.poly[i + 1]);
        poly.push(r4(x), r4(z));
      }
      const [cx, cz] = xf(f.cx, f.cz);
      let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
      for (let i = 0; i < poly.length; i += 2) {
        minX = Math.min(minX, poly[i]);
        maxX = Math.max(maxX, poly[i]);
        minZ = Math.min(minZ, poly[i + 1]);
        maxZ = Math.max(maxZ, poly[i + 1]);
      }
      furniture.push({
        id: this.seq++,
        kind: "furniture",
        label: f.label,
        y: yOf(f.top),
        bottom: yOf(f.bottom),
        poly,
        cx: r4(cx),
        cz: r4(cz),
        minX,
        maxX,
        minZ,
        maxZ,
        area: polyArea(poly)
      });
    }

    const fixtures: RoomFixture[] = [];
    for (const f of data.fixtures ?? []) {
      const poly: number[] = [];
      for (let i = 0; i < f.poly.length; i += 2) {
        const [x, z] = xf(f.poly[i], f.poly[i + 1]);
        poly.push(r4(x), r4(z));
      }
      const [cx, cz] = xf(f.cx, f.cz);
      fixtures.push({ label: f.label, cx: r4(cx), cz: r4(cz), bottom: yOf(f.bottom), top: yOf(f.top), poly });
    }

    const walls: RoomWall[] = [];
    for (const w of data.walls ?? []) {
      const [ax, az] = xf(w.ax, w.az);
      const [bx, bz] = xf(w.bx, w.bz);
      const dx = bx - ax, dz = bz - az;
      const len = Math.hypot(dx, dz);
      if (len < 1e-4) continue;
      const ux = dx / len, uz = dz / len;
      walls.push({
        id: this.seq++,
        label: w.label,
        cx: r4((ax + bx) / 2),
        cz: r4((az + bz) / 2),
        ux,
        uz,
        nx: uz,
        nz: -ux,
        halfLen: len / 2,
        halfThick: w.label === "virtualwall" ? 0.02 : 0.035,
        minY: yOf(w.minY),
        maxY: yOf(w.maxY),
        ends: [r4(ax), r4(az), r4(bx), r4(bz)]
      });
    }

    const floorPoly: number[] = [];
    for (let i = 0; i < data.floorPoly.length; i += 2) {
      const [x, z] = xf(data.floorPoly[i], data.floorPoly[i + 1]);
      floorPoly.push(r4(x), r4(z));
    }

    this.furniture = furniture;
    this.walls = walls;
    this.fixtures = fixtures;
    this.bakedFloorPoly = floorPoly;
    this.hitSurfaces = [];
    this.hitClusters = [];
    this.bakedActive = true;
    this.bakedInfo = {
      yaw: r4(tr.yaw),
      yawDeg: Math.round((tr.yaw * 180) / Math.PI * 10) / 10,
      tx: r4(tr.tx),
      tz: r4(tr.tz),
      dy: r4(dy),
      mirror: !!tr.mirror,
      rms: tr.rms ?? null,
      coverage: tr.coverage ?? null
    };
    this.totalPlanes = furniture.length + walls.length + fixtures.length;
    this.floorPlanes = 1;
    this.otherPlanes = fixtures.length;
    const labels: Record<string, number> = {};
    for (const s of furniture) labels[s.label] = (labels[s.label] ?? 0) + 1;
    for (const w of walls) labels[w.label] = (labels[w.label] ?? 0) + 1;
    for (const f of fixtures) labels[f.label] = (labels[f.label] ?? 0) + 1;
    this.rawLabels = labels;
    this.synthetic = false;
    this.version++;
  }

  /** synthetic room for desktop testing / debug: polygons in three XZ + height */
  setSynthetic(spec: {
    furniture?: { label?: string; y: number; poly: number[] }[];
    walls?: { label?: string; ax: number; az: number; bx: number; bz: number; minY?: number; maxY?: number }[];
  }): void {
    this.clear();
    this.synthetic = true;
    for (const f of spec.furniture ?? []) {
      const pts = f.poly.slice();
      const { cx, cz } = centroidOf(pts);
      let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
      for (let i = 0; i < pts.length; i += 2) {
        minX = Math.min(minX, pts[i]);
        maxX = Math.max(maxX, pts[i]);
        minZ = Math.min(minZ, pts[i + 1]);
        maxZ = Math.max(maxZ, pts[i + 1]);
      }
      const label = f.label ?? "surface";
      this.furniture.push({
        id: this.seq++,
        kind: "furniture",
        label,
        y: f.y,
        poly: pts,
        cx,
        cz,
        minX,
        maxX,
        minZ,
        maxZ,
        area: polyArea(pts)
      });
    }
    for (const w of spec.walls ?? []) {
      const dx = w.bx - w.ax, dz = w.bz - w.az;
      const len = Math.hypot(dx, dz);
      if (len < 1e-4) continue;
      const ux = dx / len, uz = dz / len;
      this.walls.push({
        id: this.seq++,
        label: w.label ?? "wall",
        cx: (w.ax + w.bx) / 2,
        cz: (w.az + w.bz) / 2,
        ux,
        uz,
        nx: uz,
        nz: -ux,
        halfLen: len / 2,
        halfThick: 0.035,
        minY: w.minY ?? 0,
        maxY: w.maxY ?? 2.2,
        ends: [w.ax, w.az, w.bx, w.bz]
      });
    }
    this.totalPlanes = this.furniture.length + this.walls.length;
    const labels: Record<string, number> = {};
    for (const s of this.furniture) labels[s.label] = (labels[s.label] ?? 0) + 1;
    for (const w of this.walls) labels[w.label] = (labels[w.label] ?? 0) + 1;
    this.rawLabels = labels;
    this.floorPlanes = 0;
    this.otherPlanes = 0;
    this.version++;
  }

  // ------------------------------------------------------------------ hit-test surface learning

  /**
   * Learn a raised horizontal surface from a hit-test point on real furniture (bed / table / desk ...).
   * Plane detection on PICO Browser only reports the room's walls / floor / ceiling (16 planes, no
   * semantic labels, no furniture), while hit-test does land on furniture tops — so the furniture
   * surfaces the duck can walk on are accumulated from hit-test observations here.
   * The first point seeds a 0.72 m square; later points seen outside the padded hull extend it.
   */
  observeHit(x: number, y: number, z: number): HitObservation {
    if (this.synthetic || this.bakedActive) return { updated: false, surface: null };
    if (!(y > HIT_MIN_Y && y < HIT_MAX_Y)) return { updated: false, surface: null };
    // ignore hits on vertical walls (gaze scanning along a wall face)
    for (const w of this.walls) {
      if (y < w.minY - 0.08 || y > w.maxY + 0.08) continue;
      const rx = x - w.cx, rz = z - w.cz;
      const s = rx * w.ux + rz * w.uz;
      const t = rx * w.nx + rz * w.nz;
      if (Math.abs(s) <= w.halfLen + 0.15 && Math.abs(t) <= w.halfThick + 0.14) {
        return { updated: false, surface: null };
      }
    }
    let cluster: HitCluster | null = null;
    for (const c of this.hitClusters) {
      if (Math.abs(c.y - y) > 0.075) continue;
      if (containsXZ(c.surface.poly, x, z)) return { updated: false, surface: c.surface };
      if (distToPolyEdges(c.surface.poly, x, z) < 0.45) {
        cluster = c;
        break;
      }
    }
    if (!cluster) {
      const id = this.seq++;
      const anchors = [x, z];
      const surface = this.buildHitSurface(id, y, anchors);
      cluster = { id, y, anchors, surface };
      this.hitClusters.push(cluster);
    } else {
      cluster.anchors.push(x, z);
      cluster.surface = this.buildHitSurface(cluster.id, cluster.y, cluster.anchors);
    }
    // merge with any same-height cluster that now overlaps / touches this one
    for (const other of [...this.hitClusters]) {
      if (other === cluster || Math.abs(other.y - cluster.y) > 0.06) continue;
      let touches =
        containsXZ(cluster.surface.poly, other.surface.cx, other.surface.cz) ||
        distToPolyEdges(cluster.surface.poly, other.surface.cx, other.surface.cz) < 0.35;
      for (let i = 0; i < other.anchors.length && !touches; i += 2) {
        if (
          containsXZ(cluster.surface.poly, other.anchors[i], other.anchors[i + 1]) ||
          distToPolyEdges(cluster.surface.poly, other.anchors[i], other.anchors[i + 1]) < 0.35
        ) {
          touches = true;
        }
      }
      if (!touches) continue;
      let keep: HitCluster;
      let drop: HitCluster;
      if (cluster.anchors.length >= other.anchors.length) {
        keep = cluster;
        drop = other;
      } else {
        keep = other;
        drop = cluster;
      }
      keep.anchors.push(...drop.anchors);
      keep.surface = this.buildHitSurface(keep.id, keep.y, keep.anchors);
      this.hitClusters.splice(this.hitClusters.indexOf(drop), 1);
      cluster = keep;
    }
    this.refreshHitSurfaces();
    this.version++;
    return { updated: true, surface: cluster.surface };
  }

  private buildHitSurface(id: number, y: number, anchors: number[]): RoomSurface {
    const cloud: number[] = [];
    const ax = anchors[0], az = anchors[1];
    // base square around the seed point so a single observation still gives a walkable patch
    for (const [sx, sz] of [
      [-1, -1],
      [1, -1],
      [1, 1],
      [-1, 1]
    ]) {
      cloud.push(ax + sx * HIT_BASE_HALF, az + sz * HIT_BASE_HALF);
    }
    // every anchor buffered by a small circle -> convex hull + margin
    const SAMPLES = 10;
    for (let i = 0; i < anchors.length; i += 2) {
      for (let k = 0; k < SAMPLES; k++) {
        const a = (k / SAMPLES) * Math.PI * 2;
        cloud.push(anchors[i] + Math.cos(a) * HIT_BUFFER, anchors[i + 1] + Math.sin(a) * HIT_BUFFER);
      }
    }
    const poly = convexHull(cloud);
    const { cx, cz } = centroidOf(poly);
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (let i = 0; i < poly.length; i += 2) {
      minX = Math.min(minX, poly[i]);
      maxX = Math.max(maxX, poly[i]);
      minZ = Math.min(minZ, poly[i + 1]);
      maxZ = Math.max(maxZ, poly[i + 1]);
    }
    return {
      id,
      kind: "furniture",
      label: "surface",
      y,
      poly,
      cx,
      cz,
      minX,
      maxX,
      minZ,
      maxZ,
      area: polyArea(poly)
    };
  }

  private refreshHitSurfaces(): void {
    this.hitSurfaces = this.hitClusters.map((c) => c.surface);
  }

  // ------------------------------------------------------------------ queries (three coords)

  /** highest furniture surface directly under (x, z), or null */
  topAt(x: number, z: number, margin = 0): RoomSurface | null {
    let best: RoomSurface | null = null;
    for (const s of this.surfaces) {
      if (x < s.minX - margin || x > s.maxX + margin || z < s.minZ - margin || z > s.maxZ + margin) continue;
      if (!containsXZ(s.poly, x, z, margin)) continue;
      if (!best || s.y > best.y) best = s;
    }
    return best;
  }

  /** nearest hit along a ray among furniture tops, walls and the floor plane y = floorY */
  raycast(origin: THREE.Vector3, dir: THREE.Vector3, maxDist: number, floorY = 0): RoomHit | null {
    let best: RoomHit | null = null;
    const consider = (t: number, kind: RoomHitKind, surface?: RoomSurface, wall?: RoomWall): void => {
      if (t <= 0.02 || t > maxDist) return;
      if (best && t >= best.t) return;
      const p = new THREE.Vector3().copy(dir).multiplyScalar(t).add(origin);
      best = { t, p, kind, surface, wall };
    };
    // floor y = floorY
    if (dir.y < -1e-4 && origin.y > floorY) {
      const t = (floorY - origin.y) / dir.y;
      consider(t, "floor");
    }
    // furniture tops (plane-detected + hit-test-learned)
    for (const s of this.surfaces) {
      if (Math.abs(dir.y) < 1e-4) continue;
      const t = (s.y - origin.y) / dir.y;
      if (t <= 0.02 || t > maxDist) continue;
      const px = origin.x + dir.x * t;
      const pz = origin.z + dir.z * t;
      if (px < s.minX - 0.01 || px > s.maxX + 0.01 || pz < s.minZ - 0.01 || pz > s.maxZ + 0.01) continue;
      if (!pointInPoly(s.poly, px, pz)) continue;
      consider(t, "furniture", s);
    }
    // walls (thin oriented boxes)
    for (const w of this.walls) {
      const rx = origin.x - w.cx, rz = origin.z - w.cz;
      const oS = rx * w.ux + rz * w.uz;
      const oT = rx * w.nx + rz * w.nz;
      const dS = dir.x * w.ux + dir.z * w.uz;
      const dT = dir.x * w.nx + dir.z * w.nz;
      const pad = w.halfThick + 0.02;
      const bounds: [number, number, number, number, number, number] = [
        -w.halfLen, w.halfLen,
        -pad, pad,
        w.minY, w.maxY
      ];
      const o = [oS, oT, origin.y];
      const d = [dS, dT, dir.y];
      let tMin = 0.02, tMax = maxDist, ok = true;
      for (let k = 0; k < 3; k++) {
        if (Math.abs(d[k]) < 1e-7) {
          if (o[k] < bounds[k * 2] || o[k] > bounds[k * 2 + 1]) { ok = false; break; }
        } else {
          let t1 = (bounds[k * 2] - o[k]) / d[k];
          let t2 = (bounds[k * 2 + 1] - o[k]) / d[k];
          if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
          if (t1 > tMin) tMin = t1;
          if (t2 < tMax) tMax = t2;
          if (tMin > tMax) { ok = false; break; }
        }
      }
      if (ok) consider(tMin, "wall", undefined, w);
    }
    return best;
  }

  /**
   * Is standing/walking at (x, z) with feet at feetY blocked by a wall or by a raised piece of
   * furniture (other than the surface the duck is currently standing on)?
   */
  obstructed(
    x: number,
    z: number,
    feetY: number,
    radius = 0.085,
    onSurface: RoomSurface | null = null
  ): { type: "wall" | "furniture"; surface?: RoomSurface; wall?: RoomWall } | null {
    for (const w of this.walls) {
      if (feetY + 0.12 > w.maxY) continue;
      const rx = x - w.cx, rz = z - w.cz;
      const s = rx * w.ux + rz * w.uz;
      const t = rx * w.nx + rz * w.nz;
      if (Math.abs(s) <= w.halfLen + radius && Math.abs(t) <= w.halfThick + radius) {
        return { type: "wall", wall: w };
      }
    }
    for (const s of this.surfaces) {
      if (onSurface && s.id === onSurface.id) continue;
      if (s.y <= feetY + 0.085) continue; // low enough to ignore (rug / tiny ledge)
      if (s.bottom !== undefined) {
        // baked solid box: blocks whenever it overlaps the duck's body; only boxes that start
        // above the duck's head are overhead shelves
        if (s.bottom > feetY + 0.9) continue;
      } else if (s.y - feetY > 1.35) {
        continue; // legacy top-only plane: high top treated as overhead shelf
      }
      if (x < s.minX - radius || x > s.maxX + radius || z < s.minZ - radius || z > s.maxZ + radius) continue;
      if (containsXZ(s.poly, x, z, radius)) return { type: "furniture", surface: s };
    }
    return null;
  }

  /** compact debug summary */
  summary(): Record<string, unknown> {
    const r2 = (v: number): number => Math.round(v * 100) / 100;
    return {
      total: this.totalPlanes,
      floor: this.floorPlanes,
      other: this.otherPlanes,
      raw: this.rawLabels,
      baked: {
        active: this.bakedActive,
        ...(this.bakedInfo ?? {}),
        floorVerts: this.bakedFloorPoly.length / 2
      },
      fixtures: this.fixtures.map((f) => ({
        label: f.label,
        top: r2(f.top),
        bottom: r2(f.bottom),
        c: [r2(f.cx), r2(f.cz)]
      })),
      liveFloorPlanes: this.liveFloorPolys.length,
      liveFloorY: this.liveFloorY === null ? null : r2(this.liveFloorY),
      furniture: this.furniture.map((s) => ({
        id: s.id,
        label: s.label,
        y: r2(s.y),
        c: [r2(s.cx), r2(s.cz)],
        area: r2(s.area),
        verts: s.poly.length / 2
      })),
      hit: this.hitSurfaces.map((s) => ({
        id: s.id,
        label: s.label,
        y: r2(s.y),
        c: [r2(s.cx), r2(s.cz)],
        area: r2(s.area),
        verts: s.poly.length / 2,
        poly: s.poly.map(r2)
      })),
      hitClusters: this.hitClusters.map((c) => ({ id: c.id, y: r2(c.y), anchors: c.anchors.length / 2 })),
      walls: this.walls.map((w) => ({
        id: w.id,
        label: w.label,
        c: [r2(w.cx), r2(w.cz)],
        len: r2(w.halfLen * 2),
        y: [r2(w.minY), r2(w.maxY)]
      })),
      planeProps: this.planeProps,
      planeProto: this.planeProtoKeys,
      planes: Array.from(this.entries.values()).map((e) => ({
        id: e.id,
        kind: e.kind,
        label: e.label,
        ...e.detail
      }))
    };
  }
}