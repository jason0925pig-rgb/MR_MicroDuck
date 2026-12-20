/**
 * Holographic view of the room the duck's physics knows about:
 *  - furniture tops (from the baked PICO room calibration, or live plane-detection / hit-test)
 *    get a tinted glass slab + bright outline; baked boxes also show their vertical corner edges
 *  - fixtures (e.g. wall-mounted screen) are drawn as faint magenta boxes
 *  - walls are translucent sheets; virtual walls (room-calibration play boundary) are dimmer
 *  - the baked floor outline is drawn as a faint loop
 */
import * as THREE from "three";
import type { RoomFixture, RoomModel, RoomSurface, RoomWall } from "./room";

function labelColor(label: string): number {
  switch (label) {
    case "bed":
      return 0x34d399;
    case "table":
    case "desk":
      return 0xfbbf24;
    case "couch":
    case "sofa":
    case "chair":
      return 0xa78bfa;
    case "cabinet":
    case "shelf":
      return 0xfb923c;
    case "plant":
      return 0x4ade80;
    case "screen":
    case "window":
      return 0xf472b6;
    default:
      return 0x38bdf8;
  }
}

export class RoomView {
  readonly group = new THREE.Group();
  private version = -1;

  constructor(scene: THREE.Scene) {
    this.group.visible = false;
    scene.add(this.group);
  }

  update(room: RoomModel): void {
    if (room.version === this.version) return;
    this.version = room.version;
    this.disposeChildren();
    if (room.empty && room.fixtures.length === 0 && room.bakedFloorPoly.length < 6) {
      this.group.visible = false;
      return;
    }
    this.group.visible = true;
    for (const s of room.furniture) this.addSurface(s);
    for (const s of room.hitSurfaces) this.addSurface(s);
    for (const f of room.fixtures) this.addFixture(f);
    for (const w of room.walls) this.addWall(w);
    if (room.bakedFloorPoly.length >= 6) this.addFloorOutline(room.bakedFloorPoly);
  }

  private disposeChildren(): void {
    for (const c of [...this.group.children]) {
      this.group.remove(c);
      c.traverse((o) => {
        const m = o as THREE.Mesh;
        if (m.geometry) m.geometry.dispose();
        const mat = m.material as THREE.Material | THREE.Material[] | undefined;
        if (Array.isArray(mat)) mat.forEach((x) => x.dispose());
        else mat?.dispose();
      });
    }
  }

  private addSurface(s: RoomSurface): void {
    const color = labelColor(s.label);
    const top = s.y + 0.004;
    this.addSlab(s.poly, top, color);
    if (s.bottom !== undefined && s.y - s.bottom > 0.03) {
      this.addCornerEdges(s.poly, s.bottom + 0.01, s.y, color, 0.38);
    }
  }

  /** tinted top face + outline */
  private addSlab(poly: number[], y: number, color: number, opacity = 0.16): void {
    const contour: THREE.Vector2[] = [];
    for (let i = 0; i < poly.length; i += 2) contour.push(new THREE.Vector2(poly[i], poly[i + 1]));
    let faces: number[][] = [];
    try {
      faces = THREE.ShapeUtils.triangulateShape(contour, []);
    } catch {
      faces = [];
    }
    if (faces.length) {
      const pos: number[] = [];
      for (const v of contour) pos.push(v.x, y, v.y);
      const idx: number[] = [];
      for (const f of faces) idx.push(f[0], f[2], f[1]);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
      geo.setIndex(idx);
      const fill = new THREE.Mesh(
        geo,
        new THREE.MeshBasicMaterial({
          color,
          transparent: true,
          opacity,
          depthWrite: false,
          side: THREE.DoubleSide,
          toneMapped: false
        })
      );
      fill.renderOrder = 1;
      this.group.add(fill);
    }
    const loopPts: THREE.Vector3[] = [];
    for (let i = 0; i < poly.length; i += 2) loopPts.push(new THREE.Vector3(poly[i], y + 0.004, poly[i + 1]));
    const edge = new THREE.LineLoop(
      new THREE.BufferGeometry().setFromPoints(loopPts),
      new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.75, toneMapped: false })
    );
    edge.renderOrder = 2;
    this.group.add(edge);
  }

  /** vertical lines from the bottom to the top at every polygon vertex */
  private addCornerEdges(poly: number[], y0: number, y1: number, color: number, opacity: number): void {
    const pts: number[] = [];
    for (let i = 0; i < poly.length; i += 2) {
      pts.push(poly[i], y0, poly[i + 1], poly[i], y1, poly[i + 1]);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
    const seg = new THREE.LineSegments(
      geo,
      new THREE.LineBasicMaterial({ color, transparent: true, opacity, toneMapped: false })
    );
    seg.renderOrder = 2;
    this.group.add(seg);
  }

  private addFixture(f: RoomFixture): void {
    const color = labelColor(f.label);
    this.addSlab(f.poly, f.top, color, 0.06);
    this.addCornerEdges(f.poly, f.bottom, f.top, color, 0.32);
  }

  private addFloorOutline(poly: number[]): void {
    const pts: THREE.Vector3[] = [];
    for (let i = 0; i < poly.length; i += 2) pts.push(new THREE.Vector3(poly[i], 0.006, poly[i + 1]));
    const loop = new THREE.LineLoop(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.28, toneMapped: false })
    );
    loop.renderOrder = 1;
    this.group.add(loop);
  }

  private addWall(w: RoomWall): void {
    const [ax, az, bx, bz] = w.ends;
    const virtual = w.label === "virtualwall";
    const y0 = w.minY + 0.01;
    const y1 = Math.min(w.maxY, 2.6);
    const corners = [
      new THREE.Vector3(ax, y0, az),
      new THREE.Vector3(bx, y0, bz),
      new THREE.Vector3(bx, y1, bz),
      new THREE.Vector3(ax, y1, az)
    ];
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(corners.flatMap((c) => [c.x, c.y, c.z]), 3));
    geo.setIndex([0, 1, 2, 0, 2, 3]);
    const fill = new THREE.Mesh(
      geo,
      new THREE.MeshBasicMaterial({
        color: virtual ? 0x60a5fa : 0x93c5fd,
        transparent: true,
        opacity: virtual ? 0.03 : 0.075,
        depthWrite: false,
        side: THREE.DoubleSide,
        toneMapped: false
      })
    );
    fill.renderOrder = 1;
    this.group.add(fill);
    const edge = new THREE.LineLoop(
      new THREE.BufferGeometry().setFromPoints(corners),
      new THREE.LineBasicMaterial({
        color: virtual ? 0x60a5fa : 0x93c5fd,
        transparent: true,
        opacity: virtual ? 0.2 : 0.42,
        toneMapped: false
      })
    );
    edge.renderOrder = 2;
    this.group.add(edge);
  }
}