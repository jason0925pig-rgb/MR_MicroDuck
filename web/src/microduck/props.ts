/**
 * Small 3D props for the Microduck MR scene: the rag (cloth) and the raised platform
 * indicator (table / box top). All positions arrive in sim coordinates (x, y, z-up) and are
 * mapped to three.js by the same rule used everywhere else: three = (sim.y, sim.z, sim.x).
 */
import * as THREE from "three";
import type { RagState } from "./brain";

function makeTowelTexture(): THREE.CanvasTexture {
  const S = 128;
  const c = document.createElement("canvas");
  c.width = c.height = S;
  const ctx = c.getContext("2d")!;
  // soft cream-blue towel with blue border and plaid stripes
  const g = ctx.createLinearGradient(0, 0, S, S);
  g.addColorStop(0, "#eaf4ff");
  g.addColorStop(0.5, "#dbeafe");
  g.addColorStop(1, "#eff6ff");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, S, S);
  ctx.strokeStyle = "rgba(59, 130, 246, 0.55)";
  ctx.lineWidth = 2;
  for (let i = 18; i < S; i += 22) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i, S);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, i);
    ctx.lineTo(S, i);
    ctx.stroke();
  }
  ctx.strokeStyle = "#2563eb";
  ctx.lineWidth = 10;
  ctx.strokeRect(5, 5, S - 10, S - 10);
  ctx.strokeStyle = "rgba(255,255,255,0.85)";
  ctx.lineWidth = 3;
  ctx.strokeRect(13, 13, S - 26, S - 26);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

export class RagView {
  readonly mesh: THREE.Mesh;
  private readonly mat: THREE.MeshStandardMaterial;
  private readonly qFloor = new THREE.Quaternion();
  private readonly qCarry = new THREE.Quaternion();
  private readonly qYaw = new THREE.Quaternion();
  private readonly qTilt = new THREE.Quaternion();
  private readonly yAxis = new THREE.Vector3(0, 1, 0);
  private readonly xAxis = new THREE.Vector3(1, 0, 0);

  constructor(scene: THREE.Scene) {
    const geo = new THREE.PlaneGeometry(0.135, 0.105, 12, 10);
    // static crinkle so the cloth does not look like a rigid card
    const pos = geo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const r = Math.hypot(x, y * 0.8);
      pos.setZ(i, 0.008 * Math.sin(x * 46 + 0.7) * Math.cos(y * 38) + 0.006 * Math.exp(-r * 26));
    }
    geo.computeVertexNormals();
    this.mat = new THREE.MeshStandardMaterial({
      map: makeTowelTexture(),
      roughness: 0.92,
      metalness: 0,
      side: THREE.DoubleSide
    });
    this.mesh = new THREE.Mesh(geo, this.mat);
    this.mesh.visible = false;
    this.mesh.renderOrder = 3;
    scene.add(this.mesh);
    this.qFloor.setFromAxisAngle(this.xAxis, -Math.PI / 2);
    // carried: hangs from the beak at ~65 deg below horizontal
    this.qCarry.setFromAxisAngle(this.xAxis, -Math.PI / 2 + 1.15);
  }

  set(rag: RagState): void {
    if (!rag.active) {
      this.mesh.visible = false;
      return;
    }
    this.mesh.visible = true;
    this.qYaw.setFromAxisAngle(this.yAxis, rag.rot);
    if (rag.state === "carried") {
      // rag.x/y/z was set by the brain to the beak tip
      this.mesh.position.set(rag.y, rag.z - 0.042, rag.x + 0.012);
      this.mesh.quaternion.copy(this.qYaw).multiply(this.qCarry);
      this.qTilt.setFromAxisAngle(this.xAxis, 0.18 * Math.sin(performance.now() * 0.009));
      this.mesh.quaternion.multiply(this.qTilt);
    } else {
      this.mesh.position.set(rag.y, rag.z + 0.006, rag.x);
      this.mesh.quaternion.copy(this.qYaw).multiply(this.qFloor);
    }
  }
}

/** Translucent highlight box showing the raised support surface (table / box top) the duck stands on. */
export class PlatformView {
  readonly group = new THREE.Group();
  private readonly fill: THREE.Mesh;
  private readonly edge: THREE.LineSegments;
  private readonly fillMat: THREE.MeshBasicMaterial;
  private readonly edgeMat: THREE.LineBasicMaterial;

  constructor(scene: THREE.Scene) {
    this.fillMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.1,
      depthWrite: false,
      toneMapped: false
    });
    this.fill = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), this.fillMat);
    this.fill.renderOrder = 2;
    this.edgeMat = new THREE.LineBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.55, toneMapped: false });
    this.edge = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1)), this.edgeMat);
    this.group.add(this.fill, this.edge);
    this.group.visible = false;
    scene.add(this.group);
  }

  set(platform: { x: number; y: number; z: number; hx: number; hy: number } | null): void {
    if (!platform) {
      this.group.visible = false;
      return;
    }
    this.group.visible = true;
    // sim (x,y,z) -> three (y, z, x); box is 1.1 x 0.08 x 1.1 in sim (hx/hy half extents, 0.04 half thickness)
    const w = platform.hx * 2;
    const d = platform.hy * 2;
    const h = 0.04;
    this.fill.scale.set(w, h, d);
    this.edge.scale.set(w, h, d);
    this.fill.position.set(platform.y, platform.z - h, platform.x);
    this.edge.position.set(platform.y, platform.z - h, platform.x);
  }
}