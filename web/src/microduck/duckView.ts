/**
 * Visual avatar of the Microduck: a GLB rig (15 hinge joints, names = MJCF bodies) whose pose is
 * written every frame from the MuJoCo simulation state — no procedural animation at all.
 *
 * Coordinate mapping MuJoCo (X forward, Y left, Z up) -> three.js (Y up, Z front):
 *   three = (mj.y, mj.z, mj.x)   [a proper rotation: 120 deg about (1,1,1)]
 * Quaternions are mapped with the matching sandwich product q' = qM * q * qM^-1,
 * qM = (0.5, 0.5, 0.5, 0.5).
 */
import * as THREE from "three";
import * as BufferGeometryUtils from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type { DuckSimState } from "./mujocoDuck";
import type { MicroduckMeta } from "./types";

interface JointBinding {
  /** index into the 15 joint angles (qpos order) */
  index: number;
  node: THREE.Object3D;
  restQuat: THREE.Quaternion;
  axis: THREE.Vector3;
}

// three = (mj.y, mj.z, mj.x): e_x -> e_z, e_y -> e_x, e_z -> e_y = rotation about (1,1,1)/sqrt3 by -120 deg
const Q_MAP = new THREE.Quaternion(-0.5, -0.5, -0.5, 0.5);
const Q_MAP_INV = new THREE.Quaternion(0.5, 0.5, 0.5, 0.5);

const _q = new THREE.Quaternion();
const _v = new THREE.Vector3();

export class DuckView {
  /** world transform of the trunk (pose applied from sim state) */
  readonly root = new THREE.Group();
  readonly model: THREE.Object3D;
  private readonly inner = new THREE.Group();
  private readonly joints: JointBinding[] = [];

  constructor(gltfScene: THREE.Object3D, meta: MicroduckMeta) {
    this.model = gltfScene;
    this.root.name = "microduck-pose";
    this.root.add(this.inner);
    this.inner.add(gltfScene);
    gltfScene.updateMatrixWorld(true);

    const trunk = gltfScene.getObjectByName("trunk_base");
    if (!trunk) throw new Error("Microduck GLB is missing trunk_base");
    // Rest pose of the trunk inside gltfScene. Link frames in the GLB are MJCF frames (X fwd, Y left, Z up);
// with root = identity we want the trunk frame expressed in three.js axes (Y up, Z front) = Q_MAP, at the origin.
const p0 = trunk.getWorldPosition(new THREE.Vector3());
const r0 = trunk.getWorldQuaternion(new THREE.Quaternion());
this.inner.quaternion.copy(Q_MAP).multiply(r0.clone().invert());
this.inner.position.copy(p0).applyQuaternion(this.inner.quaternion).multiplyScalar(-1);

    // joints: meta order == qpos order (left leg 5, neck/head 4, mouth, right leg 5)
    meta.joints.forEach((j, index) => {
      const node = gltfScene.getObjectByName(j.body);
      if (!node) return;
      this.joints.push({
        index,
        node,
        restQuat: node.quaternion.clone(),
        axis: new THREE.Vector3(j.axis[0], j.axis[1], j.axis[2]).normalize()
      });
    });

    this.upgradeMaterials();
  }

  /** Smooth shading + slightly glossier plastic so the official vertex-coloured model stops looking like a white clay print. */
  private upgradeMaterials(): void {
    this.model.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.frustumCulled = false; // skinned-like hierarchy moves a lot; 39 small meshes, cheap to always draw
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const m of mats) {
        const sm = m as THREE.MeshStandardMaterial;
        if (!sm || !(sm as THREE.MeshStandardMaterial).isMeshStandardMaterial) continue;
        sm.flatShading = false;
        const isServo = sm.name === "microduck_servo";
        sm.roughness = isServo ? 0.55 : 0.34;
        sm.metalness = isServo ? 0.18 : 0.04;
        sm.envMapIntensity = isServo ? 0.7 : 1.0;
        if (sm.color) sm.color.setRGB(1.06, 1.06, 1.06);
        sm.needsUpdate = true;
      }
      // The GLB was exported from STL without normals (the old demo relied on flatShading); generate smooth vertex normals.
      let geo = mesh.geometry as THREE.BufferGeometry;
      if (geo && !geo.attributes.normal) {
        if (!geo.index) {
          try {
            const merged = BufferGeometryUtils.mergeVertices(geo, 1e-4);
            geo = merged;
            mesh.geometry = merged;
          } catch {
            // keep non-indexed: computeVertexNormals still yields usable face normals
          }
        }
        geo.computeVertexNormals();
      }
    });
  }

  /** writes sim state -> three.js transforms */
  apply(s: DuckSimState): void {
    const p = s.trunkPos;
    this.root.position.set(p[1], p[2], p[0]);

    const [w, x, y, z] = s.trunkQuat;
    _q.set(x, y, z, w);
    // q' = qM * q * qM^-1
    this.root.quaternion.copy(Q_MAP).multiply(_q).multiply(Q_MAP_INV);

    for (const j of this.joints) {
      const angle = s.joints[j.index];
      _q.setFromAxisAngle(j.axis, angle);
      j.node.quaternion.copy(j.restQuat).multiply(_q);
    }
  }

  /** sim-space "up" direction of the trunk expressed in three.js world coords */
  static upVector(s: DuckSimState, out: THREE.Vector3): THREE.Vector3 {
    const [w, x, y, z] = s.trunkQuat;
    _q.set(x, y, z, w);
    const q = _q.clone().premultiply(Q_MAP).multiply(Q_MAP_INV);
    return out.set(0, 1, 0).applyQuaternion(q);
  }

  /** sim-space forward (+X body) direction expressed in three.js world coords */
  static forwardVector(s: DuckSimState, out: THREE.Vector3): THREE.Vector3 {
    const [w, x, y, z] = s.trunkQuat;
    _q.set(x, y, z, w);
    const q = _q.clone().premultiply(Q_MAP).multiply(Q_MAP_INV);
    return out.set(0, 0, 1).applyQuaternion(q);
  }
}

/** convert a three.js world point to sim coordinates */
export function threeToSim(v: THREE.Vector3): { x: number; y: number; z: number } {
  return { x: v.z, y: v.x, z: v.y };
}

/** convert sim coordinates to a three.js world vector */
export function simToThree(sx: number, sy: number, sz: number, out = new THREE.Vector3()): THREE.Vector3 {
  return out.set(sy, sz, sx);
}