/**
 * Virtual hand model rendered over passthrough (same idea as PICO's system hand visualisation):
 * 25 joint spheres + 24 bone capsules per hand, updated live from WebXR hand-tracking joints.
 * Left hand = cyan, right hand = sky blue, both turn amber while a pinch is recognised so the user
 * can see exactly how the headset is reading the gesture.
 */
import * as THREE from "three";
import { HAND_BONES, HAND_JOINT_NAMES, type SideState } from "./xr";
import type { HandSide } from "./types";

const COLORS: Record<HandSide, number> = { left: 0x67e8f9, right: 0x93c5fd };
const ACTIVE_COLOR = 0xfbbf24;

const _p = new THREE.Vector3();
const _q = new THREE.Quaternion();
const _s = new THREE.Vector3();
const _mid = new THREE.Vector3();
const _dir = new THREE.Vector3();
const _up = new THREE.Vector3(0, 1, 0);
const _m = new THREE.Matrix4();

interface HandMeshes {
  joints: THREE.InstancedMesh;
  bones: THREE.InstancedMesh;
  jointMat: THREE.MeshBasicMaterial;
  boneMat: THREE.MeshBasicMaterial;
}

export class VirtualHands {
  readonly group = new THREE.Group();
  private readonly hands: Record<HandSide, HandMeshes>;

  constructor(scene: THREE.Scene) {
    this.group.name = "virtual-hands";
    scene.add(this.group);
    const mk = (side: HandSide): HandMeshes => {
      const jointMat = new THREE.MeshBasicMaterial({
        color: COLORS[side],
        transparent: true,
        opacity: 0.92,
        depthWrite: false,
        toneMapped: false
      });
      const boneMat = new THREE.MeshBasicMaterial({
        color: COLORS[side],
        transparent: true,
        opacity: 0.72,
        depthWrite: false,
        toneMapped: false
      });
      const joints = new THREE.InstancedMesh(new THREE.SphereGeometry(0.0072, 12, 10), jointMat, HAND_JOINT_NAMES.length);
      joints.frustumCulled = false;
      joints.renderOrder = 12;
      joints.visible = false;
      const bones = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.0036, 0.0036, 1, 8, 1), boneMat, HAND_BONES.length);
      bones.frustumCulled = false;
      bones.renderOrder = 11;
      bones.visible = false;
      this.group.add(joints, bones);
      return { joints, bones, jointMat, boneMat };
    };
    this.hands = { left: mk("left"), right: mk("right") };
  }

  update(side: HandSide, st: SideState): void {
    const h = this.hands[side];
    const map = st.joints;
    if (!st.valid || st.kind !== "hand" || !map) {
      h.joints.visible = false;
      h.bones.visible = false;
      return;
    }
    h.joints.visible = true;
    h.bones.visible = true;
    const active = st.pinching;
    const col = active ? ACTIVE_COLOR : COLORS[side];
    h.jointMat.color.setHex(col);
    h.boneMat.color.setHex(col);
    h.jointMat.opacity = active ? 1.0 : 0.92;
    h.boneMat.opacity = active ? 0.95 : 0.72;

    // joints
    const jScale = active ? 1.35 : 1.0;
    for (let i = 0; i < HAND_JOINT_NAMES.length; i++) {
      const p = map.get(HAND_JOINT_NAMES[i]);
      if (p) {
        _s.setScalar(jScale);
        _m.compose(p, _q.identity(), _s);
      } else {
        _m.makeScale(0, 0, 0);
      }
      h.joints.setMatrixAt(i, _m);
    }
    h.joints.instanceMatrix.needsUpdate = true;

    // bones
    const bScale = active ? 1.25 : 1.0;
    for (let i = 0; i < HAND_BONES.length; i++) {
      const a = map.get(HAND_BONES[i][0]);
      const b = map.get(HAND_BONES[i][1]);
      if (!a || !b) {
        _m.makeScale(0, 0, 0);
      } else {
        _dir.copy(b).sub(a);
        const len = _dir.length();
        if (len < 1e-5) {
          _m.makeScale(0, 0, 0);
        } else {
          _dir.multiplyScalar(1 / len);
          _q.setFromUnitVectors(_up, _dir);
          _mid.copy(a).add(b).multiplyScalar(0.5);
          _s.set(bScale, len, bScale);
          _m.compose(_mid, _q, _s);
        }
      }
      h.bones.setMatrixAt(i, _m);
    }
    h.bones.instanceMatrix.needsUpdate = true;
  }
}