/**
 * Metadata emitted by tools/microduck_to_glb.py alongside microduck.glb.
 * Source model: https://github.com/pollen-robotics/microduck_rl (CC BY-NC-SA 4.0, Pollen Robotics)
 */
export interface MicroduckJoint {
  /** MJCF joint / actuator name, e.g. "left_hip_yaw" */
  name: string;
  /** glTF node name of the link this joint drives */
  body: string;
  /** hinge axis expressed in the link's local frame */
  axis: [number, number, number];
  /** joint limits in radians */
  range: [number, number] | null;
  /** human readable Chinese label */
  label: string;
}

export interface MicroduckMeta {
  name: string;
  units: string;
  up: string;
  forward: string;
  size: [number, number, number];
  bboxMin: [number, number, number];
  bboxMax: [number, number, number];
  source: {
    repo: string;
    xml: string;
    licenseModels: string;
    licenseXml: string;
    attribution: string;
  };
  stats: {
    triangles: number;
    vertices: number;
    sourceTriangles: number;
    decimationRatio: number;
    uniqueMeshes: number;
  };
  joints: MicroduckJoint[];
  actuators: string[];
  servoNodes: string[];
}

export interface XrRay {
  origin: [number, number, number];
  direction: [number, number, number];
}

export type HandSide = "left" | "right";