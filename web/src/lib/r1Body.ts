// The R1 AIR's kinematic tree and forward kinematics, shared by the Robot panel's 3D figure (maps.ts, a canvas) and the
// robot walking in the 3rd-person view (world3d.ts, three.js), so both pose the same meshes from the same joints.
// Frames are the URDF's: x forward, y left, z up, metres, relative to the pelvis link.
export type Mat3 = number[][];
export type Vec3 = [number, number, number];

// R1_AIR.urdf joint tree: [parent, xyz, rpy, axis]
const R1_URDF_JOINTS: Record<string, [string | null, Vec3, Vec3, Vec3]> = {
  left_shoulder_pitch: [null, [0.0325, 0.085687, 0.24648], [0.26187, 0, 0], [0, 1, 0]],
  left_shoulder_roll: ["left_shoulder_pitch", [0.03445, 0.047132, -0.025693], [-0.261873, 0, 0], [1, 0, 0]],
  left_shoulder_yaw: ["left_shoulder_roll", [-0.03445, 0.0043, -0.10835], [0, 0, 0], [0, 0, 1]],
  left_elbow: ["left_shoulder_yaw", [0.016191, 0.026461, -0.082858], [0, 0, 0], [0, 1, 0]],
  right_shoulder_pitch: [null, [0.0325, -0.085688, 0.246484], [-0.261873, 0, 0], [0, 1, 0]],
  right_shoulder_roll: ["right_shoulder_pitch", [0.03445, -0.047132, -0.025693], [0.261873, 0, 0], [1, 0, 0]],
  right_shoulder_yaw: ["right_shoulder_roll", [-0.03445, -0.0043, -0.10835], [0, 0, 0], [0, 0, 1]],
  right_elbow: ["right_shoulder_yaw", [0.016191, -0.026461, -0.082858], [0, 0, 0], [0, 1, 0]],
  left_hip_pitch: [null, [0.0325, 0.070467, -0.090235], [-0.436332, 0, 0], [0, 1, 0]],
  left_hip_roll: ["left_hip_pitch", [0.0248, 0.045, -0.053], [0.436332, 0, 0], [1, 0, 0]],
  left_hip_yaw: ["left_hip_roll", [-0.019451, -0.0006, -0.0618], [0, 0, 0], [0, 0, 1]],
  left_knee: ["left_hip_yaw", [-0.02315, 0.01866, -0.159301], [0, 0, 0], [0, 1, 0]],
  left_ankle_pitch: ["left_knee", [-0.016814, -0.020581, -0.309175], [0, 0, 0], [0, 1, 0]],
  left_ankle_roll: ["left_ankle_pitch", [0, 0, 0], [0, 0, 0], [1, 0, 0]],
  right_hip_pitch: [null, [0.0325, -0.070467, -0.090235], [0.436332, 0, 0], [0, 1, 0]],
  right_hip_roll: ["right_hip_pitch", [0.0248, -0.045, -0.053], [-0.436332, 0, 0], [1, 0, 0]],
  right_hip_yaw: ["right_hip_roll", [-0.019451, 0.0006, -0.0618], [0, 0, 0], [0, 0, 1]],
  right_knee: ["right_hip_yaw", [-0.02315, -0.01866, -0.159301], [0, 0, 0], [0, 1, 0]],
  right_ankle_pitch: ["right_knee", [-0.016814, 0.020581, -0.309175], [0, 0, 0], [0, 1, 0]],
  right_ankle_roll: ["right_ankle_pitch", [0, 0, 0], [0, 0, 0], [1, 0, 0]],
};

// standing crouch (basic.yaml) and arms at rest: what a joint the state doesn't report is drawn at
export const DEFAULT_Q: Record<string, number> = {
  left_shoulder_pitch: 0, left_shoulder_roll: 0.15, left_shoulder_yaw: 0, left_elbow: 1.2,
  right_shoulder_pitch: 0, right_shoulder_roll: -0.15, right_shoulder_yaw: 0, right_elbow: 1.2,
  left_hip_pitch: -0.312, left_hip_roll: 0.03, left_hip_yaw: 0, left_knee: 0.669, left_ankle_pitch: -0.363, left_ankle_roll: -0.03,
  right_hip_pitch: -0.312, right_hip_roll: -0.03, right_hip_yaw: 0, right_knee: 0.669, right_ankle_pitch: -0.363, right_ankle_roll: 0.03,
};

// Two-tone Unitree R1 palette: silver-titanium armor shells + dark gunmetal joint actuators
export const DARK_LINKS = new Set([
  "left_shoulder_pitch", "right_shoulder_pitch", "left_shoulder_yaw", "right_shoulder_yaw",
  "left_hip_pitch", "right_hip_pitch", "left_hip_roll", "right_hip_roll", "left_ankle_roll", "right_ankle_roll",
]);

export function rotRpy(r: number, p: number, y: number): Mat3 {
  const cr = Math.cos(r), sr = Math.sin(r), cp = Math.cos(p), sp = Math.sin(p), cy = Math.cos(y), sy = Math.sin(y);
  return [
    [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
    [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
    [-sp, cp * sr, cp * cr],
  ];
}
function rotAxis(a: Vec3, q: number): Mat3 {
  const c = Math.cos(q), s = Math.sin(q), t = 1 - c, [x, y, z] = a;
  return [
    [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
    [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
    [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
  ];
}
function mulM(A: Mat3, B: Mat3): Mat3 {
  return [0, 1, 2].map((i) => [0, 1, 2].map((j) => A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j]));
}
function mulV(R: Mat3, v: Vec3): Vec3 {
  return [
    R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
    R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
    R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
  ];
}
function addV(a: Vec3, b: Vec3): Vec3 { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }

/** Every link's rotation and origin (pelvis at the origin, tilted by roll/pitch) for joint angles q (missing: DEFAULT_Q). */
export function linkFrames(joints: Record<string, number> | null | undefined, roll: number, pitch: number) {
  const q: Record<string, number> = { ...DEFAULT_Q, ...(joints || {}) };
  const frames: Record<string, { R: Mat3; p: Vec3 }> = { pelvis: { R: rotRpy(roll, pitch, 0), p: [0, 0, 0] } };
  for (const [name, [parent, xyz, jrpy, axis]] of Object.entries(R1_URDF_JOINTS)) {
    const par = frames[parent || "pelvis"];
    const Rfix = rotRpy(jrpy[0], jrpy[1], jrpy[2]);
    const p = addV(par.p, mulV(par.R, xyz));
    const R = mulM(mulM(par.R, Rfix), rotAxis(axis, +q[name] || 0));
    frames[name] = { R, p };
  }
  return frames;
}
