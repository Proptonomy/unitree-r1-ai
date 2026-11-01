/** r1ai: the R1 AIR's arm-SDK joints, our bridge's names → this sim's, with the gains rt/arm_sdk drives them at.
 *
 * Our names (src/r1ai/joints.py, ARM_SDK_JOINTS) are Unitree's without the `_joint` suffix. The AIR has 8 arm motors:
 * no wrist roll, no waist, no head (r1_air.xml has no such joints), so those arm-SDK slots are dropped here.
 * Signs and zeros are the same on both sides: r1_air.xml and our joints.LIMITS come from the same Unitree
 * description (identical ranges, e.g. elbow -0.97564..2.1852, elbow 0 = a 90 degree bend with the forearm forward),
 * so a value passes through unchanged. tests/test_physics_sim.py checks the ranges against r1_air.xml.
 *
 * Gains: Unitree's arm-SDK example (r1_arm_example, docs/robot.md): kp 50 50 40 40, kd 2 for shoulder pitch / roll /
 * yaw / elbow. The emulated client blends both the target and the gains by the weight:
 *   q* = (1 - w)·q_policy + w·q_sdk,  kp = (1 - w)·kp_policy + w·kp_sdk  (same for kd).
 *
 *   ours                   sim (R1 AIR, r1_air.xml)       kp  kd
 *   left_shoulder_pitch    left_shoulder_pitch_joint      50  2
 *   left_shoulder_roll     left_shoulder_roll_joint       50  2
 *   left_shoulder_yaw      left_shoulder_yaw_joint        40  2
 *   left_elbow             left_elbow_joint               40  2
 *   right_shoulder_pitch   right_shoulder_pitch_joint     50  2
 *   right_shoulder_roll    right_shoulder_roll_joint      50  2
 *   right_shoulder_yaw     right_shoulder_yaw_joint       40  2
 *   right_elbow            right_elbow_joint              40  2
 */
export const AIR_ARM_JOINTS = [
  "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
  "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
] as const;

export const simJoint = (ours: string) => `${ours}_joint`;

const KP = [50, 50, 40, 40, 50, 50, 40, 40];
const KD = [2, 2, 2, 2, 2, 2, 2, 2];

/** sim joint name → [kp, kd] of the arm-SDK stream */
export const ARM_SDK_GAINS: Record<string, [number, number]> = Object.fromEntries(
  AIR_ARM_JOINTS.map((n, i) => [simJoint(n), [KP[i], KD[i]]]));
