/** r1ai: our own leg policy (tools/wbc) as a sim driver, next to Unitree's firmware policies.
 *
 * Packs come from tools/wbc/make_pack.py (family `r1ai_wbc`, a `r1wbc:` block with every constant, written from
 * tools/wbc/wbc_common.py). This is a port of play.py's Controller.step, the same bookkeeping as the training env
 * without noise or latency:
 *
 *   obs (68) = gyro (3), gravity in the IMU frame (3), q - STAND_Q (20), dq (20), last action (12, unclipped),
 *              command (5: vx, vy, wz, pelvis height, lean), clock (cos_l, cos_r, sin_l, sin_r), stand flag (1)
 *   legs     = clip(STAND_Q + action_scale · action, soft limits); arms held at STAND_Q (the worker's emulated
 *              arm-SDK client blends the bridge's arm stream on top, as on the robot)
 *   phase    = [π, π] while standing; [0, π] on the first walking step; then +2π·f·dt per step, wrapped to [-π, π)
 *
 * The IMU sits in the pelvis with no rotation, so gyro = the free joint's angular velocity (body frame) and gravity
 * comes from the base quaternion. Height and lean are not on the sticks: remote combos (L1 + D-pad, presets on
 * L1+X/Y/B) change them, and the panel shows them as buttons (config control_ui.actions). While walking, the
 * command is kept where training put it: height >= walk_height_min, lean <= walk_lean_max.
 *
 * With a `noise` block the sensors get training's noise (uniform ±scale on gyro, gravity, q, dq, and a joint offset
 * drawn at each reset), and `control.cmd_delay` (the worker's) holds the previous target for part of each step.
 *
 * What differs from training, on purpose (this is the sim-to-sim check): Unitree's own r1_air.xml (meshes, foot
 * collision), the motor-space ankle damping (RobotSpec.ankle_pairs, BaseDriver.pairPD) and this sim's contact
 * settings. */
import { OnnxPolicy } from "../core/policy";
import { assetUrl } from "../core/assets";
import { BaseDriver } from "../core/drivers/base";
import type { Engine } from "../sim/engine";
import type { Command, EvalConfig, RobotSpec } from "../core/types";

export interface WbcCfg {
  joint_names: string[];
  obs_size: number;
  stand_q: number[];
  action_scale: number[];
  leg_soft_lo: number[];
  leg_soft_hi: number[];
  kp: number[];
  kd: number[];
  gait_freq: number;
  stand_eps: number;
  vel_range: number[];
  height_range: [number, number];
  lean_range: [number, number];
  stand_height: number;
  walk_height_min: number;
  walk_lean_max: number;
  /** sensor noise as in training (make_pack.py --noise): uniform ±scale, plus a per-reset joint offset */
  noise?: { gyro: number; gravity: number; joint_pos: number; joint_vel: number; joint_pos_bias: number };
}

const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi);
const N_LEG = 12;

export class R1WbcDriver extends BaseDriver {
  readonly w: WbcCfg;
  /** slot in the spec's joint order for each of the policy's 20 joints */
  private readonly slot: Int32Array;
  private last = new Float32Array(N_LEG);
  private phase = [Math.PI, Math.PI];
  private wasStanding = true;
  private readonly phaseDt: number;
  /** the operator's body command; what the policy gets is clamped further while walking */
  height: number;
  lean = 0;
  private qBias = new Float64Array(20);

  constructor(cfg: EvalConfig, spec: RobotSpec, eng: Engine, readonly policy: OnnxPolicy) {
    super(cfg, spec, eng);
    this.w = cfg.r1wbc as WbcCfg;
    const w = this.w;
    this.slot = Int32Array.from(w.joint_names.map((n) => {
      const i = this.names.indexOf(n);
      if (i < 0) throw new Error(`${cfg.name}: joint ${n} not in the ${spec.robot} model`);
      return i;
    }));
    w.joint_names.forEach((_, j) => {
      const i = this.slot[j];
      this.kp[i] = w.kp[j]; this.kd[i] = w.kd[j]; this.default[i] = w.stand_q[j];
    });
    this.needsCommand = true;
    this.velRange = [...w.vel_range];
    this.phaseDt = 2 * Math.PI * (cfg.control.step_dt ?? 0.02) * w.gait_freq;
    this.height = w.stand_height;
    this.actJointNames = w.joint_names.slice(0, N_LEG);
    this.frameLayout = [["gyro", 3], ["gravity", 3], ["q-stand", 20], ["dq", 20], ["last_action", N_LEG],
                        ["cmd (vx vy wz h lean)", 5], ["clock", 4], ["stand", 1]];
    this.lastAction = this.last;
  }

  override reset() {
    super.reset();
    this.last = new Float32Array(N_LEG);
    this.phase = [Math.PI, Math.PI];
    this.wasStanding = true;
    this.height = this.w.stand_height;
    this.lean = 0;
    const b = this.w.noise?.joint_pos_bias ?? 0;
    this.qBias = Float64Array.from({ length: 20 }, () => (2 * Math.random() - 1) * b);
  }

  override remoteCombos(): string[] {
    return ["L1+Up", "L1+Down", "L1+Right", "L1+Left", "L1+X", "L1+Y", "L1+B"];
  }

  override remote(combo: string) {
    const [h0, h1] = this.w.height_range, [l0, l1] = this.w.lean_range;
    const set = (h: number, l: number) => { this.height = clamp(h, h0, h1); this.lean = clamp(l, l0, l1); };
    if (combo === "L1+Up") set(this.height + 0.05, this.lean);
    else if (combo === "L1+Down") set(this.height - 0.05, this.lean);
    else if (combo === "L1+Right") set(this.height, this.lean + 0.1);
    else if (combo === "L1+Left") set(this.height, this.lean - 0.1);
    else if (combo === "L1+X") set(0.52, 0.4);
    else if (combo === "L1+Y") set(h1, 0);
    else if (combo === "L1+B") set(this.w.stand_height, 0);
  }

  /** the 5-value command the policy gets this step */
  bodyCommand(cmd: Command): number[] {
    const v = this.w.vel_range;
    const c = cmd.map((x) => (Number.isFinite(x) ? x : 0));
    const vx = clamp(c[0], v[0], v[1]), vy = clamp(c[1], v[2], v[3]), wz = clamp(c[2], v[4], v[5]);
    const walking = !this.isStanding(vx, vy, wz);
    const h = walking ? Math.max(this.height, this.w.walk_height_min) : this.height;
    const lean = walking ? Math.min(this.lean, this.w.walk_lean_max) : this.lean;
    return [vx, vy, wz, h, lean];
  }

  private isStanding(vx: number, vy: number, wz: number) {
    const e = this.w.stand_eps;
    return Math.abs(vx) < e && Math.abs(vy) < e && Math.abs(wz) < 2 * e;
  }

  async step(cmd: Command): Promise<Float64Array> {
    const w = this.w, c = this.bodyCommand(cmd);
    const standing = this.isStanding(c[0], c[1], c[2]);
    if (standing) this.phase = [Math.PI, Math.PI];
    else if (this.wasStanding) this.phase = [0, Math.PI];
    this.wasStanding = standing;

    const [q, qd] = this.readQ();
    const [qw, qx, qy, qz] = this.baseQuat();
    const gyro = this.baseAngVel();
    const obs = new Float32Array(w.obs_size);
    let k = 0;
    const put = (x: number) => { obs[k++] = x; };
    const ns = w.noise, u = (s = 0) => (s ? (2 * Math.random() - 1) * s : 0);
    gyro.forEach((x) => put(x + u(ns?.gyro)));
    put(-2 * (qx * qz - qw * qy) + u(ns?.gravity)); put(-2 * (qy * qz + qw * qx) + u(ns?.gravity));
    put(-(1 - 2 * (qx * qx + qy * qy)) + u(ns?.gravity));
    for (let j = 0; j < 20; j++) put(q[this.slot[j]] + (ns ? this.qBias[j] : 0) + u(ns?.joint_pos) - w.stand_q[j]);
    for (let j = 0; j < 20; j++) put(qd[this.slot[j]] + u(ns?.joint_vel));
    this.last.forEach(put);
    c.forEach(put);
    put(Math.cos(this.phase[0])); put(Math.cos(this.phase[1])); put(Math.sin(this.phase[0])); put(Math.sin(this.phase[1]));
    put(standing ? 1 : 0);
    if (k !== w.obs_size) throw new Error(`${this.name}: observation has ${k} values, the pack says ${w.obs_size}`);

    const a = await this.policy.run(obs);
    this.last = Float32Array.from(a.subarray(0, N_LEG));
    this.lastAction = this.last;
    this.lastFrame = obs;
    if (!standing)
      this.phase = this.phase.map((p) => {
        const r = (p + this.phaseDt + Math.PI) % (2 * Math.PI);     // C fmod: keeps the sign, phases stay > -π
        return r - Math.PI;
      });

    const target = Float64Array.from(this.default);
    for (let j = 0; j < N_LEG; j++)
      target[this.slot[j]] = clamp(w.stand_q[j] + w.action_scale[j] * this.last[j], w.leg_soft_lo[j], w.leg_soft_hi[j]);
    return target;
  }
}

export async function makeR1WbcDriver(cfg: EvalConfig, spec: RobotSpec, eng: Engine): Promise<BaseDriver> {
  const policy = await OnnxPolicy.load(assetUrl(cfg.policy.path));
  return new R1WbcDriver(cfg, spec, eng, policy);
}
