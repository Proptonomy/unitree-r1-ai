/** r1ai: Follow mode. The physics sim copies what our bridge tells the robot: the same remote sticks for every walk
 * and, while the webcam Arms mode streams, the same arm targets through an emulated rt/arm_sdk client, with the
 * firmware's switch to LocomotionArmsdk (FSM 831) at weight 1. So arms while walking can be tried against
 * Unitree's own 830 / 831 nets before robot day.
 *
 * Source: GET /api/state of the bridge (proxied by vite.config.ts, R1AI_BRIDGE_URL), polled at ~15 Hz:
 *  - last_walk {vx, vy, wz, duration, t} → sticks by the Wi-Fi backend's own rule (backends/webrtc.py sticks_for:
 *    axis = v / full, a forward stick under half is raised to half and the time shortened, + 0.25 s lead),
 *    held while the bridge clock `now` < t + hold, then centred;
 *  - STOP → centred at once by the bridge's stop counter `stops`; a bridge without it (older code): the robot reporting
 *    `moving: false` (the simulator backends) ends the walk early, else the end of the hold does;
 *  - arms {active, weight, targets, blocked_by} + limits.max_arm_speed → the arm-SDK client (src/r1ai/armsdk.ts):
 *    the bridge's targets, slewed here at the bridge's max arm speed, held while its collision filter blocks.
 *
 * Policies (the robot runs 830; docs/robot.md): Locomotion20Dofs while the arms are the robot's own; at weight 1 the
 * firmware enters 831 LocomotionArmsdk and goes back to 830 when the weight is 0 again. Which 831 is a choice here:
 * Unitree's shipping all-joint net (on the 1.0.2.154 / .181 core it zeroes the stick command: the robot balances in
 * place), a legs-only net from 1.0.2.223 (these walk), or staying in 830 with the arms blended in (the community's
 * "arms on the default walking policy" idea, untested on a robot). */
import type { StatusMsg, ToWorker } from "../sim/protocol";
import { block, button, el } from "../ui/panel";
import { AIR_ARM_JOINTS, simJoint } from "./armsdk";

export const WALK_POLICY = "locomotion_20dofs/locomotion_20dofs";

/** 831 candidates by pack id (the part after the group), first one imported wins */
const ARMS_POLICIES = {
  alljoint: ["831_alljoint"],
  legs: ["831_legs_new", "r1air_armsdk_loco23000", "223_r1air_armsdk_loco23000", "831_legs_old", "r1_armsdk_loco"],
  stay: [] as string[],
};
type ArmsChoice = keyof typeof ARMS_POLICIES;
const ARMS_LABEL: Record<ArmsChoice, string> = {
  alljoint: "831 all-joint (shipping)",
  legs: "831 legs-only (walks)",
  stay: "stay in 830, blend arms",
};

// backends/webrtc.py: VX_FULL, VY_FULL, WZ_FULL (R1AI_* env overrides there), MIN_FWD_STICK, STICK_LEAD_S
const VX_FULL = 0.8, VY_FULL = 1.0, WZ_FULL = 2.0, MIN_FWD_STICK = 0.5, STICK_LEAD_S = 0.25;

/** The Wi-Fi backend's velocity → remote sticks (ly forward, lx strafe right, rx turn right) and hold time. */
export function sticksFor(vx: number, vy: number, wz: number, duration: number):
    { ly: number; lx: number; rx: number; hold: number } {
  const axis = (v: number, full: number) => Math.max(-1, Math.min(1, v / full));
  let lx = -axis(vy, VY_FULL), ly = axis(vx, VX_FULL), rx = -axis(wz, WZ_FULL);
  if (Math.abs(ly) > 0 && Math.abs(ly) < MIN_FWD_STICK && duration > 0) {
    const k = MIN_FWD_STICK / Math.abs(ly);
    [lx, ly, rx] = [lx, ly, rx].map((a) => Math.max(-1, Math.min(1, a * k)));
    duration /= k;
  }
  return { ly, lx, rx, hold: duration > 0 ? duration + STICK_LEAD_S : 0 };
}

interface BridgeState {
  now: number;
  stops?: number;
  robot: { backend?: string; moving?: boolean; fsm_id?: number };
  arms: { active: boolean; releasing: boolean; weight: number; targets: Record<string, number>; blocked_by?: string };
  last_walk: { vx?: number; vy?: number; wz?: number; duration?: number; t?: number };
  limits: { max_arm_speed?: number };
}

const token = new URLSearchParams(location.search).get("token");
const headers: Record<string, string> = token ? { "X-R1-Token": token } : {};

export class Follow {
  /** following the bridge right now (the sim's own keys and pad sticks are ignored meanwhile) */
  active = false;
  private userOff = false;            // turned off by hand: stay off when the bridge comes back
  private bridgeUp = false;
  private choice: ArmsChoice = "alljoint";
  private status: StatusMsg | null = null;
  private st: BridgeState | null = null;
  private sticks: [number, number, number] | null = null;
  private stopAt = -Infinity;         // bridge time of the last STOP seen
  private lastStops?: number;
  private armW = 0;
  private pending: { name: string; until: number } | null = null;
  private toWalk = false;             // just turned on: put the robot's walk on once (a policy picked later stays)
  private ownArms = false;            // the 831 running was entered here at weight 1 (one picked by hand stays)
  private toggle: HTMLButtonElement;
  private armsSel: HTMLSelectElement;
  private line: HTMLElement;

  constructor(panelRoot: HTMLElement, private readonly send: (m: ToWorker) => void) {
    const sec = block(panelRoot, "Follow the bridge", "our controls");
    panelRoot.insertBefore(sec, panelRoot.children[2] ?? null);   // under the robot / terrain / policy setup
    this.toggle = button("Follow", { title: "Walk and move the arms as our bridge commands the robot (R1AI_BRIDGE_URL)",
                                     onclick: () => this.setActive(!this.active, true) });
    this.toggle.setAttribute("aria-pressed", "false");
    this.armsSel = el("select", { id: "sel-arms", title: "Policy at arm-SDK weight 1 (the robot enters 831)" });
    for (const k of Object.keys(ARMS_POLICIES) as ArmsChoice[]) this.armsSel.add(new Option(ARMS_LABEL[k], k));
    this.armsSel.onchange = () => { this.choice = this.armsSel.value as ArmsChoice; this.armsSel.blur(); };
    this.line = el("div.sub", { id: "follow-status" }, "looking for the bridge…");
    sec.append(el("div.form", null, el("label", { for: "sel-arms" }, "Arms"), this.armsSel),
               el("div.row", { style: "margin-top:6px" }, this.toggle), this.line);
    void this.poll();
  }

  setActive(on: boolean, byHand = false) {
    if (byHand) this.userOff = !on;
    if (on === this.active) return;
    this.active = on;
    this.toWalk = on;
    this.toggle.classList.toggle("on", on);
    this.toggle.setAttribute("aria-pressed", String(on));
    if (!on) {
      this.sticks = null;
      this.armW = 0;
      this.send({ t: "sticks", s: null });
      this.send({ t: "armSdk", weight: 0, q: {}, maxSpeed: 0 });
    }
    this.render();
  }

  onStatus(s: StatusMsg) { this.status = s; }

  snapshot() {
    return { active: this.active, bridgeUp: this.bridgeUp, choice: this.choice, sticks: this.sticks, armWeight: this.armW,
             policy: this.status?.policy, command: this.status?.command };
  }

  /** what the status block shows */
  row(): string {
    if (!this.bridgeUp) return "no bridge";
    if (!this.active) return "off";
    return this.sticks ? `sticks ly ${this.sticks[0].toFixed(2)} lx ${this.sticks[1].toFixed(2)} rx ${this.sticks[2].toFixed(2)}`
      : this.armW > 0 ? `arms w ${this.armW.toFixed(2)}` : "standing";
  }

  private async poll() {
    for (;;) {
      const t0 = performance.now();
      try {
        const r = await fetch("/api/state", { headers, cache: "no-store" });
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        this.st = (await r.json()) as BridgeState;
        if (!this.bridgeUp) { this.bridgeUp = true; if (!this.userOff) this.setActive(true); }
        if (this.active) this.apply(this.st);
      } catch {
        if (this.bridgeUp) { this.bridgeUp = false; this.setActive(false); }
      }
      this.render();
      await new Promise((res) => setTimeout(res, Math.max((this.bridgeUp ? 66 : 1000) - (performance.now() - t0), 0)));
    }
  }

  private apply(st: BridgeState) {
    // STOP: the counter when the bridge has one
    if (typeof st.stops === "number") {
      if (this.lastStops !== undefined && st.stops !== this.lastStops) this.stopAt = st.now;
      this.lastStops = st.stops;
    }
    // walking: the sticks of the last walk while it lasts
    const w = st.last_walk;
    let sticks: [number, number, number] | null = null;
    if (w && [w.vx ?? 0, w.vy ?? 0, w.wz ?? 0, w.duration ?? 0, w.t ?? 0].every(Number.isFinite) && (w.t ?? 0) > this.stopAt) {
      const s = sticksFor(w.vx ?? 0, w.vy ?? 0, w.wz ?? 0, w.duration ?? 0);
      const age = st.now - (w.t ?? 0);
      const stopped = typeof st.stops !== "number" && st.robot.moving === false && age > 0.6;   // past the start delay
      if (age < s.hold && !stopped && (s.ly || s.lx || s.rx)) sticks = [s.ly, s.lx, s.rx];
    }
    if (JSON.stringify(sticks) !== JSON.stringify(this.sticks)) {
      this.sticks = sticks;
      this.send({ t: "sticks", s: sticks });
    }
    // arms: the bridge's arm-SDK stream
    const a = st.arms;
    this.armW = a?.active && Number.isFinite(a.weight) ? Math.min(Math.max(a.weight, 0), 1) : 0;
    const q: Record<string, number> = {};
    for (const n of AIR_ARM_JOINTS) if (a?.targets && Number.isFinite(a.targets[n])) q[simJoint(n)] = a.targets[n];
    this.send({ t: "armSdk", weight: this.armW, q, maxSpeed: st.limits?.max_arm_speed ?? 1.5, hold: !!a?.blocked_by });
    this.choosePolicy();
  }

  /** 830 ↔ 831 like the firmware: into the arm-SDK policy at weight 1, back to 830 when the weight is 0 */
  private choosePolicy() {
    const s = this.status;
    if (!s || s.state !== "policy" || s.playback) return;
    const have = (name: string) => s.policies.some((p) => p.name === name);
    const byId = (ids: string[]) => ids.map((id) => s.policies.find((p) => p.name.split("/").pop() === id)?.name)
      .find((n): n is string => !!n);
    const armsPol = byId(ARMS_POLICIES[this.choice]);
    const allArms = new Set(Object.values(ARMS_POLICIES).flatMap((ids) => ids.map((id) => byId([id]))).filter(Boolean));
    const now = performance.now();
    if (this.pending && (s.policy === this.pending.name || now > this.pending.until)) this.pending = null;
    if (this.pending || !have(WALK_POLICY)) return;
    const go = (name: string, keepState: boolean) => {
      this.pending = { name, until: now + 4000 };
      this.send(keepState ? { t: "handover", name } : { t: "policy", name });
    };
    const inArms = allArms.has(s.policy), toWalk = this.toWalk;
    this.toWalk = false;
    if (inArms && (this.ownArms || toWalk)) {
      if (this.armW <= 0 || !armsPol) { this.ownArms = false; go(WALK_POLICY, true); }
      else if (s.policy !== armsPol) go(armsPol, true);
    } else if (inArms) return;
    else if (s.policy !== WALK_POLICY) { if (toWalk) go(WALK_POLICY, false); }   // a policy picked by hand stays
    else if (armsPol && this.armW >= 0.999) { this.ownArms = true; go(armsPol, true); }
  }

  private render() {
    const s = this.status, st = this.st;
    if (!this.bridgeUp) { this.line.textContent = "No bridge answers at /api (R1AI_BRIDGE_URL); the keys and pad drive."; return; }
    const parts: string[] = [`bridge: ${st?.robot.backend ?? "?"}${this.active ? "" : " (not following: the keys and pad drive)"}`];
    if (this.active) {
      parts.push(this.sticks ? `walk → sticks ly ${this.sticks[0].toFixed(2)}, lx ${this.sticks[1].toFixed(2)}, ` +
        `rx ${this.sticks[2].toFixed(2)}` : "sticks centred");
      if (this.armW > 0) parts.push(`arm SDK weight ${this.armW.toFixed(2)}`);
      if (s && this.sticks && s.command.every((v) => v === 0) && !s.needsCommand)
        parts.push(`${s.policy} ignores the sticks (command 0)`);
      if (s && !s.policies.some((p) => p.name === WALK_POLICY)) parts.push(`${WALK_POLICY} not imported`);
      else if (s && this.choice !== "stay" && !ARMS_POLICIES[this.choice].some((id) => s.policies.some((p) => p.name.split("/").pop() === id)))
        parts.push(`no ${ARMS_LABEL[this.choice]} pack: arms blend into 830`);
    }
    this.line.textContent = parts.join(" · ");
  }
}
