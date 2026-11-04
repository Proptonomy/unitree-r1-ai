// Shared client state: the hand targets the inputs steer and the page sends, and the latest frame from the server.

export type Side = "left" | "right";
export const HANDS: Side[] = ["left", "right"];
export const BED = { cx: 1.7, cy: 5.88, w: 1.6, l: 2.0, top: 0.55 };
// dex5.GRASP: the grasp point in the wrist frame
export const GRASP: Record<Side, [number, number, number]> = { left: [0.157, -0.082, 0.022], right: [0.157, 0.082, 0.022] };

export type GripMode = "auto" | "duvet" | "top";       // top: the opening's top layer only (pinch one layer)
export interface Target { pos: [number, number, number]; yaw: number; roll: number; grip: 0 | 1; mode: GripMode; }
export type Source = "keyboard" | "gamepad" | "webcam";
export type KbMode = "two" | "one";

export interface Frame {
  t: number; b: number[]; f: Record<string, number[]>;
  score: { inside: number; on_bed: number; success: boolean; [k: string]: unknown };
  held: Record<Side, number>; grip_kind: Record<Side, string | null>;
  wrists: Record<Side, { pos: number[]; quat: number[] }>;
  rtf: number; ack: number; rec: { rows: number; running: boolean; first_success: number | null };
  steps?: { id: string; label?: string; done: boolean }[] | Record<string, boolean>;   // the server's action points
  step?: number;                                                   // index of the server's current step
  hands?: Record<Side, { holding: string; cover_points: number; duvet_points: number; grip: number; height: number;
    grip_force?: number; press_force?: number; grip_limit?: number; reach?: { out: number; lean_deg: number } }>;
  acks?: Record<string, number>;
}
export interface Session { date: string; tasks: Record<string, { saved: number; success: number; minutes: number; success_rate: number }>; total?: any; pipeline_tests?: number; }
export interface Status { session?: Session; claims?: Record<Side, { client: string; name: string } | null>; grip_rule?: string; text: string; task: string; seed: number; id: string; running: boolean; home?: Record<Side, { pos: number[]; quat: number[] }>; tasks?: Record<string, string>; saved?: string; edges?: boolean; }

export const S = {
  tgt: {} as Record<Side, Target>,
  sel: "right" as Side | "both",
  src: ((): Source => { try { return (localStorage.getItem("teleop.src") as Source) || "keyboard"; } catch { return "keyboard"; } })(),
  kbMode: ((): KbMode => { try { return (localStorage.getItem("teleop.kbMode") as KbMode) || "two"; } catch { return "two"; } })(),
  kbHand: "left" as Side,          // in two-hands mode: the hand the keyboard drives (the trackpad drives the other)
  task: "cover_on",
  tasks: {} as Record<string, string>,
  status: null as Status | null,
  frame: null as Frame | null,
  ready: false,                    // targets initialised for the current episode: only then are actions sent
  active: false,                   // this page has had input from its user: until then it only watches (another tab or
                                   // player may be driving; a fresh tab must never send its own hand targets over theirs)
  dirty: true,
  inputExtra: null as unknown,
};

export function resetTargets(home?: Status["home"]) {
  for (const s of HANDS) {
    S.tgt[s] = { pos: home ? (home[s].pos.slice(0, 3) as Target["pos"]) : [1.3, 4.6, 0.9], yaw: Math.PI / 2, roll: 0, grip: 0, mode: "auto" };
  }
}
resetTargets();

export const selected = (): Side[] => (S.sel === "both" ? HANDS : [S.sel]);
export const other = (s: Side): Side => (s === "left" ? "right" : "left");

export function clampTarget(t: Target) {
  t.pos[0] = Math.min(BED.cx + 1.3, Math.max(BED.cx - 1.3, t.pos[0]));
  t.pos[1] = Math.min(BED.cy + BED.l / 2 + 0.2, Math.max(BED.cy - BED.l / 2 - 1.0, t.pos[1]));
  t.pos[2] = Math.min(1.7, Math.max(0.05, t.pos[2]));
  t.roll = Math.max(-1.4, Math.min(1.4, t.roll));
}

// A reload (or a hot update) mid-episode must not snap the hands home: keep the targets per tab and restore them
// when the server says the same episode is still running.
export function persistTargets() {
  if (!S.status || !S.ready) return;
  try { sessionStorage.setItem("teleop.tgt", JSON.stringify({ id: S.status.id, tgt: S.tgt, sel: S.sel })); } catch { /* private mode */ }
}
export function restoreTargets(id: string): boolean {
  try {
    const v = JSON.parse(sessionStorage.getItem("teleop.tgt") || "null");
    if (v && v.id === id) { Object.assign(S.tgt, v.tgt); S.sel = v.sel; return true; }
  } catch { /* nothing stored */ }
  return false;
}
export function store(key: string, value: string) { try { localStorage.setItem(key, value); } catch { /* private mode */ } }

// quaternions (w, x, y, z), as scene.palm_down_quat
export const qmul = (a: number[], b: number[]) => [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
  a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]];
export function palmDown(side: Side, yaw: number, roll: number) {
  const r = side === "left" ? Math.PI / 2 + roll : -Math.PI / 2 - roll;
  return qmul([Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)], [Math.cos(r / 2), Math.sin(r / 2), 0, 0]);
}
export function rotate(q: number[], v: number[]) { const t = qmul(qmul(q, [0, ...v]), [q[0], -q[1], -q[2], -q[3]]); return [t[1], t[2], t[3]]; }
export const graspPoint = (side: Side, pos: number[], quat: number[]) => rotate(quat, GRASP[side]).map((v, i) => v + pos[i]);
