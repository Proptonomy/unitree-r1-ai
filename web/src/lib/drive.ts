// Manual driving, ported from the earlier plain-HTML viewer without changing what it sends:
// - while a key is held, a 0.4 s /api/walk is sent every 200 ms; never a walk queued behind a slow one;
// - letting go of the last key sends /api/stop; STOP (button, space) clears every held key and stops;
// - keys never drive while typing in a text field; Cmd/Ctrl/Alt chords never drive (macOS swallows their keyup);
// - keyup is never guarded, so a key released after focus moved into a text field still stops the walk;
// - losing window focus or hiding the tab stops a walk in progress.
// A gamepad drives through the same stream (left stick: forward/back and sideways, right stick: turn; B/circle is
// STOP), as the held "pad" key, so Follow and Wave back see it too. While the arms follow you live (the Me panel's
// Arms mode, window.r1.armsLive), letting go centres the sticks with a zero walk instead of /api/stop, which would
// hand the arms back; STOP still stops everything.
// `held` is the one Set vision-overlay.js reads through window.r1, so Follow and Wave back see manual driving.
import { post } from "./api";
import { createStore } from "./store";

export const VEL: Record<string, [number, number, number]> = {
  w: [0.3, 0, 0], s: [-0.2, 0, 0], a: [0, 0.15, 0], d: [0, -0.15, 0], q: [0, 0, 0.5], e: [0, 0, -0.5],
};
export const PAD = "pad";
const PAD_DEAD = 0.18;  // stick travel ignored around the centre (worn sticks rest a little off)
let padVel: [number, number, number] = [0, 0, 0];
export const held = new Set<string>();
/** What the pad shows: the lit keys and the command being sent. Display only; the interval below sends. */
export const driveStore = createStore({ keys: [] as string[], text: "idle", gamepad: "" });

function velocity(): [number, number, number] {
  let vx = 0, vy = 0, wz = 0;
  for (const k of held) {
    const v = k === PAD ? padVel : VEL[k];
    if (v) { vx += v[0]; vy += v[1]; wz += v[2]; }
  }
  return [vx, vy, wz];
}

let walkInFlight = false;
setInterval(async () => {
  if (!held.size || walkInFlight) return;
  const [vx, vy, wz] = velocity();
  walkInFlight = true;
  try { await post("/api/walk", { vx, vy, wz, duration: 0.4 }); } finally { walkInFlight = false; }
}, 200);

function showHeld() {
  const [vx, vy, wz] = velocity();
  const parts: string[] = [];
  if (vx) parts.push((vx > 0 ? "FWD " : "BACK ") + Math.abs(vx).toFixed(2) + " m/s");
  if (vy) parts.push((vy > 0 ? "LEFT " : "RIGHT ") + Math.abs(vy).toFixed(2) + " m/s");
  if (wz) parts.push((wz > 0 ? "TURN L " : "TURN R ") + Math.abs(wz).toFixed(2) + " rad/s");
  driveStore.set({ keys: [...held], text: held.size ? parts.join(" · ") || "holding" : "idle" });
}
/** The arms are following someone live: ending a drive must not hand them back. */
function armsLive(): boolean { return !!(window as unknown as { r1?: { armsLive?: boolean } }).r1?.armsLive; }
function endDrive() {
  if (armsLive()) post("/api/walk", { vx: 0, vy: 0, wz: 0, duration: 0.2 });
  else post("/api/stop");
}
export function press(k: string) { if (VEL[k]) { held.add(k); showHeld(); } }
export function releaseKey(k: string) { if (held.delete(k)) { showHeld(); if (!held.size) endDrive(); } }
export function stopAll() { held.clear(); padVel = [0, 0, 0]; showHeld(); post("/api/stop"); }

// -- gamepad (standard mapping: axes 0/1 left stick, 2 right stick x; button 1 = B / circle)
function dead(a: number): number {
  if (!Number.isFinite(a) || Math.abs(a) < PAD_DEAD) return 0;
  return Math.sign(a) * Math.min(1, (Math.abs(a) - PAD_DEAD) / (1 - PAD_DEAD));
}
/** Stick deflection (-1..1, x right, y down) -> velocity at the keyboard's scale. */
export function padToVel(lx: number, ly: number, rx: number): [number, number, number] {
  const f = -dead(ly), s = -dead(lx), t = -dead(rx);
  return [f * (f > 0 ? VEL.w[0] : -VEL.s[0]), s * VEL.a[1], t * VEL.q[2]];
}
let padIndex: number | null = null, stopWasDown = false;
function pollPad() {
  const pads = navigator.getGamepads ? navigator.getGamepads() : [];
  const gp = padIndex != null ? pads[padIndex] : [...pads].find((p) => p && p.connected) || null;
  if (!gp || !gp.connected) { if (held.has(PAD)) { padVel = [0, 0, 0]; releaseKey(PAD); } return; }
  padIndex = gp.index;
  const stopDown = !!gp.buttons[1]?.pressed;
  if (stopDown && !stopWasDown) stopAll();
  stopWasDown = stopDown;
  if (stopDown || document.hidden) return;
  const v = padToVel(gp.axes[0] ?? 0, gp.axes[1] ?? 0, gp.axes[2] ?? 0);
  const moving = v.some((x) => x !== 0);
  padVel = v;
  if (moving && !held.has(PAD)) { held.add(PAD); showHeld(); }
  else if (moving) showHeld();
  else if (held.has(PAD)) releaseKey(PAD);
}
addEventListener("gamepadconnected", (e) => {
  padIndex = (e as GamepadEvent).gamepad.index;
  driveStore.set({ gamepad: (e as GamepadEvent).gamepad.id });
});
addEventListener("gamepaddisconnected", (e) => {
  if ((e as GamepadEvent).gamepad.index !== padIndex) return;
  padIndex = null;
  driveStore.set({ gamepad: "" });
  if (held.has(PAD)) { padVel = [0, 0, 0]; releaseKey(PAD); }
});
setInterval(pollPad, 50);

export function typingIn(el: EventTarget | null): boolean {
  const e = el as HTMLElement | null;
  if (!e || !e.closest) return false;
  if (e.closest("textarea, select, [contenteditable]")) return true;
  return e.tagName === "INPUT" && !["checkbox", "radio", "button", "submit", "reset", "range"].includes((e as HTMLInputElement).type);
}

/** Keys the layout handles (Escape, M, H); they run after the typing check and before driving, as in the earlier plain-HTML viewer. */
export type UiKeys = (e: KeyboardEvent) => boolean;
let uiKeys: UiKeys = () => false;
export function setUiKeys(fn: UiKeys) { uiKeys = fn; }

addEventListener("keydown", (e) => {
  // checkboxes and buttons are not typing, so space still means STOP when one of them has focus
  if (typingIn(e.target)) return;
  if (e.key === " ") { e.preventDefault(); stopAll(); return; }
  if (uiKeys(e)) return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  press(e.key.toLowerCase());
});
addEventListener("keyup", (e) => releaseKey(e.key.toLowerCase()));
addEventListener("blur", () => { if (held.size) stopAll(); });
document.addEventListener("visibilitychange", () => { if (document.hidden && held.size) stopAll(); });
