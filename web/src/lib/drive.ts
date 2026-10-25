// Manual driving, ported from the earlier plain-HTML viewer without changing what it sends:
// - while a key is held, a 0.4 s /api/walk is sent every 200 ms; never a walk queued behind a slow one;
// - letting go of the last key sends /api/stop; STOP (button, space) clears every held key and stops;
// - keys never drive while typing in a text field; Cmd/Ctrl/Alt chords never drive (macOS swallows their keyup);
// - keyup is never guarded, so a key released after focus moved into a text field still stops the walk;
// - losing window focus or hiding the tab stops a walk in progress.
// `held` is the one Set vision-overlay.js reads through window.r1, so Follow and Wave back see manual driving.
import { post } from "./api";
import { createStore } from "./store";

export const VEL: Record<string, [number, number, number]> = {
  w: [0.3, 0, 0], s: [-0.2, 0, 0], a: [0, 0.15, 0], d: [0, -0.15, 0], q: [0, 0, 0.5], e: [0, 0, -0.5],
};
export const held = new Set<string>();
/** What the pad shows: the lit keys and the command being sent. Display only; the interval below sends. */
export const driveStore = createStore({ keys: [] as string[], text: "idle" });

let walkInFlight = false;
setInterval(async () => {
  if (!held.size || walkInFlight) return;
  let vx = 0, vy = 0, wz = 0;
  for (const k of held) { vx += VEL[k][0]; vy += VEL[k][1]; wz += VEL[k][2]; }
  walkInFlight = true;
  try { await post("/api/walk", { vx, vy, wz, duration: 0.4 }); } finally { walkInFlight = false; }
}, 200);

function showHeld() {
  let vx = 0, vy = 0, wz = 0;
  for (const k of held) { vx += VEL[k][0]; vy += VEL[k][1]; wz += VEL[k][2]; }
  const parts: string[] = [];
  if (vx) parts.push((vx > 0 ? "FWD " : "BACK ") + Math.abs(vx).toFixed(2) + " m/s");
  if (vy) parts.push((vy > 0 ? "LEFT " : "RIGHT ") + Math.abs(vy).toFixed(2) + " m/s");
  if (wz) parts.push((wz > 0 ? "TURN L " : "TURN R ") + Math.abs(wz).toFixed(2) + " rad/s");
  driveStore.set({ keys: [...held], text: held.size ? parts.join(" · ") || "holding" : "idle" });
}
export function press(k: string) { if (VEL[k]) { held.add(k); showHeld(); } }
export function releaseKey(k: string) { if (held.delete(k)) { showHeld(); if (!held.size) post("/api/stop"); } }
export function stopAll() { held.clear(); showHeld(); post("/api/stop"); }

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
