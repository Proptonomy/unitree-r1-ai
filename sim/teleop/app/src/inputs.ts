// Inputs: keyboard + trackpad (two hands at once, or one at a time), gamepad, webcam. Each steers S.tgt.
import { HANDS, S, clampTarget, other, selected, type GripMode, type Side } from "./state";
import { camAxes, planeHit, renderer } from "./view";

export const keys = new Set<string>();
const move = (sides: Side[], dx: number, dy: number, dz: number) => {
  for (const s of sides) { const t = S.tgt[s]; t.pos[0] += dx; t.pos[1] += dy; t.pos[2] += dz; clampTarget(t); }
  if (dx || dy || dz) S.dirty = true;
};
export const kbHands = (): Side[] => (S.kbMode === "two" ? [S.kbHand] : selected());
export const padHands = (): Side[] => (S.kbMode === "two" ? [other(S.kbHand)] : selected());

export const gripMode = (e: { shiftKey: boolean; altKey: boolean }): GripMode => (e.shiftKey ? "duvet" : e.altKey ? "top" : "auto");
export function toggleGrip(sides: Side[], mode: GripMode) {
  const close = !sides.every((s) => S.tgt[s].grip);
  for (const s of sides) { S.tgt[s].grip = close ? 1 : 0; if (close) S.tgt[s].mode = mode; }
  S.dirty = true;
}

// ---------- keyboard ----------
export function keyboardTick(dt: number) {
  const v = 0.35 * dt, vz = 0.3 * dt, w = 1.6 * dt;
  const { fwd, right } = camAxes();
  let f = 0, r = 0, dz = 0;
  if (S.kbMode === "two") {
    if (keys.has("w")) f += v; if (keys.has("s")) f -= v;
    if (keys.has("d")) r += v; if (keys.has("a")) r -= v;
    if (keys.has("e")) dz += vz; if (keys.has("q")) dz -= vz;
    move(kbHands(), f * fwd[0] + r * right[0], f * fwd[1] + r * right[1], dz);
    const k = S.tgt[S.kbHand], p = S.tgt[other(S.kbHand)];
    if (keys.has("z")) { k.yaw += w; S.dirty = true; } if (keys.has("c")) { k.yaw -= w; S.dirty = true; }
    if (keys.has(",")) { p.yaw += w; S.dirty = true; } if (keys.has(".")) { p.yaw -= w; S.dirty = true; }
  } else {
    if (keys.has("arrowup")) f += v; if (keys.has("arrowdown")) f -= v;
    if (keys.has("arrowright")) r += v; if (keys.has("arrowleft")) r -= v;
    if (keys.has("w")) dz += vz; if (keys.has("s")) dz -= vz;
    move(selected(), f * fwd[0] + r * right[0], f * fwd[1] + r * right[1], dz);
    for (const s of selected()) {
      const t = S.tgt[s];
      if (keys.has("q")) { t.yaw += w; S.dirty = true; } if (keys.has("e")) { t.yaw -= w; S.dirty = true; }
      if (keys.has("z")) { t.roll -= w; S.dirty = true; } if (keys.has("c")) { t.roll += w; S.dirty = true; }
      clampTarget(t);
    }
  }
  if (S.src === "webcam") {           // height for the webcam's hands from the keyboard too
    let h = 0; if (keys.has("e")) h += vz; if (keys.has("q")) h -= vz;
    if (h && S.kbMode === "one") move(HANDS, 0, 0, h);
  }
}

// ---------- trackpad / mouse ----------
let lastPtr: [number, number] | null = null;
const cv = renderer.domElement;
cv.addEventListener("pointermove", (e) => {
  if (S.src !== "keyboard" || e.buttons & 2 || !S.active) { lastPtr = null; return; }
  const sides = padHands();
  const z = sides.reduce((a, s) => a + S.tgt[s].pos[2], 0) / sides.length;
  if (lastPtr) {
    const a = planeHit(lastPtr[0], lastPtr[1], z), b = planeHit(e.clientX, e.clientY, z);
    if (a && b) { const dx = b[0] - a[0], dy = b[1] - a[1]; if (Math.hypot(dx, dy) < 0.5) move(sides, dx, dy, 0); }
  }
  lastPtr = [e.clientX, e.clientY];
});
cv.addEventListener("pointerleave", () => { lastPtr = null; });
cv.addEventListener("pointerdown", (e) => { if (e.button === 0 && S.src === "keyboard") toggleGrip(padHands(), gripMode(e)); });
cv.addEventListener("contextmenu", (e) => e.preventDefault());
export function onWheel(e: WheelEvent, zoom: (f: number) => void) {
  e.preventDefault();
  if (e.ctrlKey) { zoom(Math.exp(e.deltaY * 0.01)); return; }          // trackpad pinch
  // a trackpad's scroll deltas are small: 3 ticks moved the hand only 2 cm at 0.0008, so this is faster
  if (S.src === "keyboard") move(padHands(), 0, 0, -e.deltaY * (e.deltaMode ? 0.03 : 0.002));
}

// ---------- gamepad (standard mapping, as sim/mujoco-web/src/input/gamepad.ts) ----------
// By position: 0 bottom, 1 right, 2 left, 3 top face button. A Switch Pro controller in Chrome uses the same
// positions (its labels differ: bottom is B), so the mapping below is by position and the help names both.
const BTN = { A: 0, B: 1, X: 2, Y: 3, LB: 4, RB: 5, LT: 6, RT: 7, BACK: 8, START: 9 };
let padPrev: boolean[] = [];
export function pad(): Gamepad | null { for (const p of navigator.getGamepads ? navigator.getGamepads() : []) if (p && p.connected && !/LED Controller/i.test(p.id)) return p; return null; }
export function gamepadTick(dt: number, on: { reset: () => void; save: () => void; discard: () => void; view: () => void }) {
  const p = pad(); if (!p) return;
  if (p.buttons.some((b) => b.pressed) || p.axes.some((a) => Math.abs(a) > 0.3)) S.active = true;
  const dzf = (x: number) => (Math.abs(x) < 0.12 ? 0 : (x - Math.sign(x) * 0.12) / 0.88);
  const ax = p.axes.map(dzf), bt = p.buttons.map((b) => b.pressed), val = p.buttons.map((b) => b.value);
  const press = (i: number) => bt[i] && !padPrev[i];
  const { fwd, right } = camAxes();
  for (const [s, ix, iy, lb, trig] of [["left", 0, 1, BTN.LB, BTN.LT], ["right", 2, 3, BTN.RB, BTN.RT]] as const) {
    const t = S.tgt[s], x = ax[ix] || 0, y = -(ax[iy] || 0);
    if (bt[lb]) { t.pos[2] += 0.3 * y * dt; t.yaw -= 1.6 * x * dt; }
    else { const v = 0.45 * dt; t.pos[0] += v * (y * fwd[0] + x * right[0]); t.pos[1] += v * (y * fwd[1] + x * right[1]); }
    // the trigger is analog: hysteresis so a half-pressed trigger doesn't flicker the grip
    if (!t.grip && val[trig] > 0.6) { t.grip = 1; t.mode = bt[BTN.X] ? "duvet" : "auto"; }
    else if (t.grip && val[trig] < 0.3) t.grip = 0;
    clampTarget(t);
  }
  if (press(BTN.Y)) on.reset(); if (press(BTN.START)) on.save(); if (press(BTN.BACK)) on.discard(); if (press(BTN.B)) on.view();
  padPrev = bt; S.dirty = true;
}

// ---------- webcam: MediaPipe hand landmarks in the browser (no video leaves the page) ----------
class OneEuro {      // Casiez et al. 2012
  x: number | null = null; dx = 0; t = 0;
  constructor(public minCut = 1.2, public beta = 4.0, public dCut = 1.0) {}
  filter(x: number, t: number) {
    if (this.x == null) { this.x = x; this.t = t; return x; }
    const dt = Math.max(1e-3, t - this.t); this.t = t;
    const a = (c: number) => 1 / (1 + 1 / (2 * Math.PI * c * dt));
    const d = (x - this.x) / dt; this.dx += a(this.dCut) * (d - this.dx);
    this.x += a(this.minCut + this.beta * Math.abs(this.dx)) * (x - this.x); return this.x;
  }
}
const $ = (id: string) => document.getElementById(id) as any;
let cam: { hl: any; video: HTMLVideoElement; last: number; ms: number[] } | null = null;
export const camQuality: Record<Side, number> = { left: 0, right: 0 };     // 0 lost .. 1 tracked, for the HUD
const MP = "0.10.14";
export async function startWebcam() {
  $("cam").style.display = "block"; $("camtxt").textContent = "loading hand tracking…";
  try {
    const url = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP}/vision_bundle.mjs`;
    const { FilesetResolver, HandLandmarker } = await import(/* @vite-ignore */ url);
    const fs = await FilesetResolver.forVisionTasks(`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP}/wasm`);
    const hl = await HandLandmarker.createFromOptions(fs, { baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", delegate: "GPU" }, runningMode: "VIDEO", numHands: 2, minHandDetectionConfidence: 0.6, minTrackingConfidence: 0.5 });
    const video = $("video") as HTMLVideoElement;
    $("camtxt").textContent = "allow the camera in the address bar…";
    video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: "user" }, audio: false });
    await video.play();
    cam = { hl, video, last: -1, ms: [] };
    $("camtxt").textContent = "webcam on";
    return true;
  } catch (err: any) {
    $("camtxt").textContent = "webcam failed: " + (err?.message ?? err);
    cam = null; return false;
  }
}
export function stopWebcam() {
  if (cam) { for (const t of (cam.video.srcObject as MediaStream).getTracks()) t.stop(); cam = null; }
  $("cam").style.display = "none"; S.inputExtra = null; camQuality.left = camQuality.right = 0;
}
const D = (a: any, b: any) => Math.hypot(a.x - b.x, a.y - b.y, (a.z || 0) - (b.z || 0));
export function webcamTick(now: number) {
  if (!cam || cam.video.readyState < 2 || cam.video.currentTime === cam.last) return;
  cam.last = cam.video.currentTime;
  const t0 = performance.now(), res = cam.hl.detectForVideo(cam.video, now);
  cam.ms.push(performance.now() - t0); if (cam.ms.length > 30) cam.ms.shift();
  const W = cam.video.videoWidth, H = cam.video.videoHeight;
  const found = applyHands(res, W, H, now);
  const c = $("camdraw") as HTMLCanvasElement; c.width = W; c.height = H; const g = c.getContext("2d")!;
  const lms = res.landmarks || [];
  for (const s of HANDS) { const i = found[s]; if (i === undefined) continue; g.fillStyle = s === "left" ? "#5aa2ff" : "#ff9440"; for (const p of lms[i]) { g.beginPath(); g.arc(p.x * W, p.y * H, 3, 0, 7); g.fill(); } }
  const ms = [...cam.ms].sort((a, b) => a - b)[cam.ms.length >> 1];
  $("camtxt").textContent = `${lms.length} hand(s) · ${ms.toFixed(0)} ms/frame · hold H: up/down = height`;
}
// MediaPipe result -> hand targets (also driven by scripted checks with synthetic landmarks). One camera sees left/
// right and up/down well and distance poorly, so: image left/right = across the bed, image up/down = forward/back
// (pulling the hand down pulls the robot hand back, as on a trackpad), and height while H is held (or E/Q).
// Measuring forward/back from the hand's apparent size did not register a pull back at all (the user's test).
const camHands = {} as Record<Side, { f: OneEuro[]; anchor: any; grip: 0 | 1; ang: number | null; seen: number }>;
for (const s of HANDS) camHands[s] = { f: [0, 1, 2, 3].map(() => new OneEuro()), anchor: null, grip: 0, ang: null, seen: 0 };
export function applyHands(res: any, W: number, H: number, now: number) {
  const lms = res.landmarks || [], wl = res.worldLandmarks || [], hd = res.handedness || res.handednesses || [];
  // which detected hand is which: two hands by where they are in the image (the user's left hand is on the raw
  // image's right), one hand by MediaPipe's label (it assumes a mirrored image, so it is swapped here)
  const found: Partial<Record<Side, number>> = {};
  if (lms.length === 2) { const [i, j] = lms[0][0].x > lms[1][0].x ? [0, 1] : [1, 0]; found.left = i; found.right = j; }
  else if (lms.length === 1) found[(hd[0]?.[0]?.categoryName === "Left") ? "right" : "left"] = 0;
  if ($("camswap").checked) { const l = found.left; found.left = found.right; found.right = l; for (const k of HANDS) if (found[k] === undefined) delete found[k]; }
  const scale = Number($("camscale").value) || 1.4, keyClutch = $("clutch").value === "key", heightMode = keys.has("h");
  const { fwd, right } = camAxes(), extra: any = { hands: {}, height_mode: heightMode }, tsec = now / 1000;
  for (const s of HANDS) {
    const h = camHands[s], i = found[s];
    camQuality[s] = Math.max(0, camQuality[s] - 0.15);
    if (i === undefined) { h.anchor = null; h.ang = null; continue; }      // lost: auto-clutch, nothing jumps
    camQuality[s] = 1;
    S.active = true;
    const L = lms[i], Wd = wl[i] || L;
    let ang = Math.atan2(-(L[9].y - L[0].y) * H, -(L[9].x - L[0].x) * W);   // fingers' direction, mirrored image
    if (h.ang != null) ang = h.ang + Math.atan2(Math.sin(ang - h.ang), Math.cos(ang - h.ang));
    h.ang = ang;
    const n = (() => { const a = [Wd[5].x - Wd[0].x, Wd[5].y - Wd[0].y, Wd[5].z - Wd[0].z], b = [Wd[17].x - Wd[0].x, Wd[17].y - Wd[0].y, Wd[17].z - Wd[0].z]; return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; })();
    const tilt = Math.atan2(n[0], Math.abs(n[2]) + 1e-6) * (s === "left" ? 1 : -1);
    const u = h.f[0].filter(1 - L[0].x, tsec), v = h.f[1].filter(1 - L[0].y, tsec);
    const yaw = h.f[2].filter(ang, tsec), roll = h.f[3].filter(tilt, tsec);
    const pinch = D(Wd[4], Wd[8]) / Math.max(1e-6, D(Wd[0], Wd[9]));
    const curl = [8, 12, 16, 20].reduce((a, k) => a + D(Wd[k], Wd[0]), 0) / 4 / Math.max(1e-6, D(Wd[0], Wd[9]));
    const fist = curl < 1.15;
    if (!h.grip && pinch < 0.28 && !fist) h.grip = 1; else if (h.grip && pinch > 0.45) h.grip = 0;
    const engaged = !fist && (!keyClutch || keys.has("x"));
    const t = S.tgt[s];
    // re-anchor when the clutch opens and when height mode toggles, so switching axes never jumps the hand
    if (!engaged || (h.anchor && h.anchor.heightMode !== heightMode)) h.anchor = null;
    if (engaged && !h.anchor) h.anchor = { u, v, yaw, roll, heightMode, pos: [...t.pos], tyaw: t.yaw, troll: t.roll };
    else if (engaged) {
      const a = h.anchor, du = scale * (u - a.u), dv = scale * (v - a.v);
      const fb = heightMode ? 0 : dv, up = heightMode ? 0.8 * dv : 0;
      t.pos = [a.pos[0] + du * right[0] + fb * fwd[0], a.pos[1] + du * right[1] + fb * fwd[1], a.pos[2] + up];
      t.yaw = a.tyaw + (yaw - a.yaw); t.roll = a.troll + 0.8 * (roll - a.roll);
      clampTarget(t);
    }
    if (t.grip !== h.grip) { t.grip = h.grip; t.mode = keys.has("shift") ? "duvet" : "auto"; }
    extra.hands[s] = { lm: L.map((p: any) => [+p.x.toFixed(4), +p.y.toFixed(4), +p.z.toFixed(4)]), pinch: +pinch.toFixed(3), fist, engaged };
    S.dirty = true;
  }
  S.inputExtra = extra;
  return found;
}
