// The maps and the body figure: canvases drawn from the state poll, outside React (ported from the earlier plain-HTML viewer).
// - memory map: GET /api/memory about once a second (dead-reckoned path, landmarks); x forward is drawn up;
// - sim map: the simulator's ground truth (/api/sim/world), refreshed while it is on screen;
// - both in the card and in the large view (M), each with its own framing: follow the robot, whole, or free (pan/zoom).
import { css, getJson, q } from "./api";
import type { Json } from "./api";
import { onState } from "./bridge";
import { createStore } from "./store";
import { uiStore } from "./ui";

type View = "memory" | "sim";
export const mapStore = createStore({
  memOk: false,
  hasWorld: false,
  view: "memory" as View,
  /** follow / whole / free, for the view on screen */
  mode: "follow" as "follow" | "whole" | "free",
  mem: null as Json,
});

const canvases: { memMap?: HTMLCanvasElement; map?: HTMLCanvasElement; big?: HTMLCanvasElement; body?: HTMLCanvasElement } = {};
export function registerCanvas(name: keyof typeof canvases, c: HTMLCanvasElement | null) {
  if (c) canvases[name] = c; else delete canvases[name];
}

let world: Json = null, mem: Json = null, lastPose: Json = null, viewChosen = false;
const view = () => mapStore.get().view;
const bigOpen = () => uiStore.get().bigMap && !uiStore.get().clean;
const shown = (c?: HTMLCanvasElement) => !!c && !c.hidden && c.clientWidth > 0;

// --- framing
const MAP_SPAN = 12;  // metres across the shorter side when following
type Frame = { mode: "follow" | "whole" | "free"; span: number; center: [number, number] | null };
const mapFrame: Record<View, Frame> = { memory: { mode: "follow", span: MAP_SPAN, center: null }, sim: { mode: "follow", span: MAP_SPAN, center: null } };
for (const k of ["memory", "sim"] as View[]) if (uiStore.get().mapMode[k] === "whole") mapFrame[k].mode = "whole";
type Xf = { s: number; cx: number; cy: number; W: number; H: number };
const xfs = new WeakMap<HTMLCanvasElement, Xf>();

function mapTransform(kind: View, W: number, H: number, bounds: number[], focus: [number, number], minSpan: number) {
  const v = mapFrame[kind];
  if (v.mode === "whole") {
    const pad = 10, [bx0, bx1, by0, by1] = bounds, sw = Math.max(bx1 - bx0, minSpan), sh = Math.max(by1 - by0, minSpan);
    return { s: Math.min((W - 2 * pad) / sw, (H - 2 * pad) / sh), cx: (bx0 + bx1) / 2, cy: (by0 + by1) / 2 };
  }
  const c = v.mode === "free" && v.center ? v.center : focus;
  return { s: Math.min(W, H) / v.span, cx: c[0], cy: c[1] };
}
function sizeCanvas(c: HTMLCanvasElement) {
  const dpr = devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight;
  if (c.hidden || !W || !H) return null;
  if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
  const g = c.getContext("2d")!;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  return { g, W, H };
}
function niceStep(m: number) { const e = Math.pow(10, Math.floor(Math.log10(m))), f = m / e; return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * e; }
function drawGrid(g: CanvasRenderingContext2D, W: number, H: number, s: number, cx: number, cy: number) {
  const step = niceStep(36 / s);
  g.strokeStyle = css("--line"); g.lineWidth = 1; g.setLineDash([]); g.beginPath();
  for (let v = Math.floor((cx - W / 2 / s) / step) * step; v <= cx + W / 2 / s; v += step) { const X = W / 2 + (v - cx) * s; g.moveTo(X, 0); g.lineTo(X, H); }
  for (let v = Math.floor((cy - H / 2 / s) / step) * step; v <= cy + H / 2 / s; v += step) { const Y = H / 2 - (v - cy) * s; g.moveTo(0, Y); g.lineTo(W, Y); }
  g.stroke();
}
const FONT = () => `600 11px ${css("--font-sans") || "system-ui"}`;
function drawScaleBar(g: CanvasRenderingContext2D, H: number, s: number) {
  const bar = niceStep(60 / s), bw = bar * s;
  g.lineCap = "butt"; g.setLineDash([]);
  g.strokeStyle = css("--ink"); g.lineWidth = 2; g.beginPath(); g.moveTo(10, H - 12); g.lineTo(10 + bw, H - 12);
  g.moveTo(10, H - 16); g.lineTo(10, H - 8); g.moveTo(10 + bw, H - 16); g.lineTo(10 + bw, H - 8); g.stroke();
  g.font = FONT(); g.fillStyle = css("--muted"); g.textBaseline = "bottom";
  g.fillText(bar < 1 ? Math.round(bar * 100) + " cm" : bar + " m", 14 + bw, H - 6);
}

// --- sim map. World x right, y up. Old "ideal" worlds have only room/pillars/door; "r1air" adds walls, boxes, people.
// Wall colours are the materials' own (data, not chrome).
const WALL_STYLE: Record<string, [string, number, number[]?]> = {
  wood_wall: ["rgb(139,107,74)", 3], stone_wall: ["rgb(150,150,150)", 3], glass: ["rgba(120,200,255,.85)", 2],
  glass_door: ["rgba(120,200,255,.85)", 2, [4, 3]], dark_door: ["rgb(120,75,45)", 4], curtain: ["rgb(170,80,110)", 2, [2, 3]],
  clear_glass: ["rgba(170,225,255,.9)", 2], stone_clad: ["rgb(205,190,160)", 3], shopfront: ["rgb(95,150,180)", 2],
  bar_front: ["rgb(170,120,75)", 2],
  door_frame: ["rgba(255,255,255,.35)", 1, [2, 4]],  // an open doorway: frame only, the robot walks through
};
const OVERHEAD: [string, number, number[]] = ["rgba(255,255,255,.22)", 1, [6, 4]];  // walls above head height: not obstacles
const REGION_FILL: Record<string, string> = { indoor: "rgba(255,255,255,.055)", shade: "rgba(140,170,255,.07)" };

function drawSim(c: HTMLCanvasElement, pose: Json) {
  const cv = sizeCanvas(c);
  if (!cv || !world) return;
  const { g, W, H } = cv, [x0, x1, y0, y1] = world.room;
  const t = mapTransform("sim", W, H, [x0, x1, y0, y1], [pose.x, pose.y], 2), { s, cx, cy } = t;
  xfs.set(c, { ...t, W, H });
  const P = (x: number, y: number): [number, number] => [W / 2 + (x - cx) * s, H / 2 - (y - cy) * s];
  const bg = css("--bg");
  g.fillStyle = "#0e0e0d"; g.fillRect(0, 0, W, H);  // outside the world a shade darker
  const [ax, ay] = P(x0, y1), [bx, by] = P(x1, y0);
  g.fillStyle = bg; g.fillRect(ax, ay, bx - ax, by - ay);
  if (world.regions && world.regions.length) {
    g.fillStyle = "rgba(255,200,90,.05)"; g.fillRect(ax, ay, bx - ax, by - ay);
    for (const r of world.regions) {
      const [rx0, ry0] = P(r.rect[0], r.rect[3]), [rx1, ry1] = P(r.rect[1], r.rect[2]);
      g.fillStyle = bg; g.fillRect(rx0, ry0, rx1 - rx0, ry1 - ry0);
      g.fillStyle = REGION_FILL[r.light] || "transparent"; g.fillRect(rx0, ry0, rx1 - rx0, ry1 - ry0);
    }
  }
  drawGrid(g, W, H, s, cx, cy);
  g.lineCap = "round";
  for (const w of world.walls || []) {
    const overhead = w.z && w.z[0] >= 2.0;
    const [col, width, dash] = overhead ? OVERHEAD : WALL_STYLE[w.mat] || [css("--muted"), 2];
    const [wax, way] = P(w.a[0], w.a[1]), [wbx, wby] = P(w.b[0], w.b[1]);
    g.strokeStyle = col; g.lineWidth = width; g.setLineDash(dash || []); g.beginPath(); g.moveTo(wax, way); g.lineTo(wbx, wby); g.stroke();
  }
  g.setLineDash([]);
  for (const b of world.boxes || []) {
    const [bcx, bcy] = P(b.pos[0], b.pos[1]), w = Math.max(b.size[0] * s, 2), d = Math.max(b.size[1] * s, 2);
    g.save(); g.translate(bcx, bcy); g.rotate(-(b.yaw_deg || 0) * Math.PI / 180);
    g.fillStyle = `rgb(${b.rgb})`; g.fillRect(-w / 2, -d / 2, w, d);
    g.strokeStyle = "rgba(0,0,0,.5)"; g.lineWidth = 1; g.strokeRect(-w / 2, -d / 2, w, d);
    g.restore();
  }
  for (const p of world.pillars || []) {
    const [a, b] = P(p.pos[0], p.pos[1]);
    g.fillStyle = `rgb(${p.rgb})`; g.beginPath(); g.arc(a, b, Math.max(p.r * s, 2), 0, 7); g.fill();
  }
  const d = world.door;
  if (d) {
    const a = d.a || [d.x, d.y0], b2 = d.b || [d.x, d.y1], [da, db] = P(a[0], a[1]), [dc, dd] = P(b2[0], b2[1]);
    g.strokeStyle = `rgb(${d.rgb})`; g.lineWidth = 5; g.beginPath(); g.moveTo(da, db); g.lineTo(dc, dd); g.stroke();
  }
  // people: warm dots with a facing tick; a light ring when walking
  const person = css("--warn");
  for (const p of world.people || []) {
    const [a, b] = P(p.pos[0], p.pos[1]), r = Math.max(0.22 * s, 3), f = (p.facing_deg || 0) * Math.PI / 180;
    g.fillStyle = person; g.beginPath(); g.arc(a, b, r, 0, 7); g.fill();
    g.strokeStyle = person; g.lineWidth = 2; g.beginPath(); g.moveTo(a, b); g.lineTo(a + Math.cos(f) * (r + 4), b - Math.sin(f) * (r + 4)); g.stroke();
    if (p.walking) { g.strokeStyle = "rgba(255,255,255,.85)"; g.lineWidth = 1.5; g.beginPath(); g.arc(a, b, r + 2, 0, 7); g.stroke(); }
  }
  for (const a of world.animals || []) {
    const [nx, ny] = P(a.pos[0], a.pos[1]), r = Math.max((a.radius || 0.22) * s, 2.5);
    const holder = (world.people || []).find((p: Json) => p.id === a.holder);
    if (holder) {
      const [hx, hy] = P(holder.pos[0], holder.pos[1]);
      g.strokeStyle = "rgba(214,167,106,.8)"; g.lineWidth = 1; g.setLineDash([2, 2]); g.beginPath(); g.moveTo(nx, ny); g.lineTo(hx, hy); g.stroke(); g.setLineDash([]);
    }
    g.fillStyle = "#d6a76a"; g.beginPath(); g.arc(nx, ny, r, 0, 7); g.fill();
    g.strokeStyle = "rgba(0,0,0,.6)"; g.lineWidth = 1; g.stroke();
  }
  const [rx, ry] = P(pose.x, pose.y), h = pose.heading_deg * Math.PI / 180, rr = Math.max(0.25 * s, 4);
  g.fillStyle = "rgba(255,255,255,0.14)"; g.beginPath(); g.moveTo(rx, ry);  // camera field of view
  g.arc(rx, ry, Math.max(1.6 * s, 24), -h - 1.27, -h + 1.27); g.closePath(); g.fill();
  g.fillStyle = css("--ink"); g.beginPath(); g.arc(rx, ry, rr, 0, 7); g.fill();
  g.strokeStyle = bg; g.lineWidth = 2; g.beginPath(); g.moveTo(rx, ry); g.lineTo(rx + Math.cos(h) * rr * 0.9, ry - Math.sin(h) * rr * 0.9); g.stroke();
  drawScaleBar(g, H, s);
}

// --- memory map: screen right = -y (robot's right), up = +x (forward at the session start)
function drawMem(c: HTMLCanvasElement) {
  const cv = sizeCanvas(c);
  if (!cv || !mem) return;
  const { g, W, H } = cv;
  const pts: [number, number][] = [[0, 0], ...(mem.path || []).map((p: number[]) => [p[0], p[1]]), ...(mem.landmarks || []).map((l: Json) => [l.x, l.y]), [mem.pose.x, mem.pose.y]];
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const [x, y] of pts) { const sx = -y, sy = x; x0 = Math.min(x0, sx); x1 = Math.max(x1, sx); y0 = Math.min(y0, sy); y1 = Math.max(y1, sy); }
  const t = mapTransform("memory", W, H, [x0, x1, y0, y1], [-mem.pose.y, mem.pose.x], 3), { s, cx, cy } = t;
  xfs.set(c, { ...t, W, H });
  const P = (x: number, y: number): [number, number] => [W / 2 + (-y - cx) * s, H / 2 - (x - cy) * s];
  g.fillStyle = css("--bg"); g.fillRect(0, 0, W, H);
  drawGrid(g, W, H, s, cx, cy);
  const [ox, oy] = P(0, 0);
  g.strokeStyle = css("--muted"); g.lineWidth = 1.5; g.beginPath(); g.arc(ox, oy, 4, 0, 7); g.stroke();  // start: a ring
  const path = mem.path || [];
  if (path.length > 1) {
    g.strokeStyle = css("--accent"); g.globalAlpha = 0.9; g.lineWidth = 2; g.lineJoin = g.lineCap = "round"; g.beginPath();
    path.forEach((p: number[], i: number) => { const [X, Y] = P(p[0], p[1]); if (i) g.lineTo(X, Y); else g.moveTo(X, Y); });
    g.stroke(); g.globalAlpha = 1;
  }
  g.font = FONT(); g.textBaseline = "middle";
  for (const l of mem.landmarks || []) {
    const [X, Y] = P(l.x, l.y);
    g.fillStyle = css("--warn"); g.beginPath(); g.arc(X, Y, 4, 0, 7); g.fill();
    const label = String(l.label || "").slice(0, 24);
    g.lineWidth = 3; g.strokeStyle = "rgba(0,0,0,.75)"; g.strokeText(label, X + 7, Y);
    g.fillStyle = css("--ink"); g.fillText(label, X + 7, Y);
  }
  const [rx, ry] = P(mem.pose.x, mem.pose.y), yaw = (+mem.pose.yaw_deg || 0) * Math.PI / 180;
  const dx = -Math.sin(yaw), dy = -Math.cos(yaw);  // heading on screen (yaw 0 = up)
  g.fillStyle = css("--ink"); g.strokeStyle = css("--bg"); g.lineWidth = 2; g.beginPath();
  g.moveTo(rx + dx * 11, ry + dy * 11);
  g.lineTo(rx - dx * 7 + dy * 7, ry - dy * 7 - dx * 7);
  g.lineTo(rx - dx * 3, ry - dy * 3);
  g.lineTo(rx - dx * 7 - dy * 7, ry - dy * 7 + dx * 7);
  g.closePath(); g.stroke(); g.fill();
  drawScaleBar(g, H, s);
}

export function redrawMaps() {
  if (view() === "memory") {
    if (shown(canvases.memMap)) drawMem(canvases.memMap!);
    if (bigOpen() && canvases.big) drawMem(canvases.big);
  } else if (world && lastPose) {
    if (shown(canvases.map)) drawSim(canvases.map!, lastPose);
    if (bigOpen() && canvases.big) drawSim(canvases.big, lastPose);
  }
}

// --- the robot's upper body, front view (as if facing the robot): robot +y (its left) is on the viewer's right
function drawBody(kp: Json) {
  const c = canvases.body;
  if (!c || !kp) return;
  const g = c.getContext("2d")!;
  g.clearRect(0, 0, c.width, c.height);
  const s = 300, P = (p: number[]) => [c.width / 2 + p[1] * s, c.height - 0.3 * s - p[2] * s];
  const line = (a: string, b: string, w: number, col: string) => {
    const [x0, y0] = P(kp[a]), [x1, y1] = P(kp[b]);
    g.strokeStyle = col; g.lineWidth = w; g.lineCap = "round"; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
  };
  const ink = css("--ink"), acc = css("--accent");
  line("pelvis", "neck", 8, ink);
  line("left_shoulder", "right_shoulder", 8, ink);
  line("neck", "head", 6, ink);
  for (const side of ["left", "right"]) {
    line(side + "_shoulder", side + "_elbow", 7, acc);
    line(side + "_elbow", side + "_wrist", 6, acc);
    line(side + "_wrist", side + "_hand", 5, acc);
  }
  const [hx, hy] = P(kp.head); g.fillStyle = ink; g.beginPath(); g.arc(hx, hy - 10, 16, 0, 7); g.fill();
  // forward reach of each hand (the canvas is shown at about half size, so the text is drawn large)
  g.fillStyle = css("--muted"); g.font = `600 22px ${css("--font-mono") || "monospace"}`;
  g.fillText(`R ${kp.right_hand[0].toFixed(2)} m`, 8, 24);
  g.textAlign = "right"; g.fillText(`L ${kp.left_hand[0].toFixed(2)} m`, c.width - 8, 24); g.textAlign = "left";
}

// --- view and framing controls
export function setMapView(v: View, chosen = false) {
  if (chosen) viewChosen = true;
  const st = mapStore.get();
  let next: View = world || v === "memory" ? v : "memory";
  if (!st.memOk) next = "sim";
  mapStore.set({ view: next, mode: mapFrame[next].mode });
  requestAnimationFrame(redrawMaps);
}
export function setMapMode(mode: "follow" | "whole" | "free") {
  const k = view(), v = mapFrame[k];
  v.mode = mode;
  if (mode !== "free") v.center = null;
  if (mode === "follow") v.span = MAP_SPAN;
  uiStore.set((s) => ({ mapMode: { ...s.mapMode, [k]: mode === "whole" ? "whole" : "follow" } }));
  mapStore.set({ mode });
  redrawMaps();
}
/** zoom keeps following the robot; from "whole" it continues from what is on screen, free to pan */
export function zoomMap(factor: number) {
  const k = view(), v = mapFrame[k];
  const c = bigOpen() && canvases.big ? canvases.big : k === "sim" ? canvases.map : canvases.memMap;
  const xf = c && xfs.get(c);
  if (v.mode === "whole" && xf) { v.mode = "free"; v.center = [xf.cx, xf.cy]; v.span = Math.min(xf.W, xf.H) / xf.s; }
  v.span = Math.min(Math.max(v.span * factor, 3), 300);
  mapStore.set({ mode: v.mode });
  redrawMaps();
}
/** drag to pan, two fingers to pinch, on the large map only (on a phone the card must still let the page scroll) */
export function attachPanZoom(c: HTMLCanvasElement) {
  const pointers = new Map<number, [number, number]>();
  let pinch: { d: number; span: number } | null = null;
  const down = (e: PointerEvent) => {
    try { c.setPointerCapture(e.pointerId); } catch { /* not capturable */ }
    pointers.set(e.pointerId, [e.clientX, e.clientY]);
    c.classList.add("dragging");
    if (pointers.size === 2) { const [a, b] = [...pointers.values()]; pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), span: mapFrame[view()].span }; }
  };
  const move = (e: PointerEvent) => {
    const prev = pointers.get(e.pointerId);
    if (!prev) return;
    const v = mapFrame[view()], xf = xfs.get(c);
    if (!xf) return;
    pointers.set(e.pointerId, [e.clientX, e.clientY]);
    if (pointers.size >= 2 && pinch) {
      const [a, b] = [...pointers.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
      if (v.mode === "whole") { v.mode = "free"; v.center = [xf.cx, xf.cy]; pinch.span = Math.min(xf.W, xf.H) / xf.s; }
      v.span = Math.min(Math.max(pinch.span * pinch.d / Math.max(d, 1), 3), 300);
    } else if (pointers.size === 1) {
      if (v.mode !== "free") { v.mode = "free"; v.center = [xf.cx, xf.cy]; v.span = Math.min(xf.W, xf.H) / xf.s; }
      v.center = [v.center![0] - (e.clientX - prev[0]) / xf.s, v.center![1] + (e.clientY - prev[1]) / xf.s];
    }
    mapStore.set({ mode: v.mode });
    redrawMaps();
  };
  const up = (e: PointerEvent) => {
    pointers.delete(e.pointerId);
    if (pointers.size < 2) pinch = null;
    if (!pointers.size) c.classList.remove("dragging");
  };
  c.addEventListener("pointerdown", down);
  c.addEventListener("pointermove", move);
  c.addEventListener("pointerup", up);
  c.addEventListener("pointercancel", up);
  return () => { c.removeEventListener("pointerdown", down); c.removeEventListener("pointermove", move); c.removeEventListener("pointerup", up); c.removeEventListener("pointercancel", up); };
}
export function wheelZoom(e: WheelEvent) { e.preventDefault(); zoomMap(Math.exp(e.deltaY * 0.0015)); }

// --- data
export function setMem(m: Json) {
  mem = m;
  const first = !mapStore.get().memOk;
  mapStore.set({ mem: m, memOk: true });
  if (first || !viewChosen) setMapView(viewChosen ? view() : "memory");
  else if (view() === "memory") redrawMaps();
}
async function memPoll() {
  try {
    const r = await fetch(q("/api/memory?path_points=1500"), { signal: AbortSignal.timeout(2500) });
    if (r.status === 404 && !mapStore.get().memOk) return;  // a bridge without memory: no map, no polling
    if (r.ok) setMem(await r.json());
  } catch { /* retry */ }
  setTimeout(memPoll, 1000);
}

let worldBusy = false;
export function startMaps() {
  getJson("/api/sim/world").then((w) => {
    world = w;
    if (!w) return;
    mapStore.set({ hasWorld: true });
    if (!mapStore.get().memOk) setMapView("sim");
  }).catch(() => {});
  memPoll();
  // people and animals move: refresh the world while the sim map is on screen
  setInterval(async () => {
    const onScreen = (view() === "sim" && shown(canvases.map)) || (bigOpen() && view() === "sim");
    if (!world || !(world.people || world.animals) || worldBusy || document.hidden || !onScreen) return;
    worldBusy = true;
    try { const r = await fetch(q("/api/sim/world"), { signal: AbortSignal.timeout(1500) }); if (r.ok) world = await r.json(); } catch { /* keep the last */ }
    finally { worldBusy = false; }
  }, 700);
  onState((s) => {
    if (s.robot.pose) { lastPose = s.robot.pose; if (world && view() === "sim") redrawMaps(); }
    drawBody(s.keypoints);
  });
}
