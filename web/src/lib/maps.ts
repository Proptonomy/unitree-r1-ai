// The maps and the body figure: canvases drawn from the state poll, outside React (ported from the earlier plain-HTML viewer).
// - memory map: GET /api/memory about once a second (dead-reckoned path, landmarks); x forward is drawn up;
// - sim map: the simulator's ground truth (/api/sim/world), refreshed while it is on screen;
// - both in the card and in the large view (M), each with its own framing: follow the robot, whole, or free (pan/zoom).
import { css, getJson, q } from "./api";
import type { Json } from "./api";
import { onState } from "./bridge";
import { R1_AIR_MESHES } from "./r1Meshes";
import { createStore } from "./store";
import { uiStore } from "./ui";
import { canvasToWorld, mapObjects, objectKey, pickObject } from "./map-targets";
import type { MapObject } from "./map-targets";

type View = "memory" | "sim";
export const mapStore = createStore({
  memOk: false,
  hasWorld: false,
  view: "memory" as View,
  /** follow / whole / free, for the view on screen */
  mode: "follow" as "follow" | "whole" | "free",
  mem: null as Json,
  objects: [] as MapObject[],
  selected: null as MapObject | null,
  simPose: null as Json,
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

function syncObjects() {
  const objects = mapObjects(view(), view() === "memory" ? mem : world), selected = mapStore.get().selected;
  const current = selected && objects.find((o) => objectKey(o) === objectKey(selected) && o.map_id === selected.map_id && o.label === selected.label);
  mapStore.set({ objects, selected: current || null });
}
export function selectMapObject(object: MapObject | null) { mapStore.set({ selected: object }); redrawMaps(); }

function drawPlannedPath(g: CanvasRenderingContext2D, P: (x: number, y: number) => [number, number]) {
  const plan: number[][] = mem?.planned_path || [];
  if (plan.length < 2) return;
  g.save();
  g.strokeStyle = "#22d3ee";
  g.lineWidth = 2.5;
  g.setLineDash([5, 4]);
  g.lineJoin = g.lineCap = "round";
  g.beginPath();
  plan.forEach((pt: number[], i: number) => {
    const [X, Y] = P(pt[0], pt[1]);
    if (i) g.lineTo(X, Y);
    else g.moveTo(X, Y);
  });
  g.stroke();
  g.setLineDash([]);
  g.fillStyle = "#22d3ee";
  for (let i = 1; i < plan.length; i++) {
    const [X, Y] = P(plan[i][0], plan[i][1]);
    g.beginPath();
    g.arc(X, Y, i === plan.length - 1 ? 4.5 : 3, 0, Math.PI * 2);
    g.fill();
  }
  g.restore();
}

function drawSelection(g: CanvasRenderingContext2D, P: (x: number, y: number) => [number, number], s: number) {
  const o = mapStore.get().selected;
  if (!o || o.source !== view()) return;
  const [x, y] = P(o.x, o.y);
  g.save(); g.strokeStyle = css("--accent"); g.lineWidth = 2.5; g.setLineDash([]);
  g.beginPath(); g.arc(x, y, Math.max(11, (o.radius || 0.25) * s + 5), 0, Math.PI * 2); g.stroke();
  g.font = FONT(); g.textBaseline = "bottom"; g.lineWidth = 4; g.strokeStyle = css("--bg");
  g.strokeText(o.label, x + 14, y - 12); g.fillStyle = css("--ink"); g.fillText(o.label, x + 14, y - 12); g.restore();
}

export function attachMapPicking(c: HTMLCanvasElement) {
  let start: { id: number; x: number; y: number } | null = null, dragged = false;
  const pointers = new Set<number>();
  const at = (e: PointerEvent) => {
    const xf = xfs.get(c), rect = c.getBoundingClientRect();
    if (!xf || !rect.width || !rect.height) return null;
    const [x, y] = canvasToWorld(view(), (e.clientX - rect.left) * xf.W / rect.width, (e.clientY - rect.top) * xf.H / rect.height, xf);
    return pickObject(mapStore.get().objects, x, y, 12 / xf.s);
  };
  const down = (e: PointerEvent) => {
    if (e.button !== 0) return;
    if (!pointers.size) { start = { id: e.pointerId, x: e.clientX, y: e.clientY }; dragged = false; }
    pointers.add(e.pointerId);
    if (pointers.size > 1) dragged = true;
  };
  const move = (e: PointerEvent) => {
    if (start && Math.hypot(e.clientX - start.x, e.clientY - start.y) >= 6) dragged = true;
    if (!start) { const hit = at(e); c.title = hit ? hit.label : "Select a map object"; }
  };
  const up = (e: PointerEvent) => {
    if (start?.id === e.pointerId && !dragged && e.type !== "pointercancel") selectMapObject(at(e));
    pointers.delete(e.pointerId);
    if (!pointers.size) start = null;
  };
  c.addEventListener("pointerdown", down); c.addEventListener("pointermove", move);
  c.addEventListener("pointerup", up); c.addEventListener("pointercancel", up);
  return () => { c.removeEventListener("pointerdown", down); c.removeEventListener("pointermove", move); c.removeEventListener("pointerup", up); c.removeEventListener("pointercancel", up); };
}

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
  drawPlannedPath(g, P);
  const [rx, ry] = P(pose.x, pose.y), h = pose.heading_deg * Math.PI / 180, rr = Math.max(0.25 * s, 4);
  g.fillStyle = "rgba(255,255,255,0.14)"; g.beginPath(); g.moveTo(rx, ry);  // camera field of view
  g.arc(rx, ry, Math.max(1.6 * s, 24), -h - 1.27, -h + 1.27); g.closePath(); g.fill();
  g.fillStyle = css("--ink"); g.beginPath(); g.arc(rx, ry, rr, 0, 7); g.fill();
  g.strokeStyle = bg; g.lineWidth = 2; g.beginPath(); g.moveTo(rx, ry); g.lineTo(rx + Math.cos(h) * rr * 0.9, ry - Math.sin(h) * rr * 0.9); g.stroke();
  drawScaleBar(g, H, s);
  drawSelection(g, P, s);
}

// --- memory map: screen right = -y (robot's right), up = +x (forward at the session start)
// What the live depth worker has mapped, seen from above (GET /api/recon/live/topdown[.png]): seen floor faint, obstacles
// 0.10-1.60 m above the floor that are on no wall in sand, unknown left clear; the walls come as straight segments in the
// JSON ("walls": [[x1, y1, x2, y2]] map metres) and are drawn as lines. The image is already in this map's screen
// orientation; its JSON gives the top-left corner in map metres. Polled every 2 s while a session is recorded; drawn under the path.
let topdown: { meta: Json; img: HTMLImageElement; session: string } | null = null;
async function topdownPoll() {
  const sess = mem?.session ? String(mem.session).split("/").pop() || null : null;
  try {
    if (!sess) topdown = null;
    else if (!document.hidden) {
      const meta = await getJson("/api/recon/live/topdown?name=" + encodeURIComponent(sess)).catch(() => null);
      if (meta && (!topdown || topdown.session !== sess || topdown.meta.version !== meta.version)) {
        const img = new Image();
        img.src = q("/api/recon/live/topdown.png?name=" + encodeURIComponent(sess) + "&v=" + meta.version);
        await img.decode();
        topdown = { meta, img, session: sess };
        if (view() === "memory") redrawMaps();
      }
    }
  } catch { /* next time */ }
  setTimeout(topdownPoll, 2000);
}

function drawMem(c: HTMLCanvasElement) {
  const cv = sizeCanvas(c);
  if (!cv || !mem) return;
  const { g, W, H } = cv;
  const sess = mem.session ? String(mem.session).split("/").pop() : null;
  const td = topdown && topdown.session === sess ? topdown : null;
  const tdCorners: [number, number][] = td ? [[td.meta.top_x, td.meta.left_y], [td.meta.top_x - td.meta.h * td.meta.res, td.meta.left_y - td.meta.w * td.meta.res]] : [];
  const pts: [number, number][] = [[0, 0], ...(mem.path || []).map((p: number[]) => [p[0], p[1]]), ...(mem.landmarks || []).map((l: Json) => [l.x, l.y]), [mem.pose.x, mem.pose.y], ...tdCorners];
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const [x, y] of pts) { const sx = -y, sy = x; x0 = Math.min(x0, sx); x1 = Math.max(x1, sx); y0 = Math.min(y0, sy); y1 = Math.max(y1, sy); }
  const t = mapTransform("memory", W, H, [x0, x1, y0, y1], [-mem.pose.y, mem.pose.x], 3), { s, cx, cy } = t;
  xfs.set(c, { ...t, W, H });
  const P = (x: number, y: number): [number, number] => [W / 2 + (-y - cx) * s, H / 2 - (x - cy) * s];
  g.fillStyle = css("--bg"); g.fillRect(0, 0, W, H);
  drawGrid(g, W, H, s, cx, cy);
  if (td) {  // the depth worker's map under everything else
    const [tx, ty] = P(td.meta.top_x, td.meta.left_y);
    g.imageSmoothingEnabled = false;
    g.drawImage(td.img, tx, ty, td.meta.w * td.meta.res * s, td.meta.h * td.meta.res * s);
    g.imageSmoothingEnabled = true;
    const walls: number[][] = Array.isArray(td.meta.walls) ? td.meta.walls : [];
    if (walls.length) {  // walls: solid lines, about 8 cm thick but never thinner than 2 px
      g.strokeStyle = "rgb(240, 210, 150)"; g.lineWidth = Math.max(2, 0.08 * s); g.lineCap = "round"; g.beginPath();
      for (const [ax, ay, bx, by] of walls) { const [X0, Y0] = P(ax, ay), [X1, Y1] = P(bx, by); g.moveTo(X0, Y0); g.lineTo(X1, Y1); }
      g.stroke(); g.lineCap = "butt";
    }
  }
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
  drawPlannedPath(g, P);
  const [rx, ry] = P(mem.pose.x, mem.pose.y), yaw = (+mem.pose.yaw_deg || 0) * Math.PI / 180;
  const dx = -Math.sin(yaw), dy = -Math.cos(yaw);  // heading on screen (yaw 0 = up)
  g.fillStyle = css("--ink"); g.strokeStyle = css("--bg"); g.lineWidth = 2; g.beginPath();
  g.moveTo(rx + dx * 11, ry + dy * 11);
  g.lineTo(rx - dx * 7 + dy * 7, ry - dy * 7 - dx * 7);
  g.lineTo(rx - dx * 3, ry - dy * 3);
  g.lineTo(rx - dx * 7 - dy * 7, ry - dy * 7 + dx * 7);
  g.closePath(); g.stroke(); g.fill();
  drawScaleBar(g, H, s);
  drawSelection(g, P, s);
}

export function redrawMaps() {
  if (view() === "memory") {
    if (shown(canvases.memMap)) drawMem(canvases.memMap!);
    if (bigOpen() && canvases.big) drawMem(canvases.big);
  } else if (world && lastPose) {
    if (shown(canvases.map)) drawSim(canvases.map!, lastPose);
    if (bigOpen() && canvases.big) drawSim(canvases.big, lastPose);
  }
  redrawBody();
}

// --- the robot's body: toggle between actual 3D Unitree R1 AIR CAD model ("3d") and full-body stickman with legs + arms ("stick")
type Mat3 = number[][];
type Vec3 = [number, number, number];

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

function rotRpy(r: number, p: number, y: number): Mat3 {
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

let lastBodyState: { kp: Json; joints: Json; rpy: number[]; taught?: Json } | null = null;
let smoothJoints: Record<string, number> = {};
let smoothKp: Record<string, [number, number, number]> = {};
let smoothRpy: [number, number, number] = [0, 0, 0];
let animFrame = 0;
let lastAnimT = 0;
let bodyOrbit = { yaw: 0.38, pitch: 0.14 }; // slight 3/4 front-left angle so depth & limbs read immediately

function stepSmoothing(dt: number): boolean {
  if (!lastBodyState) return false;
  const alpha = Math.min(1, 1 - Math.exp(-dt * 22));
  let moving = false;
  const tgtJ = lastBodyState.joints || {};
  for (const k of Object.keys(tgtJ)) {
    const tv = +tgtJ[k] || 0;
    const cv = smoothJoints[k];
    if (cv === undefined) {
      smoothJoints[k] = tv;
    } else {
      const diff = tv - cv;
      if (Math.abs(diff) > 0.0008) {
        smoothJoints[k] = cv + diff * alpha;
        moving = true;
      } else {
        smoothJoints[k] = tv;
      }
    }
  }
  const tgtKp = lastBodyState.kp || {};
  for (const k of Object.keys(tgtKp)) {
    const tp = tgtKp[k];
    if (!Array.isArray(tp) || tp.length < 3) continue;
    const cp = smoothKp[k];
    if (!cp) {
      smoothKp[k] = [+tp[0], +tp[1], +tp[2]];
    } else {
      for (let i = 0; i < 3; i++) {
        const diff = (+tp[i] || 0) - cp[i];
        if (Math.abs(diff) > 0.0005) {
          cp[i] += diff * alpha;
          moving = true;
        } else {
          cp[i] = +tp[i] || 0;
        }
      }
    }
  }
  const tr = lastBodyState.rpy || [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    const diff = (+tr[i] || 0) - smoothRpy[i];
    if (Math.abs(diff) > 0.0008) {
      smoothRpy[i] += diff * alpha;
      moving = true;
    } else {
      smoothRpy[i] = +tr[i] || 0;
    }
  }
  return moving;
}

function animLoop(now: number) {
  animFrame = 0;
  const dt = lastAnimT ? Math.min(0.1, (now - lastAnimT) / 1000) : 0.016;
  lastAnimT = now;
  const stillMoving = stepSmoothing(dt);
  renderBodyNow();
  if (stillMoving) {
    animFrame = requestAnimationFrame(animLoop);
  } else {
    lastAnimT = 0;
  }
}

export function attachBodyOrbit(c: HTMLCanvasElement) {
  let drag: { x: number; y: number; yaw: number; pitch: number } | null = null;
  const down = (e: PointerEvent) => {
    if (uiStore.get().bodyMode !== "3d") return;
    try { c.setPointerCapture(e.pointerId); } catch { /* ignore */ }
    drag = { x: e.clientX, y: e.clientY, yaw: bodyOrbit.yaw, pitch: bodyOrbit.pitch };
  };
  const move = (e: PointerEvent) => {
    if (!drag) return;
    bodyOrbit.yaw = drag.yaw + (e.clientX - drag.x) * 0.012;
    bodyOrbit.pitch = Math.max(-0.7, Math.min(0.85, drag.pitch + (e.clientY - drag.y) * 0.01));
    redrawBody();
  };
  const up = () => { drag = null; };
  const dbl = () => { bodyOrbit = { yaw: 0.38, pitch: 0.14 }; redrawBody(); };
  c.addEventListener("pointerdown", down);
  c.addEventListener("pointermove", move);
  c.addEventListener("pointerup", up);
  c.addEventListener("pointercancel", up);
  c.addEventListener("dblclick", dbl);
  return () => {
    c.removeEventListener("pointerdown", down);
    c.removeEventListener("pointermove", move);
    c.removeEventListener("pointerup", up);
    c.removeEventListener("pointercancel", up);
    c.removeEventListener("dblclick", dbl);
  };
}

function sizeBodyCanvas(c: HTMLCanvasElement) {
  const dpr = Math.min(2, devicePixelRatio || 1);
  const wCss = c.clientWidth || 230, hCss = c.clientHeight || 184;
  const W = Math.round(wCss * dpr), H = Math.round(hCss * dpr);
  if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
  return { W, H, sScale: Math.min(W / 400, H / 320) };
}

function drawStickman(c: HTMLCanvasElement, kp: Json) {
  const { W, H, sScale } = sizeBodyCanvas(c);
  const g = c.getContext("2d")!;
  g.clearRect(0, 0, W, H);
  // Full-body scale: head is around z=+0.40 m, feet around z=-0.63 m (total ~1.05 m span)
  const s = 230 * sScale, cy = H * 0.42;
  const tp = lastBodyState?.taught;
  let rollAngle = 0;
  if (tp && tp.name === "cartwheel") {
    const t = +tp.elapsed_s || 0;
    if (t >= 0.7 && t <= 3.4) {
      const u = (t - 0.7) / 2.7;
      rollAngle = u * u * (3 - 2 * u) * Math.PI * 2;
    }
  }
  const cr = Math.cos(rollAngle), sr = Math.sin(rollAngle);
  const P = (p?: number[]): [number, number] => {
    if (!p) return [W / 2, cy];
    const y = p[1] * cr - p[2] * sr;
    const z = p[1] * sr + p[2] * cr;
    return [W / 2 + y * s, cy - z * s];
  };
  const line = (a: string, b: string, w: number, col: string) => {
    if (!kp[a] || !kp[b]) return;
    const [x0, y0] = P(kp[a]), [x1, y1] = P(kp[b]);
    g.strokeStyle = col; g.lineWidth = w * sScale; g.lineCap = "round"; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
  };
  const dot = (a: string, r: number, col: string) => {
    if (!kp[a]) return;
    const [x, y] = P(kp[a]);
    g.fillStyle = col; g.beginPath(); g.arc(x, y, r * sScale, 0, 7); g.fill();
  };
  const ink = css("--ink"), acc = css("--accent"), muted = css("--muted");
  // Floor reference line beneath feet
  const footZ = Math.min(kp.left_foot ? kp.left_foot[2] : -0.62, kp.right_foot ? kp.right_foot[2] : -0.62);
  const floorY = cy - footZ * s + 4 * sScale;
  g.strokeStyle = css("--line"); g.lineWidth = 1.5 * sScale; g.beginPath(); g.moveTo(W * 0.2, floorY); g.lineTo(W * 0.8, floorY); g.stroke();

  // Legs (hip -> knee -> ankle -> foot)
  if (kp.left_hip && kp.right_hip) {
    line("left_hip", "right_hip", 6, ink);
    for (const side of ["left", "right"]) {
      line("pelvis", side + "_hip", 6, ink);
      line(side + "_hip", side + "_knee", 7, ink);
      line(side + "_knee", side + "_ankle", 6, ink);
      line(side + "_ankle", side + "_foot", 5, acc);
      dot(side + "_hip", 4, muted);
      dot(side + "_knee", 4.5, acc);
      dot(side + "_ankle", 3.5, muted);
    }
  }
  // Torso, shoulders, neck, arms
  line("pelvis", "neck", 8, ink);
  line("left_shoulder", "right_shoulder", 8, ink);
  line("neck", "head", 6, ink);
  for (const side of ["left", "right"]) {
    line(side + "_shoulder", side + "_elbow", 7, acc);
    line(side + "_elbow", side + "_wrist", 6, acc);
    line(side + "_wrist", side + "_hand", 5, acc);
    dot(side + "_shoulder", 4, ink);
    dot(side + "_elbow", 4, ink);
  }
  const [hx, hy] = P(kp.head);
  g.fillStyle = ink; g.beginPath(); g.arc(hx, hy - 8 * sScale, 13 * sScale, 0, 7); g.fill();
  // Visor slit on stickman head
  g.strokeStyle = acc; g.lineWidth = 3 * sScale; g.beginPath(); g.moveTo(hx - 8 * sScale, hy - 8 * sScale); g.lineTo(hx + 8 * sScale, hy - 8 * sScale); g.stroke();

  g.fillStyle = muted; g.font = `600 ${Math.round(20 * sScale)}px ${css("--font-mono") || "monospace"}`;
  if (kp.right_hand) g.fillText(`R ${kp.right_hand[0].toFixed(2)} m`, 8 * sScale, 22 * sScale);
  if (kp.left_hand) { g.textAlign = "right"; g.fillText(`L ${kp.left_hand[0].toFixed(2)} m`, W - 8 * sScale, 22 * sScale); g.textAlign = "left"; }
}

function drawBody3D(c: HTMLCanvasElement, kp: Json, joints: Json, rpy: number[]) {
  const { W, H, sScale } = sizeBodyCanvas(c);
  const g = c.getContext("2d")!;
  g.clearRect(0, 0, W, H);

  const q: Record<string, number> = {
    left_shoulder_pitch: 0, left_shoulder_roll: 0.15, left_shoulder_yaw: 0, left_elbow: 1.2,
    right_shoulder_pitch: 0, right_shoulder_roll: -0.15, right_shoulder_yaw: 0, right_elbow: 1.2,
    left_hip_pitch: -0.312, left_hip_roll: 0.03, left_hip_yaw: 0, left_knee: 0.669, left_ankle_pitch: -0.363, left_ankle_roll: -0.03,
    right_hip_pitch: -0.312, right_hip_roll: -0.03, right_hip_yaw: 0, right_knee: 0.669, right_ankle_pitch: -0.363, right_ankle_roll: 0.03,
    ...(joints || {}),
  };

  // Base orientation from IMU roll/pitch (clamped unless performing a 360° cartwheel!)
  const tp = lastBodyState?.taught;
  let roll = Math.max(-0.8, Math.min(0.8, rpy?.[0] || 0));
  if (tp && tp.name === "cartwheel") {
    const t = +tp.elapsed_s || 0;
    // Full 360° (2*pi) sideways roll between t=0.7s and t=3.4s, landing upright on feet!
    if (t >= 0.7 && t <= 3.4) {
      const u = (t - 0.7) / 2.7;
      const smoothU = u * u * (3 - 2 * u);
      roll = smoothU * Math.PI * 2;
    }
  }
  const pitch = Math.max(-0.8, Math.min(0.8, rpy?.[1] || 0));
  const Rroot = rotRpy(roll, pitch, 0);
  const frames: Record<string, { R: Mat3; p: Vec3 }> = { pelvis: { R: Rroot, p: [0, 0, 0] } };

  for (const [name, [parent, xyz, jrpy, axis]] of Object.entries(R1_URDF_JOINTS)) {
    const par = frames[parent || "pelvis"];
    const Rfix = rotRpy(jrpy[0], jrpy[1], jrpy[2]);
    const p = addV(par.p, mulV(par.R, xyz));
    const R = mulM(mulM(par.R, Rfix), rotAxis(axis, +q[name] || 0));
    frames[name] = { R, p };
  }

  // Camera orbit: robot faces +x; orbit yaw=0 looks straight at the front (+x towards viewer)
  const cy = Math.cos(bodyOrbit.yaw), sy = Math.sin(bodyOrbit.yaw);
  const cp = Math.cos(bodyOrbit.pitch), sp = Math.sin(bodyOrbit.pitch);
  // View space: X right on screen, Y up on screen, Z depth towards camera
  const toCam = (w: Vec3): Vec3 => {
    const z0 = w[2] + 0.07; // center vertical origin slightly below pelvis
    const x1 = w[0] * cy - w[1] * sy;
    const y1 = w[0] * sy + w[1] * cy;
    return [
      y1,
      z0 * cp - x1 * sp,
      x1 * cp + z0 * sp,
    ];
  };
  const fov = 440 * sScale, dist = 1.65;
  const proj = (v: Vec3): [number, number, number] => {
    const d = Math.max(0.3, dist - v[2]);
    const s = fov / d;
    return [W / 2 + v[0] * s, H * 0.51 - v[1] * s, v[2]];
  };

  // Subtle 3D floor grid beneath the feet
  const floorZ = -0.63;
  g.strokeStyle = "rgba(255,255,255,0.08)";
  g.lineWidth = 1;
  for (let i = -3; i <= 3; i++) {
    const d = i * 0.12;
    const [x0, y0] = proj(toCam([-0.36, d, floorZ])), [x1, y1] = proj(toCam([0.36, d, floorZ]));
    g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
    const [x2, y2] = proj(toCam([d, -0.36, floorZ])), [x3, y3] = proj(toCam([d, 0.36, floorZ]));
    g.beginPath(); g.moveTo(x2, y2); g.lineTo(x3, y3); g.stroke();
  }

  // Transform & collect triangles across all 19 R1 AIR STL meshes
  type Tri = { x0: number; y0: number; x1: number; y1: number; x2: number; y2: number; z: number; col: string };
  const tris: Tri[] = [];
  // Two-tone Unitree R1 palette: silver-titanium armor shells + dark gunmetal joint actuators
  const DARK_LINKS = new Set([
    "left_shoulder_pitch", "right_shoulder_pitch", "left_shoulder_yaw", "right_shoulder_yaw",
    "left_hip_pitch", "right_hip_pitch", "left_hip_roll", "right_hip_roll", "left_ankle_roll", "right_ankle_roll",
  ]);

  for (const [link, mesh] of Object.entries(R1_AIR_MESHES)) {
    const tf = frames[link];
    if (!tf) continue;
    const { R, p } = tf;
    const isDark = DARK_LINKS.has(link);
    const baseR = isDark ? 68 : 192, baseG = isDark ? 74 : 198, baseB = isDark ? 82 : 206;
    const camVerts: Vec3[] = new Array(mesh.v.length);
    const scrVerts: [number, number, number][] = new Array(mesh.v.length);
    for (let i = 0; i < mesh.v.length; i++) {
      const mv = mesh.v[i];
      const wx = p[0] + (R[0][0] * mv[0] + R[0][1] * mv[1] + R[0][2] * mv[2]) * 0.001;
      const wy = p[1] + (R[1][0] * mv[0] + R[1][1] * mv[1] + R[1][2] * mv[2]) * 0.001;
      const wz = p[2] + (R[2][0] * mv[0] + R[2][1] * mv[1] + R[2][2] * mv[2]) * 0.001;
      const cv = toCam([wx, wy, wz]);
      camVerts[i] = cv;
      scrVerts[i] = proj(cv);
    }
    for (let i = 0; i < mesh.f.length; i++) {
      const [a, b, cIdx] = mesh.f[i];
      const va = camVerts[a], vb = camVerts[b], vc = camVerts[cIdx];
      // Face normal in camera space
      const ux = vb[0] - va[0], uy = vb[1] - va[1], uz = vb[2] - va[2];
      const vx = vc[0] - va[0], vy = vc[1] - va[1], vz = vc[2] - va[2];
      let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const len = Math.hypot(nx, ny, nz);
      if (len < 1e-9) continue;
      nx /= len; ny /= len; nz /= len;
      if (nz < 0) { nx = -nx; ny = -ny; nz = -nz; } // double-sided for decimated shells
      // Key light from top-left-front + rim light
      const diff = Math.max(0, nx * -0.35 + ny * 0.55 + nz * 0.75);
      const spec = Math.pow(Math.max(0, nz), 10) * (isDark ? 0.18 : 0.28);
      const lum = 0.30 + 0.65 * diff + spec;
      const r = Math.min(255, (baseR * lum) | 0);
      const gr = Math.min(255, (baseG * lum) | 0);
      const bl = Math.min(255, (baseB * lum) | 0);
      const sa = scrVerts[a], sb = scrVerts[b], sc = scrVerts[cIdx];
      tris.push({
        x0: sa[0], y0: sa[1], x1: sb[0], y1: sb[1], x2: sc[0], y2: sc[1],
        z: (va[2] + vb[2] + vc[2]) * 0.333333,
        col: `rgb(${r},${gr},${bl})`,
      });
    }
  }

  tris.sort((a, b) => a.z - b.z);
  for (let i = 0; i < tris.length; i++) {
    const t = tris[i];
    g.fillStyle = t.col;
    g.beginPath();
    g.moveTo(t.x0, t.y0);
    g.lineTo(t.x1, t.y1);
    g.lineTo(t.x2, t.y2);
    g.closePath();
    g.fill();
  }

  // Hand reach HUD + drag hint
  const muted = css("--muted");
  g.fillStyle = muted; g.font = `600 ${Math.round(20 * sScale)}px ${css("--font-mono") || "monospace"}`;
  if (kp?.right_hand) g.fillText(`R ${kp.right_hand[0].toFixed(2)} m`, 8 * sScale, 22 * sScale);
  if (kp?.left_hand) { g.textAlign = "right"; g.fillText(`L ${kp.left_hand[0].toFixed(2)} m`, W - 8 * sScale, 22 * sScale); g.textAlign = "left"; }
  g.font = `500 ${Math.round(16 * sScale)}px ${css("--font-sans") || "system-ui"}`;
  g.fillStyle = "rgba(255,255,255,0.4)";
  g.fillText("drag to rotate · dbl-click reset", 8 * sScale, H - 8 * sScale);
}

function renderBodyNow() {
  const c = canvases.body;
  if (!c || !lastBodyState || c.hidden || !c.clientWidth) return;
  const kp = Object.keys(smoothKp).length ? smoothKp : lastBodyState.kp;
  const joints = Object.keys(smoothJoints).length ? smoothJoints : lastBodyState.joints;
  if (uiStore.get().bodyMode === "stick") {
    drawStickman(c, kp);
  } else {
    drawBody3D(c, kp, joints, smoothRpy);
  }
}

export function redrawBody() {
  if (!lastBodyState) return;
  stepSmoothing(0.016);
  renderBodyNow();
}

function drawBody(kp: Json, joints?: Json, rpy?: number[], taught?: Json) {
  if (!kp) return;
  lastBodyState = { kp, joints: joints || {}, rpy: rpy || [0, 0, 0], taught: taught || null };
  if (!animFrame) {
    animFrame = requestAnimationFrame(animLoop);
  }
}

// --- view and framing controls
export function setMapView(v: View, chosen = false) {
  if (chosen) viewChosen = true;
  const st = mapStore.get();
  let next: View = world || v === "memory" ? v : "memory";
  if (!st.memOk) next = "sim";
  mapStore.set({ view: next, mode: mapFrame[next].mode, ...(next !== st.view ? { selected: null } : {}) });
  syncObjects();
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
  let origin: [number, number] | null = null, dragged = false;
  let pinch: { d: number; span: number } | null = null;
  const down = (e: PointerEvent) => {
    try { c.setPointerCapture(e.pointerId); } catch { /* not capturable */ }
    pointers.set(e.pointerId, [e.clientX, e.clientY]);
    if (pointers.size === 1) { origin = [e.clientX, e.clientY]; dragged = false; }
    c.classList.add("dragging");
    if (pointers.size === 2) { const [a, b] = [...pointers.values()]; pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), span: mapFrame[view()].span }; }
  };
  const move = (e: PointerEvent) => {
    const prev = pointers.get(e.pointerId);
    if (!prev) return;
    const v = mapFrame[view()], xf = xfs.get(c);
    if (!xf) return;
    if (pointers.size === 1 && !dragged) {
      if (origin && Math.hypot(e.clientX - origin[0], e.clientY - origin[1]) < 6) return;
      dragged = true;
    }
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
  if (view() === "memory") syncObjects();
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
export function refreshWorld() {
  getJson("/api/sim/world").then((w) => {
    world = w;
    if (!w) {
      mapStore.set({ hasWorld: false });
      setMapView("memory");
      return;
    }
    mapStore.set({ hasWorld: true });
    if (view() === "sim") syncObjects();
    if (!mapStore.get().memOk) setMapView("sim");
    redrawMaps();
  }).catch(() => {
    world = null;
    mapStore.set({ hasWorld: false });
    setMapView("memory");
  });
}

export function startMaps() {
  refreshWorld();
  memPoll();
  topdownPoll();
  // people and animals move: refresh the world while the sim map is on screen
  setInterval(async () => {
    const onScreen = (view() === "sim" && shown(canvases.map)) || (bigOpen() && view() === "sim");
    if (!world || !(world.people || world.animals) || worldBusy || document.hidden || !onScreen) return;
    worldBusy = true;
    try { const r = await fetch(q("/api/sim/world"), { signal: AbortSignal.timeout(1500) }); if (r.ok) { world = await r.json(); if (view() === "sim") syncObjects(); } } catch { /* keep the last */ }
    finally { worldBusy = false; }
  }, 700);
  onState((s) => {
    if (s.robot.pose) { lastPose = s.robot.pose; mapStore.set({ simPose: lastPose }); if (world && view() === "sim") redrawMaps(); }
    if (s.robot.backend !== "sim" && mapStore.get().selected?.source === "sim") selectMapObject(null);
    drawBody(s.keypoints, s.robot.joints, s.robot.rpy, s.robot.taught_playing);
  });
}
